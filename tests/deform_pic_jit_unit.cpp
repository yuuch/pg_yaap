#include "util/validity_mask.hpp"
#include "vector/string_view.hpp"
#include "vector/yaap_jit_provider.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <unordered_map>
#include <vector>

using yaap::core::EvalValidityMask;
using yaap::core::YaapStringView;

namespace {

static void
Check(bool cond, const char *msg)
{
	if (!cond)
	{
		std::fprintf(stderr, "FAIL: %s\n", msg);
		std::exit(1);
	}
}

struct MockObjCache {
	struct Key {
		uint64_t hash;
		uint32_t kind;
		bool operator==(const Key &o) const noexcept { return hash == o.hash && kind == o.kind; }
	};
	struct KeyHash {
		size_t operator()(const Key &k) const noexcept
		{
			return static_cast<size_t>(k.hash ^ (static_cast<uint64_t>(k.kind) * 0x9e3779b97f4a7c15ULL));
		}
	};
	struct Entry {
		std::vector<uint8_t> key_bytes;
		std::vector<uint8_t> obj_bytes;
	};

	std::unordered_map<Key, std::vector<Entry>, KeyHash> buckets;
	uint64_t hits = 0;
	uint64_t misses = 0;
	uint64_t stores = 0;
	uint64_t collision_rejects = 0;
};

static bool
MockCacheLookup(void *ctx,
				uint64_t key_hash,
				uint32_t kind_tag,
				const void *key_data,
				size_t key_len,
				const void **out_bytes,
				size_t *out_len,
				void **out_lease)
{
	auto *c = static_cast<MockObjCache *>(ctx);
	auto it = c->buckets.find(MockObjCache::Key{key_hash, kind_tag});
	if (it == c->buckets.end())
	{
		++c->misses;
		return false;
	}
	for (const auto &entry : it->second)
	{
		if (entry.key_bytes.size() == key_len &&
			(key_len == 0 || std::memcmp(entry.key_bytes.data(), key_data, key_len) == 0))
		{
			++c->hits;
			uint8_t *copy = static_cast<uint8_t *>(std::malloc(entry.obj_bytes.size()));
			std::memcpy(copy, entry.obj_bytes.data(), entry.obj_bytes.size());
			*out_bytes = copy;
			*out_len = entry.obj_bytes.size();
			*out_lease = copy;
			return true;
		}
		++c->collision_rejects;
	}
	++c->misses;
	return false;
}

static void
MockCacheStore(void *ctx,
			   uint64_t key_hash,
			   uint32_t kind_tag,
			   const void *key_data,
			   size_t key_len,
			   const void *bytes,
			   size_t len)
{
	auto *c = static_cast<MockObjCache *>(ctx);
	const auto *kp = static_cast<const uint8_t *>(key_data);
	const auto *op = static_cast<const uint8_t *>(bytes);
	auto &vec = c->buckets[MockObjCache::Key{key_hash, kind_tag}];
	for (auto &e : vec)
	{
		if (e.key_bytes.size() == key_len &&
			(key_len == 0 || std::memcmp(e.key_bytes.data(), kp, key_len) == 0))
		{
			e.obj_bytes.assign(op, op + len);
			++c->stores;
			return;
		}
	}
	vec.push_back(MockObjCache::Entry{
		std::vector<uint8_t>(kp, kp + key_len),
		std::vector<uint8_t>(op, op + len)
	});
	++c->stores;
}

static void
MockCacheRelease(void * /*ctx*/, void *lease)
{
	if (lease != nullptr)
		std::free(lease);
}

/* Two distinct helper tables (Table A for cold compile, Table B after LLJIT
 * shutdown + warm .o reload) to prove zero baked virtual addresses in PIC .o. */
static uint64_t g_table_a_calls = 0;
static uint64_t g_table_b_str_calls = 0;
static uint64_t g_table_b_num_fallback_calls = 0;

static void TableA_NumFast(const char *, int64_t *dst, void *, uint16_t) { ++g_table_a_calls; *dst = -999999; }
static void TableA_NumScaled(const char *, int64_t *dst, int32_t, int32_t, void *, uint16_t) { ++g_table_a_calls; *dst = -999999; }
static void TableA_Num128(const char *, void *dst, int32_t, void *, uint16_t) { ++g_table_a_calls; std::memset(dst, 0, 16); }
static void TableA_StrOwned(const char *, void *dst, void *) { ++g_table_a_calls; std::memset(dst, 0, 16); }
static void TableA_NameOwned(const char *, void *dst, void *) { ++g_table_a_calls; std::memset(dst, 0, 16); }
static void TableA_Fixed(const char *, void *dst, void *, uint32_t) { ++g_table_a_calls; std::memset(dst, 0, 16); }
static void TableA_Bpchar1(const char *, uint8_t *dst) { ++g_table_a_calls; *dst = 0; }
static size_t TableA_Varsize(const void *) { ++g_table_a_calls; return 18; }

static void
DecodeMockVarlena(const char *ptr, const char **out_data, uint32_t *out_len)
{
	const uint8_t b0 = static_cast<uint8_t>(ptr[0]);
	if ((b0 & 0x01u) == 0x01u && b0 != 0x01u)
	{
		*out_len = static_cast<uint32_t>((b0 >> 1u) & 0x7Fu) - 1u;
		*out_data = ptr + 1;
		return;
	}
	uint32_t hdr32 = 0;
	std::memcpy(&hdr32, ptr, 4);
	*out_len = (hdr32 >> 2u) - 4u;
	*out_data = ptr + 4;
}

static void
TableB_NumFast(const char *, int64_t *dst, void *, uint16_t)
{
	++g_table_b_num_fallback_calls;
	*dst = 777777;
}
static void TableB_NumScaled(const char *, int64_t *dst, int32_t, int32_t, void *, uint16_t) { *dst = 888888; }
static void TableB_Num128(const char *, void *dst, int32_t, void *, uint16_t) { std::memset(dst, 0, 16); }
static void
TableB_StrOwned(const char *ptr, void *dst, void *)
{
	++g_table_b_str_calls;
	const char *d = nullptr;
	uint32_t len = 0;
	DecodeMockVarlena(ptr, &d, &len);
	YaapStringView sv = (len <= YaapStringView::kInlineLength)
		? YaapStringView::MakeInline(d, len)
		: YaapStringView::MakeExternal(d, len);
	std::memcpy(dst, &sv, sizeof(sv));
}
static void TableB_NameOwned(const char *, void *dst, void *) { std::memset(dst, 0, 16); }
static void TableB_Fixed(const char *, void *dst, void *, uint32_t) { std::memset(dst, 0, 16); }
static void TableB_Bpchar1(const char *, uint8_t *dst) { *dst = 'Z'; }
static size_t TableB_Varsize(const void *) { return 18; }

static const YaapJitRuntimeHelpers kHelpersA = {
	TableA_NumFast, TableA_NumScaled, TableA_Num128, TableA_StrOwned,
	TableA_NameOwned, TableA_Fixed, TableA_Bpchar1, TableA_Varsize
};
static const YaapJitRuntimeHelpers kHelpersB = {
	TableB_NumFast, TableB_NumScaled, TableB_Num128, TableB_StrOwned,
	TableB_NameOwned, TableB_Fixed, TableB_Bpchar1, TableB_Varsize
};

/* Synthetic HeapTupleHeader layout matching standard 64-bit PostgreSQL:
 *   [0..17]  18B prefix
 *   [18..19] uint16_t infomask2 (natts in low 11 bits)
 *   [20..21] uint16_t infomask  (HEAP_HASNULL = 0x0001)
 *   [22]     uint8_t  t_hoff
 *   [23..]   t_bits[] null bitmap (1 = NOT NULL, 0 = NULL)
 */
static constexpr YaapJitLayoutInfo kMockLayout = {
	sizeof(void *),
	12,  /* ctid */
	18,  /* infomask2 */
	20,  /* infomask */
	22,  /* hoff */
	23,  /* bits */
	0x0001, /* HEAP_HASNULL */
	0x07FF, /* HEAP_NATTS_MASK */
	static_cast<uint16_t>(offsetof(EvalValidityMask, all_valid)),
	2,   /* fast_numeric_scale */
	false /* little-endian */
};

static void
AppendShortVarlena(std::vector<uint8_t> &buf, const void *payload, uint8_t len)
{
	const uint8_t hdr = static_cast<uint8_t>(((len + 1u) << 1u) | 0x01u);
	buf.push_back(hdr);
	const auto *p = static_cast<const uint8_t *>(payload);
	buf.insert(buf.end(), p, p + len);
}

static void
Append4BVarlena(std::vector<uint8_t> &buf, const void *payload, uint32_t len)
{
	while ((buf.size() & 3u) != 0)
		buf.push_back(0); /* 4-byte align */
	const uint32_t hdr32 = (len + 4u) << 2u;
	uint8_t hb[4];
	std::memcpy(hb, &hdr32, 4);
	buf.insert(buf.end(), hb, hb + 4);
	const auto *p = static_cast<const uint8_t *>(payload);
	buf.insert(buf.end(), p, p + len);
}

/* PostgreSQL short numeric (n_header = 0x8000 | (dscale << 7) | (neg ? 0x2000 : 0) | (weight & 0x7F))
 * For integer `cents` = whole * 100 + frac (weight = 0, 2 base-10000 digits: [whole, frac*100]) */
static void
AppendShortNumericScale2(std::vector<uint8_t> &buf, bool negative, int16_t whole_d0, int16_t cents_0_99)
{
	uint8_t payload[6];
	uint16_t hdr16 = static_cast<uint16_t>(0x8000u | (2u << 7u) | (negative ? 0x2000u : 0u) | 0u);
	int16_t d0 = whole_d0;
	int16_t d1 = static_cast<int16_t>(cents_0_99 * 100);
	std::memcpy(payload + 0, &hdr16, 2);
	std::memcpy(payload + 2, &d0, 2);
	std::memcpy(payload + 4, &d1, 2);
	AppendShortVarlena(buf, payload, 6);
}

static std::vector<uint8_t>
MakeTuple(uint16_t natts, bool has_nulls, uint8_t null_bitmap, const std::vector<uint8_t> &data)
{
	const uint8_t hoff = 24; /* 23B header + 1B null bitmap, 8B-aligned */
	std::vector<uint8_t> tup(hoff + data.size(), 0);
	const uint16_t im2 = natts;
	const uint16_t im1 = has_nulls ? 0x0001u : 0x0000u;
	std::memcpy(tup.data() + 18, &im2, 2);
	std::memcpy(tup.data() + 20, &im1, 2);
	tup[22] = hoff;
	tup[23] = null_bitmap;
	std::memcpy(tup.data() + hoff, data.data(), data.size());
	return tup;
}

typedef void (*BatchFn)(const void *const *tuphdrs,
						uint32_t n,
						void **col_data,
						void **col_validity,
						uint32_t base_row_idx,
						void *owner_chunk);

static void
TestPicObjCacheRelocationAndInlineFastPaths(const YaapJitProviderVTable &vt)
{
	MockObjCache cache;
	const YaapJitObjCacheCallbacks cbs = {
		&cache, MockCacheLookup, MockCacheStore, MockCacheRelease, nullptr
	};
	vt.set_object_cache_callbacks(&cbs);

	/* Schema (7 attributes, walking 4B varlena at att 3 to reach target att 4..6):
	 *   att 0: INT32     -> dst 0
	 *   att 1: BPCHAR(1) -> dst 1
	 *   att 2: VARCHAR   -> dst 2 (tests inline <=12B AND external >12B)
	 *   att 3: VARCHAR   (unprojected 4B varlena skipped inline without varsize_any!)
	 *   att 4: NUMERIC(15,2) -> dst 3 (inline base-10000 fast path + special fallback)
	 *   att 5: FLOAT8    -> dst 4
	 *   att 6: VARCHAR   -> dst 5 (page-tail <=12B boundary string)
	 */
	const YaapJitAttMeta atts[7] = {
		{4,  4, 1, 0},
		{-1, 4, 1, 0},
		{-1, 4, 1, 0},
		{-1, 4, 1, 0},
		{-1, 4, 1, 0},
		{8,  8, 1, 0},
		{-1, 4, 1, 0},
	};
	const YaapJitTargetMeta targets[6] = {
		{0, 0, YAAP_JIT_DECODE_INT32,      0, 0,  0, 0, 0, 0},
		{1, 1, YAAP_JIT_DECODE_BPCHAR1,    0, 0,  0, 0, 1, 0},
		{2, 2, YAAP_JIT_DECODE_STRING_REF, 0, 0,  0, 0, 2, 0},
		{4, 3, YAAP_JIT_DECODE_NUMERIC,    0, 0, 15, 2, 3, 0},
		{5, 4, YAAP_JIT_DECODE_FLOAT8,     0, 0,  0, 0, 4, 0},
		{6, 5, YAAP_JIT_DECODE_STRING_REF, 0, 0,  0, 0, 5, 0},
	};

	YaapJitCompileRequest req{};
	req.abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
	req.layout = &kMockLayout;
	req.helpers = &kHelpersA;
	req.atts = atts;
	req.natts = 7;
	req.targets = targets;
	req.ntargets = 6;
	req.last_att_index = 6;
	req.want_batch = true;
	req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
	req.bypass_obj_cache = false;

	/* 1. Cold compile with Helper Table A */
	char err[512] = {0};
	YaapJitCompileResult cold{};
	Check(vt.compile_deform(&req, &cold, err, sizeof(err)), "Cold PIC deform compile");
	Check(!cold.obj_cache_hit && cold.ir_build_ns > 0 && cache.stores == 1 && cache.hits == 0,
		  "Cold compile populated PIC .o object cache");
	vt.release_context(cold.context);

	/* 2. Shut down the entire LLJIT engine (simulating a separate worker process)
	 *    and reload from cached PIC .o bytes bound to Helper Table B! */
	vt.shutdown();
	vt.set_object_cache_callbacks(&cbs);
	req.helpers = &kHelpersB;

	YaapJitCompileResult warm{};
	Check(vt.compile_deform(&req, &warm, err, sizeof(err)), "Warm PIC .o reload after shutdown");
	Check(warm.obj_cache_hit && warm.ir_build_ns == 0 && warm.opt_pass_ns == 0 &&
		  warm.codegen_link_ns > 0 && cache.hits == 1 && cache.stores == 1,
		  "Warm compile bypassed LLVM IR/Opt/Codegen via PIC .o JITLink");

	/* Build 3 test tuples:
	 *   Row 0: all non-null, <=12B inline strings ("SHIP", "0123456789AB"), 4B skipped varlena,
	 *          short NUMERIC(15,2) = -123.45 -> -12345
	 *   Row 1: >12B external string ("EXTERNAL_LONG_PAYLOAD_STRING"), special NUMERIC fallback
	 *          (0xC000 NaN header -> calls TableB_NumFast -> 777777), att 5 NULL
	 *   Row 2: truncated tuple with maxatt = 2 (atts 2..6 unavailable -> automatically marked NULL!)
	 */
	std::vector<uint8_t> d0;
	{
		int32_t i0 = 42;
		d0.insert(d0.end(), reinterpret_cast<uint8_t *>(&i0), reinterpret_cast<uint8_t *>(&i0) + 4);
		AppendShortVarlena(d0, "A", 1);
		AppendShortVarlena(d0, "SHIP", 4);
		const char skipped_4b[140] = "SKIPPED_FOUR_BYTE_UNCOMPRESSED_VARLENA";
		Append4BVarlena(d0, skipped_4b, sizeof(skipped_4b));
		AppendShortNumericScale2(d0, /*negative=*/true, 123, 45);
		while ((d0.size() & 7u) != 0) d0.push_back(0);
		double f5 = 3.1415925;
		d0.insert(d0.end(), reinterpret_cast<uint8_t *>(&f5), reinterpret_cast<uint8_t *>(&f5) + 8);
		/* 12B exact inline string right at the very end of the tuple allocation! */
		AppendShortVarlena(d0, "0123456789AB", 12);
	}
	std::vector<uint8_t> t0 = MakeTuple(7, false, 0x7Fu, d0);

	std::vector<uint8_t> d1;
	{
		int32_t i0 = -77;
		d1.insert(d1.end(), reinterpret_cast<uint8_t *>(&i0), reinterpret_cast<uint8_t *>(&i0) + 4);
		AppendShortVarlena(d1, "R", 1);
		const char *ext_s = "EXTERNAL_LONG_PAYLOAD_STRING";
		AppendShortVarlena(d1, ext_s, static_cast<uint8_t>(std::strlen(ext_s)));
		AppendShortVarlena(d1, "skip", 4);
		/* Special NaN numeric header 0xC000 triggers fallback to TableB_NumFast */
		uint16_t nan_hdr = 0xC000u;
		AppendShortVarlena(d1, &nan_hdr, 2);
		/* att 5 is NULL in bitmap (~(1<<5)), so no bytes in tuple stream! */
		/* att 6 is 7B odd-length inline string "ODD7STR" at tuple end */
		AppendShortVarlena(d1, "ODD7STR", 7);
	}
	std::vector<uint8_t> t1 = MakeTuple(7, true, static_cast<uint8_t>(0x7Fu & ~(1u << 5)), d1);

	std::vector<uint8_t> d2;
	{
		int32_t i0 = 999;
		d2.insert(d2.end(), reinterpret_cast<uint8_t *>(&i0), reinterpret_cast<uint8_t *>(&i0) + 4);
		AppendShortVarlena(d2, "M", 1);
	}
	std::vector<uint8_t> t2 = MakeTuple(2, false, 0x03u, d2);

	const void *hdrs[3] = {t0.data(), t1.data(), t2.data()};

	int32_t col0[4]{};
	uint8_t col1[4]{};
	YaapStringView col2[4]{};
	int64_t col3[4]{};
	double col4[4]{};
	YaapStringView col5[4]{};
	EvalValidityMask vm[6];

	void *col_data[6] = {col0, col1, col2, col3, col4, col5};
	void *col_val[6] = {&vm[0], &vm[1], &vm[2], &vm[3], &vm[4], &vm[5]};

	auto batch_fn = reinterpret_cast<BatchFn>(warm.batch_fn);
	batch_fn(hdrs, 3, col_data, col_val, /*base_row_idx=*/1, nullptr);

	/* Prove Table A was NEVER called, and Table B handled ONLY the 1 >12B string + 1 NaN fallback! */
	Check(g_table_a_calls == 0, "Relocated PIC .o never called stale Helper Table A");
	Check(g_table_b_str_calls == 1,
		  "Inline <=12B YaapStringView helper decoded all 3 short strings with 0 C helper calls");
	Check(g_table_b_num_fallback_calls == 1,
		  "Relocated PIC .o dispatched NaN numeric fallback to Helper Table B");

	/* Row 0 (written at slot index 1) */
	Check(vm[0].is_all_valid() && vm[1].is_all_valid(),
		  "Cols 0 and 1 stayed all_valid == true across all 3 rows");
	Check(col0[1] == 42 && col1[1] == 'A' &&
		  col2[1].size() == 4 && std::memcmp(col2[1].data(), "SHIP", 4) == 0 &&
		  col3[1] == -12345 && col4[1] == 3.1415925 &&
		  col5[1].size() == 12 && std::memcmp(col5[1].data(), "0123456789AB", 12) == 0,
		  "Row 0 exact scalar, 4B-varlena-skip, NUMERIC(15,2), and 12B inline string parity");

	/* Row 1 (written at slot index 2) */
	Check(col0[2] == -77 && col1[2] == 'R' &&
		  col2[2].size() == 28 && std::memcmp(col2[2].data(), "EXTERNAL_LONG_PAYLOAD_STRING", 28) == 0 &&
		  col3[2] == 777777 && vm[4].row_is_null(2) && !vm[4].is_all_valid() &&
		  col5[2].size() == 7 && std::memcmp(col5[2].data(), "ODD7STR", 7) == 0,
		  "Row 1 >12B string, NaN fallback, NULL bitmask + all_valid=false, and 7B inline string parity");

	/* Row 2 (written at slot index 3, maxatt = 2 -> cols 2..5 marked NULL) */
	Check(col0[3] == 999 && col1[3] == 'M' &&
		  vm[2].row_is_null(3) && vm[3].row_is_null(3) &&
		  vm[4].row_is_null(3) && vm[5].row_is_null(3),
		  "Row 2 trailing missing attributes (maxatt < natts) marked NULL");

	/* 3. Duplicate compile inside the SAME live LLJIT instance (no shutdown!)
	 *    must hit in-process refcount without ORC duplicate-symbol error. */
	YaapJitCompileResult dup{};
	Check(vt.compile_deform(&req, &dup, err, sizeof(err)),
		  "Same-LLJIT duplicate compile_deform succeeds via active module refcount");
	Check(dup.obj_cache_hit && dup.scalar_fn == warm.scalar_fn && dup.batch_fn == warm.batch_fn,
		  "Duplicate handle shares live relocated symbol addresses");

	/* Releasing first handle must keep the underlying ORC ResourceTracker alive for dup! */
	vt.release_context(warm.context);
	YaapJitEngineStats mid_stats{};
	vt.get_engine_stats(&mid_stats);
	Check(mid_stats.live_tracked_modules == 1,
		  "ORC ResourceTracker stays live while second refcounted handle is held");

	col0[1] = 0;
	reinterpret_cast<BatchFn>(dup.batch_fn)(hdrs, 1, col_data, col_val, /*base_row_idx=*/1, nullptr);
	Check(col0[1] == 42, "Second refcounted handle remains executable after first handle release");

	/* Empty (0-byte payload) BPCHAR(1) short varlena must decode to space (0x20), not NUL (0x00),
	 * while a 4-byte uncompressed 0-byte varlena must dispatch through bb_slow -> store_bpchar1_uint8. */
	{
		std::vector<uint8_t> d_empty;
		int32_t i0 = 123;
		d_empty.insert(d_empty.end(), reinterpret_cast<uint8_t *>(&i0), reinterpret_cast<uint8_t *>(&i0) + 4);
		AppendShortVarlena(d_empty, "", 0);
		std::vector<uint8_t> t_empty = MakeTuple(2, false, 0x03u, d_empty);
		const void *empty_hdrs[1] = {t_empty.data()};
		col1[0] = 0;
		reinterpret_cast<BatchFn>(dup.batch_fn)(empty_hdrs, 1, col_data, col_val, /*base_row_idx=*/0, nullptr);
		Check(col0[0] == 123 && col1[0] == static_cast<uint8_t>(' '),
			  "Empty 0-byte BPCHAR(1) short varlena decodes to space (0x20)");

		std::vector<uint8_t> d_empty4;
		int32_t i4 = 456;
		d_empty4.insert(d_empty4.end(), reinterpret_cast<uint8_t *>(&i4), reinterpret_cast<uint8_t *>(&i4) + 4);
		Append4BVarlena(d_empty4, "", 0);
		std::vector<uint8_t> t_empty4 = MakeTuple(2, false, 0x03u, d_empty4);
		const void *empty4_hdrs[1] = {t_empty4.data()};
		col1[0] = 0;
		reinterpret_cast<BatchFn>(dup.batch_fn)(empty4_hdrs, 1, col_data, col_val, /*base_row_idx=*/0, nullptr);
		Check(col0[0] == 456 && col1[0] == static_cast<uint8_t>('Z'),
			  "Empty 0-byte BPCHAR(1) 4-byte varlena routes through bb_slow helper");
	}

	/* Exhaustively verify every 0..15B varlena length across 8-4-2-1 inline & >12B fallback */
	{
		static const char kPattern[] = "0123456789ABCDEF";
		std::vector<std::vector<uint8_t>> len_tups(16);
		const void *len_hdrs[16]{};
		for (uint8_t slen = 0; slen < 16; ++slen)
		{
			std::vector<uint8_t> d;
			int32_t i0 = static_cast<int32_t>(100 + slen);
			d.insert(d.end(), reinterpret_cast<uint8_t *>(&i0), reinterpret_cast<uint8_t *>(&i0) + 4);
			AppendShortVarlena(d, "X", 1);
			AppendShortVarlena(d, kPattern, slen);
			AppendShortVarlena(d, "s", 1);
			AppendShortNumericScale2(d, false, 1, 0);
			while ((d.size() & 7u) != 0) d.push_back(0);
			double f5 = 1.0;
			d.insert(d.end(), reinterpret_cast<uint8_t *>(&f5), reinterpret_cast<uint8_t *>(&f5) + 8);
			AppendShortVarlena(d, kPattern, static_cast<uint8_t>(15 - slen));
			len_tups[slen] = MakeTuple(7, false, 0x7Fu, d);
			len_hdrs[slen] = len_tups[slen].data();
		}
		int32_t lc0[16]{};
		uint8_t lc1[16]{};
		YaapStringView lc2[16]{};
		int64_t lc3[16]{};
		double lc4[16]{};
		YaapStringView lc5[16]{};
		EvalValidityMask lvm[6];
		void *lcd[6] = {lc0, lc1, lc2, lc3, lc4, lc5};
		void *lcv[6] = {&lvm[0], &lvm[1], &lvm[2], &lvm[3], &lvm[4], &lvm[5]};
		const uint64_t str_calls_before = g_table_b_str_calls;
		reinterpret_cast<BatchFn>(dup.batch_fn)(len_hdrs, 16, lcd, lcv, 0, nullptr);
		for (uint8_t slen = 0; slen < 16; ++slen)
		{
			const uint8_t rlen = static_cast<uint8_t>(15 - slen);
			Check(lc2[slen].size() == slen &&
				  (slen == 0 || std::memcmp(lc2[slen].data(), kPattern, slen) == 0),
				  "All 0..15B col2 varlena payloads match");
			Check(lc5[slen].size() == rlen &&
				  (rlen == 0 || std::memcmp(lc5[slen].data(), kPattern, rlen) == 0),
				  "All 15..0B col5 varlena payloads match");
		}
		/* Out of 32 strings (0..15 + 15..0), lengths 13, 14, 15 occur twice = 6 C helper calls! */
		Check((g_table_b_str_calls - str_calls_before) == 6,
			  "Lengths 0..12B handled 100% inline; lengths 13..15B routed to external helper");
	}

	/* 4. bypass_obj_cache = true compiles isolated serial symbols without touching cache */
	const uint64_t stores_before_bypass = cache.stores;
	const uint64_t hits_before_bypass = cache.hits;
	YaapJitCompileRequest bypass_req = req;
	bypass_req.bypass_obj_cache = true;
	YaapJitCompileResult bypassed{};
	Check(vt.compile_deform(&bypass_req, &bypassed, err, sizeof(err)),
		  "bypass_obj_cache compile succeeds alongside active cached deformer");
	Check(!bypassed.obj_cache_hit &&
		  cache.stores == stores_before_bypass &&
		  cache.hits == hits_before_bypass,
		  "bypass_obj_cache does not consult or mutate object cache");
	vt.release_context(bypassed.context);
	vt.release_context(dup.context);

	/* 5. Forced hash-collision guard in object cache + request/helper validation */
	for (auto &kv : cache.buckets)
	{
		/* Inject a bogus descriptor entry under the existing bucket hash to verify
		 * byte-exact key_data verification rejects non-matching descriptors. */
		kv.second.insert(kv.second.begin(), MockObjCache::Entry{
			std::vector<uint8_t>{0xDE, 0xAD, 0xBE, 0xEF},
			std::vector<uint8_t>{0x00}
		});
	}
	YaapJitCompileResult after_collision{};
	Check(vt.compile_deform(&req, &after_collision, err, sizeof(err)) &&
		  after_collision.obj_cache_hit &&
		  cache.collision_rejects >= 1,
		  "Exact descriptor key verification skips colliding cache entry and finds true match");
	vt.release_context(after_collision.context);

	/* Preceding non-target cstring column (attlen == -2 at att 1, targets at 0 and 2) must be rejected */
	const YaapJitAttMeta bad_cstr_atts[3] = {
		{4,  4, 0, 0},
		{-2, 1, 1, 0}, /* unprojected cstring */
		{8,  8, 0, 0},
	};
	const YaapJitTargetMeta bad_cstr_targets[2] = {
		{0, 0, YAAP_JIT_DECODE_INT32, 0, 0, 0, 0, 0, 0},
		{2, 1, YAAP_JIT_DECODE_INT64, 0, 0, 0, 0, 1, 0},
	};
	YaapJitCompileRequest bad_cstr_req = req;
	bad_cstr_req.atts = bad_cstr_atts;
	bad_cstr_req.natts = 3;
	bad_cstr_req.targets = bad_cstr_targets;
	bad_cstr_req.ntargets = 2;
	bad_cstr_req.last_att_index = 2;
	YaapJitCompileResult bad_res{};
	Check(!vt.compile_deform(&bad_cstr_req, &bad_res, err, sizeof(err)),
		  "Preceding unprojected cstring attribute (attlen == -2) is rejected cleanly");

	/* Null helper function pointer must be rejected before mutating bound helpers */
	YaapJitRuntimeHelpers bad_helpers = kHelpersB;
	bad_helpers.varsize_any = nullptr;
	YaapJitCompileRequest bad_hlp_req = req;
	bad_hlp_req.helpers = &bad_helpers;
	Check(!vt.compile_deform(&bad_hlp_req, &bad_res, err, sizeof(err)),
		  "Null runtime helper pointer is rejected cleanly");

	vt.set_object_cache_callbacks(nullptr);

	YaapJitEngineStats stats{};
	vt.get_engine_stats(&stats);
	Check(stats.live_tracked_modules == 0 &&
		  stats.evicted_modules == 4 &&
		  stats.object_cache_hits == 3 &&
		  stats.object_cache_stores == 1,
		  "ORC ResourceTracker released all modules with zero live module leaks");
}

static void
TestPaddingImmuneRequestHashing()
{
	alignas(8) uint8_t raw_la[sizeof(YaapJitLayoutInfo)], raw_lb[sizeof(YaapJitLayoutInfo)];
	alignas(8) uint8_t raw_aa[sizeof(YaapJitAttMeta) * 2], raw_ab[sizeof(YaapJitAttMeta) * 2];
	alignas(8) uint8_t raw_ta[sizeof(YaapJitTargetMeta)], raw_tb[sizeof(YaapJitTargetMeta)];
	std::memset(raw_la, 0x00, sizeof(raw_la)); std::memset(raw_lb, 0xFF, sizeof(raw_lb));
	std::memset(raw_aa, 0xA5, sizeof(raw_aa)); std::memset(raw_ab, 0x5A, sizeof(raw_ab));
	std::memset(raw_ta, 0x11, sizeof(raw_ta)); std::memset(raw_tb, 0xEE, sizeof(raw_tb));

	auto init_layout = [](YaapJitLayoutInfo *l) {
		l->pointer_size = 8;
		l->heap_hdr_ctid_offset = 12;
		l->heap_hdr_infomask2_offset = 18;
		l->heap_hdr_infomask_offset = 20;
		l->heap_hdr_hoff_offset = 22;
		l->heap_hdr_bits_offset = 23;
		l->heap_hasnull_mask = 1;
		l->heap_natts_mask = 0x07FF;
		l->validity_all_valid_offset = 256;
		l->fast_numeric_scale = 2;
		l->big_endian = false;
	};
	auto init_atts = [](YaapJitAttMeta *a) {
		a[0].attlen = 4;  a[0].attalignby = 4; a[0].nullable = 0; a[0].attisdropped = 0;
		a[1].attlen = -1; a[1].attalignby = 4; a[1].nullable = 1; a[1].attisdropped = 0;
	};
	auto init_target = [](YaapJitTargetMeta *t) {
		t->att_index = 1;
		t->dst_col = 0;
		t->decode_kind = YAAP_JIT_DECODE_NUMERIC;
		/* Leave t->_pad and t->_pad2 dirty on purpose! */
		t->fixed_byte_len = 0;
		t->numeric_prec = 15;
		t->numeric_scale = 2;
		t->chunk_slot = 0;
	};

	auto *la = reinterpret_cast<YaapJitLayoutInfo *>(raw_la);
	auto *lb = reinterpret_cast<YaapJitLayoutInfo *>(raw_lb);
	auto *aa = reinterpret_cast<YaapJitAttMeta *>(raw_aa);
	auto *ab = reinterpret_cast<YaapJitAttMeta *>(raw_ab);
	auto *ta = reinterpret_cast<YaapJitTargetMeta *>(raw_ta);
	auto *tb = reinterpret_cast<YaapJitTargetMeta *>(raw_tb);
	init_layout(la); init_layout(lb);
	init_atts(aa);   init_atts(ab);
	init_target(ta); init_target(tb);

	YaapJitCompileRequest req_a{}, req_b{};
	req_a.abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
	req_a.layout = la; req_a.atts = aa; req_a.natts = 2;
	req_a.targets = ta; req_a.ntargets = 1; req_a.last_att_index = 1;
	req_a.want_batch = true; req_a.opt_tier = YAAP_JIT_OPT_LIGHT_O1;

	req_b = req_a;
	req_b.layout = lb; req_b.atts = ab; req_b.targets = tb;

	uint8_t ser_a[256]{}, ser_b[256]{};
	const size_t len_a = yaap_jit_serialize_deform_request(&req_a, ser_a, sizeof(ser_a));
	const size_t len_b = yaap_jit_serialize_deform_request(&req_b, ser_b, sizeof(ser_b));
	Check(len_a > 0 && len_a == len_b && std::memcmp(ser_a, ser_b, len_a) == 0,
		  "yaap_jit_serialize_deform_request ignores dirty alignment padding bytes");
	Check(yaap_jit_hash_deform_request(&req_a) == yaap_jit_hash_deform_request(&req_b),
		  "yaap_jit_hash_deform_request ignores dirty alignment padding bytes");
}

}  // namespace

int
main(int argc, char **argv)
{
	Check(argc >= 2, "usage: deform_pic_jit_unit <path-to-yaap_llvmjit.dylib>");
	void *dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	if (dl == nullptr)
	{
		std::fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
		return 1;
	}

	auto init_fn = reinterpret_cast<YaapJitProviderInitFn>(
		dlsym(dl, YAAP_JIT_PROVIDER_INIT_SYMBOL));
	Check(init_fn != nullptr, "YaapJitProviderInit symbol found");

	char err[512] = {0};
	YaapJitProviderVTable vt{};
	Check(init_fn(&vt, err, sizeof(err)) && vt.abi_version == YAAP_JIT_PROVIDER_ABI_VERSION,
		  "YaapJitProviderInit succeeded with ABI v4");

	TestPaddingImmuneRequestHashing();
	TestPicObjCacheRelocationAndInlineFastPaths(vt);

	/* Verify single-flight abort_compile fires cleanly if lookup runs without a store callback */
	{
		static uint32_t g_abort_calls = 0;
		const YaapJitObjCacheCallbacks abort_only_cbs = {
			nullptr,
			[](void *, uint64_t, uint32_t, const void *, size_t, const void **, size_t *, void **) -> bool {
				return false; /* cache miss + single-flight claim */
			},
			nullptr, /* no store callback -> must release claim via abort_compile */
			nullptr,
			[](void *, uint64_t, uint32_t, const void *, size_t) {
				++g_abort_calls;
			}
		};
		vt.set_object_cache_callbacks(&abort_only_cbs);
		const YaapJitAttMeta a1[1] = {{4, 4, 1, 0}};
		const YaapJitTargetMeta t1[1] = {{0, 0, YAAP_JIT_DECODE_INT32, 0, 0, 0, 0, 0, 0}};
		YaapJitCompileRequest r1{};
		r1.abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
		r1.layout = &kMockLayout;
		r1.helpers = &kHelpersA;
		r1.atts = a1;
		r1.natts = 1;
		r1.targets = t1;
		r1.ntargets = 1;
		r1.last_att_index = 0;
		r1.want_batch = false;
		r1.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		r1.bypass_obj_cache = false;
		YaapJitCompileResult out1{};
		Check(vt.compile_deform(&r1, &out1, err, sizeof(err)), "Compile with store==nullptr");
		Check(g_abort_calls == 1, "abort_compile invoked when object cache store is skipped");
		vt.release_context(out1.context);
		vt.set_object_cache_callbacks(nullptr);
	}

	vt.shutdown();
	dlclose(dl);
	std::printf("PASS: PIC Deform JIT + .o Relocation + Inline <=12B StringView Unit Suite\n");
	return 0;
}
