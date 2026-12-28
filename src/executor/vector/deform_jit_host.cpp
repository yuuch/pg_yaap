extern "C" {
#include "postgres.h"

#include "access/htup_details.h"
#include "access/tupdesc_details.h"
#include "access/tupmacs.h"
#include "miscadmin.h"
#include "storage/fd.h"
#include "storage/ipc.h"
#include "utils/builtins.h"
#include "utils/memutils.h"
#include "varatt.h"
}

#include "vector/llvmjit_deform_datachunk.h"
#include "vector/yaap_jit_provider.h"
#include "vector/yaap_jit_shm_cache.hpp"

#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/types/pg_numeric_layout.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <dlfcn.h>

#include "common/exec_runtime_config.hpp"
#include "common/memory.hpp"

namespace pg_yaap {

namespace {

using yaap::postgres::PgDeformKind;

static_assert(static_cast<uint8_t>(PgDeformKind::kInt16) == YAAP_JIT_DECODE_INT16);
static_assert(static_cast<uint8_t>(PgDeformKind::kInt32) == YAAP_JIT_DECODE_INT32);
static_assert(static_cast<uint8_t>(PgDeformKind::kInt64) == YAAP_JIT_DECODE_INT64);
static_assert(static_cast<uint8_t>(PgDeformKind::kDate32) == YAAP_JIT_DECODE_DATE32);
static_assert(static_cast<uint8_t>(PgDeformKind::kFloat8) == YAAP_JIT_DECODE_FLOAT8);
static_assert(static_cast<uint8_t>(PgDeformKind::kNumeric) == YAAP_JIT_DECODE_NUMERIC);
static_assert(static_cast<uint8_t>(PgDeformKind::kNumeric128) == YAAP_JIT_DECODE_NUMERIC128);
static_assert(static_cast<uint8_t>(PgDeformKind::kStringRef) == YAAP_JIT_DECODE_STRING_REF);
static_assert(static_cast<uint8_t>(PgDeformKind::kName) == YAAP_JIT_DECODE_NAME);
static_assert(static_cast<uint8_t>(PgDeformKind::kBpchar1) == YAAP_JIT_DECODE_BPCHAR1);
static_assert(static_cast<uint8_t>(PgDeformKind::kBool1) == YAAP_JIT_DECODE_BOOL1);
static_assert(static_cast<uint8_t>(PgDeformKind::kChar1) == YAAP_JIT_DECODE_CHAR1);
static_assert(static_cast<uint8_t>(PgDeformKind::kUInt32) == YAAP_JIT_DECODE_UINT32);
static_assert(static_cast<uint8_t>(PgDeformKind::kFloat4) == YAAP_JIT_DECODE_FLOAT4);
static_assert(static_cast<uint8_t>(PgDeformKind::kFixedBytes) == YAAP_JIT_DECODE_FIXED_BYTES);
static_assert(static_cast<uint8_t>(PgDeformKind::kVarlenaRaw) == YAAP_JIT_DECODE_VARLENA_RAW);

static constexpr int kJitFastNumericScale = 2;

static void
pg_yaap_jit_store_numeric_int64_fast(const char *ptr,
									 int64_t *dst,
									 void *chunk_ptr,
									 uint16_t chunk_slot)
{
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		DecodeNumeric64ToSlot(ptr, 18, kJitFastNumericScale, dst,
							  reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr),
							  chunk_slot);
	});
}

static void
pg_yaap_jit_store_numeric64_scaled(const char *ptr,
								   int64_t *dst,
								   int32_t target_prec,
								   int32_t target_scale,
								   void *chunk_ptr,
								   uint16_t chunk_slot)
{
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		DecodeNumeric64ToSlot(ptr, target_prec, target_scale, dst,
							  reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr),
							  chunk_slot);
	});
}

static void
pg_yaap_jit_store_numeric128_scaled(const char *ptr,
									void *dst,
									int32_t target_scale,
									void *chunk_ptr,
									uint16_t chunk_slot)
{
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		DecodeNumeric128ToSlot(ptr, target_scale, reinterpret_cast<NumericWideInt *>(dst),
							   reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr),
							   chunk_slot);
	});
}

static void
pg_yaap_jit_store_stringref_fallback(const char *ptr, void *dst)
{
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		struct varlena *v = (struct varlena *) ptr;
		struct varlena *detoasted = (VARATT_IS_EXTERNAL(v) || VARATT_IS_COMPRESSED(v))
			? yaap::postgres::InvokePgKernelCall([&]() { return pg_detoast_datum_packed(v); })
			: v;
		yaap::postgres::ScopedPallocPtr<struct varlena> guard(detoasted, v);
		const char *vptr = VARDATA_ANY(detoasted);
		const uint32_t len = static_cast<uint32_t>(VARSIZE_ANY_EXHDR(detoasted));
		VecStringRef ref = (len <= VecStringRef::kInlineLength)
			? VecStringRef::MakeInline(vptr, len)
			: VecStringRef::MakeExternal(detoasted == v ? vptr : ptr, len);
		std::memcpy(dst, &ref, sizeof(ref));
	});
}

static void
pg_yaap_jit_store_stringref_owned(const char *ptr, void *dst, void *chunk_ptr)
{
	DataChunk<DEFAULT_CHUNK_SIZE> *chunk =
		reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr);
	if (chunk == nullptr)
	{
		pg_yaap_jit_store_stringref_fallback(ptr, dst);
		return;
	}

	/* Never allow a C++ exception to unwind across a raw LLVM JIT frame. */
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		struct varlena *v = (struct varlena *) ptr;
		struct varlena *detoasted = (VARATT_IS_EXTERNAL(v) || VARATT_IS_COMPRESSED(v))
			? yaap::postgres::InvokePgKernelCall([&]() { return pg_detoast_datum_packed(v); })
			: v;
		yaap::postgres::ScopedPallocPtr<struct varlena> guard(detoasted, v);
		char *vptr = VARDATA_ANY(detoasted);
		int len = VARSIZE_ANY_EXHDR(detoasted);
		VecStringRef ref = chunk->store_string_bytes(vptr, static_cast<uint32_t>(len));
		std::memcpy(dst, &ref, sizeof(ref));
	});
}

static void
pg_yaap_jit_store_nameref_owned(const char *ptr, void *dst, void *chunk_ptr)
{
	DataChunk<DEFAULT_CHUNK_SIZE> *chunk =
		reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr);
	uint32_t len = static_cast<uint32_t>(strnlen(ptr, NAMEDATALEN));
	if (chunk == nullptr)
	{
		VecStringRef ref = (len <= VecStringRef::kInlineLength)
			? VecStringRef::MakeInline(ptr, len)
			: VecStringRef::MakeExternal(ptr, len);
		std::memcpy(dst, &ref, sizeof(ref));
		return;
	}
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		VecStringRef ref = chunk->store_string_bytes(ptr, len);
		std::memcpy(dst, &ref, sizeof(ref));
	});
}

static void
pg_yaap_jit_store_bpchar1_uint8(const char *ptr, uint8_t *dst)
{
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		struct varlena *v = (struct varlena *) ptr;
		struct varlena *detoasted = (VARATT_IS_EXTERNAL(v) || VARATT_IS_COMPRESSED(v))
			? yaap::postgres::InvokePgKernelCall([&]() { return pg_detoast_datum_packed(v); })
			: v;
		yaap::postgres::ScopedPallocPtr<struct varlena> guard(detoasted, v);
		const char *vptr = VARDATA_ANY(detoasted);
		const int len = VARSIZE_ANY_EXHDR(detoasted);
		*dst = (len > 0) ? static_cast<uint8_t>(vptr[0]) : 0;
	});
}

static void
pg_yaap_jit_store_fixed_bytes(const char *ptr, void *dst, void *chunk_ptr, uint32_t len)
{
	DataChunk<DEFAULT_CHUNK_SIZE> *chunk =
		reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr);
	if (chunk == nullptr)
	{
		VecStringRef ref = (len <= VecStringRef::kInlineLength)
			? VecStringRef::MakeInline(ptr, len)
			: VecStringRef::MakeExternal(ptr, len);
		std::memcpy(dst, &ref, sizeof(ref));
		return;
	}
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		VecStringRef ref = chunk->store_string_bytes(ptr, len);
		std::memcpy(dst, &ref, sizeof(ref));
	});
}

static size_t
pg_yaap_jit_varsize_any(const void *ptr)
{
	return varsize_any(const_cast<void *>(ptr));
}

static const YaapJitRuntimeHelpers kRuntimeHelpers = {
	pg_yaap_jit_store_numeric_int64_fast,
	pg_yaap_jit_store_numeric64_scaled,
	pg_yaap_jit_store_numeric128_scaled,
	pg_yaap_jit_store_stringref_owned,
	pg_yaap_jit_store_nameref_owned,
	pg_yaap_jit_store_fixed_bytes,
	pg_yaap_jit_store_bpchar1_uint8,
	pg_yaap_jit_varsize_any
};

static const YaapJitLayoutInfo kLayoutInfo = {
	sizeof(void *),
	static_cast<uint16_t>(offsetof(HeapTupleHeaderData, t_ctid)),
	static_cast<uint16_t>(offsetof(HeapTupleHeaderData, t_infomask2)),
	static_cast<uint16_t>(offsetof(HeapTupleHeaderData, t_infomask)),
	static_cast<uint16_t>(offsetof(HeapTupleHeaderData, t_hoff)),
	static_cast<uint16_t>(offsetof(HeapTupleHeaderData, t_bits)),
	static_cast<uint16_t>(HEAP_HASNULL),
	static_cast<uint16_t>(HEAP_NATTS_MASK),
	static_cast<uint16_t>(offsetof(ValidityMask<DEFAULT_CHUNK_SIZE>, all_valid)),
	kJitFastNumericScale,
#ifdef WORDS_BIGENDIAN
	true
#else
	false
#endif
};

static_assert(offsetof(ValidityMask<DEFAULT_CHUNK_SIZE>, words) == 0,
			  "JIT assumes ValidityMask::words starts at offset 0");
static_assert(sizeof(bool) == 1,
			  "JIT assumes ValidityMask::all_valid is 1 byte");

static MemoryContext g_deform_jit_cache_mcxt = nullptr;

static MemoryContext
GetDeformJitCacheMcxt()
{
	if (g_deform_jit_cache_mcxt == nullptr)
	{
		MemoryContext parent = (TopMemoryContext != nullptr)
			? TopMemoryContext
			: CurrentMemoryContext;
		g_deform_jit_cache_mcxt = yaap::postgres::InvokePgKernelCall([&]() {
			return AllocSetContextCreate(
				parent,
				"pg_yaap deform JIT cache",
				ALLOCSET_DEFAULT_SIZES);
		});
	}
	return g_deform_jit_cache_mcxt;
}

template <typename T>
inline PgMemoryContextAllocator<T>
JitCacheAlloc() noexcept
{
	return PgMemoryContextAllocator<T>(GetDeformJitCacheMcxt());
}

inline PgString
MakeJitCacheString(const char *s = "")
{
	return PgString(s != nullptr ? s : "", JitCacheAlloc<char>());
}

inline PgString
MakeJitCacheString(const char *s, size_t n)
{
	return PgString(s, n, JitCacheAlloc<char>());
}

struct DeformJitCacheKey {
	bool want_batch = false;
	int32_t last_att_index = -1;
	PgVector<YaapJitAttMeta> atts{JitCacheAlloc<YaapJitAttMeta>()};
	PgVector<YaapJitTargetMeta> targets{JitCacheAlloc<YaapJitTargetMeta>()};

	bool operator==(const DeformJitCacheKey &other) const noexcept
	{
		if (want_batch != other.want_batch ||
			last_att_index != other.last_att_index ||
			atts.size() != other.atts.size() ||
			targets.size() != other.targets.size())
			return false;
		for (size_t i = 0; i < atts.size(); ++i)
		{
			const YaapJitAttMeta &a = atts[i];
			const YaapJitAttMeta &b = other.atts[i];
			if (a.attlen != b.attlen ||
				a.attalignby != b.attalignby ||
				a.nullable != b.nullable ||
				a.attisdropped != b.attisdropped)
				return false;
		}
		for (size_t i = 0; i < targets.size(); ++i)
		{
			const YaapJitTargetMeta &a = targets[i];
			const YaapJitTargetMeta &b = other.targets[i];
			if (a.att_index != b.att_index ||
				a.dst_col != b.dst_col ||
				a.decode_kind != b.decode_kind ||
				a.fixed_byte_len != b.fixed_byte_len ||
				a.numeric_prec != b.numeric_prec ||
				a.numeric_scale != b.numeric_scale ||
				a.chunk_slot != b.chunk_slot)
				return false;
		}
		return true;
	}
};

struct DeformJitCacheEntry {
	DeformJitCacheKey key;
	void *context = nullptr;
	JitDeformFunc fn = nullptr;
	JitDeformBatchFunc batch_fn = nullptr;
	uint64_t compile_ns = 0;
	uint64_t last_use_tick = 0;
};

struct ProviderState {
	bool probed = false;
	bool available = false;
	char configured_provider[64] = {0};
	char resolved_path[MAXPGPATH] = {0};
	char unavailable_reason[512] = {0};
	void *dl_handle = nullptr;
	YaapJitProviderVTable vtable{};
};

static constexpr size_t kMaxDeformJitCacheEntries = 256;
static ProviderState g_provider;
static uint64_t g_deform_jit_cache_tick = 0;
static uint32_t g_active_jit_exec_depth = 0;
static bool g_pending_provider_invalidate = false;
static bool g_exit_hook_registered = false;
static char g_last_compile_error[512] = {0};

static PgVector<DeformJitCacheEntry> &
DeformJitCache()
{
	static PgVector<DeformJitCacheEntry> s_cache(JitCacheAlloc<DeformJitCacheEntry>());
	return s_cache;
}

static PgVector<void *> &
LiveNonCachedContexts()
{
	static PgVector<void *> s_live(JitCacheAlloc<void *>());
	return s_live;
}

static void
release_provider_context(void *context)
{
	if (context == nullptr)
		return;
	if (g_provider.available && g_provider.vtable.release_context != nullptr)
		g_provider.vtable.release_context(context);
}

static void
trim_deform_jit_cache_at_query_boundary()
{
	if (g_deform_jit_cache_mcxt == nullptr)
		return;
	auto &cache = DeformJitCache();
	while (cache.size() > kMaxDeformJitCacheEntries)
	{
		auto lru_it = std::min_element(
			cache.begin(),
			cache.end(),
			[](const DeformJitCacheEntry &a, const DeformJitCacheEntry &b) {
				return a.last_use_tick < b.last_use_tick;
			});
		if (lru_it == cache.end())
			break;
		if (lru_it->context != nullptr)
			release_provider_context(lru_it->context);
		*lru_it = std::move(cache.back());
		cache.pop_back();
	}
}

static void
clear_all_jit_contexts()
{
	pg_yaap_jit_shm_cache_abort_owned_claims();
	if (g_deform_jit_cache_mcxt == nullptr)
		return;
	auto &cache = DeformJitCache();
	for (auto &entry : cache)
	{
		if (entry.context != nullptr)
		{
			release_provider_context(entry.context);
			entry.context = nullptr;
		}
	}

	auto &live = LiveNonCachedContexts();
	while (!live.empty())
	{
		void *ctx = live.back();
		live.pop_back();
		release_provider_context(ctx);
	}

	/* Release PgVector backing buffers while g_deform_jit_cache_mcxt is still
	 * alive so static destructors at __cxa_finalize become no-ops. */
	yaap::postgres::InvokePgCleanupNoThrow([&]() {
		PgVector<void *>(JitCacheAlloc<void *>()).swap(live);
		PgVector<DeformJitCacheEntry>(JitCacheAlloc<DeformJitCacheEntry>()).swap(cache);
	});
}

static void
unload_provider()
{
	clear_all_jit_contexts();
	if (g_provider.available && g_provider.vtable.set_object_cache_callbacks != nullptr)
		g_provider.vtable.set_object_cache_callbacks(nullptr);
	if (g_provider.available && g_provider.vtable.shutdown != nullptr)
		g_provider.vtable.shutdown();
	if (g_provider.dl_handle != nullptr)
	{
		dlclose(g_provider.dl_handle);
		g_provider.dl_handle = nullptr;
	}
	std::memset(&g_provider.vtable, 0, sizeof(g_provider.vtable));
	g_provider.probed = false;
	g_provider.available = false;
	g_provider.resolved_path[0] = '\0';
	g_provider.unavailable_reason[0] = '\0';
}

static void
pg_yaap_release_jit_on_exit(int /*code*/, Datum /*arg*/)
{
	unload_provider();
}

static void
ensure_exit_hook_registered()
{
	if (g_exit_hook_registered)
		return;
	before_shmem_exit(pg_yaap_release_jit_on_exit, (Datum) 0);
	g_exit_hook_registered = true;
}

static const char *
current_provider_name() noexcept
{
	return YAAP_JIT_DEFAULT_PROVIDER;
}

static PgString
sibling_provider_path(const char *provider_name)
{
	Dl_info dl_info{};
	if (dladdr(reinterpret_cast<const void *>(&pg_yaap_jit_deform_is_available), &dl_info) == 0 ||
		dl_info.dli_fname == nullptr)
		return MakeJitCacheString();
	const char *last_slash = std::strrchr(dl_info.dli_fname, '/');
	if (last_slash == nullptr)
		return MakeJitCacheString();
	PgString dir = MakeJitCacheString(
		dl_info.dli_fname, static_cast<size_t>(last_slash - dl_info.dli_fname));
	dir.append("/");
	dir.append(provider_name);
	dir.append(DLSUFFIX);
	return dir;
}

static PgVector<PgString>
candidate_provider_paths(const char *provider_name)
{
	PgVector<PgString> paths(JitCacheAlloc<PgString>());
	if (std::strchr(provider_name, '/') != nullptr)
	{
		paths.push_back(MakeJitCacheString(provider_name));
		return paths;
	}

	PgString sibling = sibling_provider_path(provider_name);
	if (!sibling.empty())
		paths.push_back(std::move(sibling));

	if (pkglib_path[0] != '\0')
	{
		PgString pkglib = MakeJitCacheString(pkglib_path);
		pkglib.append("/");
		pkglib.append(provider_name);
		pkglib.append(DLSUFFIX);
		if (std::find(paths.begin(), paths.end(), pkglib) == paths.end())
			paths.push_back(std::move(pkglib));
	}
	return paths;
}

static bool
ensure_jit_provider_loaded(const char **failure_reason, const char **backend_name)
{
	const char *wanted = current_provider_name();
	if (g_provider.probed && std::strcmp(g_provider.configured_provider, wanted) == 0 &&
		(!g_pending_provider_invalidate || g_active_jit_exec_depth > 0))
	{
		if (backend_name != nullptr)
		{
			*backend_name = (g_provider.available && g_provider.vtable.backend_name != nullptr)
				? g_provider.vtable.backend_name
				: "unavailable";
		}
		if (failure_reason != nullptr)
			*failure_reason = g_provider.available ? nullptr : g_provider.unavailable_reason;
		return g_provider.available;
	}

	if (g_provider.probed)
	{
		if (g_active_jit_exec_depth > 0)
		{
			/* An outer query on this backend still holds raw JIT function pointers
			 * into the currently loaded provider; defer unloading until depth == 0. */
			g_pending_provider_invalidate = true;
			if (backend_name != nullptr)
				*backend_name = "unavailable";
			if (failure_reason != nullptr)
				*failure_reason = "JIT provider switch deferred while an outer query is active";
			return false;
		}
		g_pending_provider_invalidate = false;
		unload_provider();
	}

	ensure_exit_hook_registered();
	g_provider.probed = true;
	strlcpy(g_provider.configured_provider, wanted, sizeof(g_provider.configured_provider));

	PgVector<PgString> candidates = candidate_provider_paths(wanted);
	PgString chosen_path = MakeJitCacheString();
	for (const auto &cand : candidates)
	{
		if (pg_file_exists(cand.c_str()))
		{
			chosen_path = cand;
			break;
		}
	}

	if (chosen_path.empty())
	{
		g_provider.available = false;
		if (!candidates.empty())
			std::snprintf(g_provider.unavailable_reason, sizeof(g_provider.unavailable_reason),
						  "%s%s not found (searched %s)", wanted, DLSUFFIX, candidates[0].c_str());
		else
			std::snprintf(g_provider.unavailable_reason, sizeof(g_provider.unavailable_reason),
						  "%s%s not found", wanted, DLSUFFIX);
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			elog(DEBUG2, "pg_yaap: JIT provider unavailable pid=%d reason=%s",
				 MyProcPid, g_provider.unavailable_reason);
		if (backend_name != nullptr)
			*backend_name = "unavailable";
		if (failure_reason != nullptr)
			*failure_reason = g_provider.unavailable_reason;
		return false;
	}

	strlcpy(g_provider.resolved_path, chosen_path.c_str(), sizeof(g_provider.resolved_path));
	dlerror();
	void *handle = dlopen(chosen_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (handle == nullptr)
	{
		const char *dl_err = dlerror();
		g_provider.available = false;
		if (dl_err != nullptr && dl_err[0] != '\0')
			strlcpy(g_provider.unavailable_reason, dl_err, sizeof(g_provider.unavailable_reason));
		else
			std::snprintf(g_provider.unavailable_reason, sizeof(g_provider.unavailable_reason),
						  "dlopen failed for %s", chosen_path.c_str());
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			elog(DEBUG2, "pg_yaap: JIT provider dlopen failed pid=%d path=%s reason=%s",
				 MyProcPid, chosen_path.c_str(), g_provider.unavailable_reason);
		if (backend_name != nullptr)
			*backend_name = "unavailable";
		if (failure_reason != nullptr)
			*failure_reason = g_provider.unavailable_reason;
		return false;
	}

	auto init_fn = reinterpret_cast<YaapJitProviderInitFn>(
		dlsym(handle, YAAP_JIT_PROVIDER_INIT_SYMBOL));
	if (init_fn == nullptr)
	{
		const char *dl_err = dlerror();
		g_provider.available = false;
		std::snprintf(g_provider.unavailable_reason, sizeof(g_provider.unavailable_reason),
					  "symbol %s missing in %s%s%s",
					  YAAP_JIT_PROVIDER_INIT_SYMBOL,
					  chosen_path.c_str(),
					  (dl_err != nullptr && dl_err[0] != '\0') ? ": " : "",
					  (dl_err != nullptr && dl_err[0] != '\0') ? dl_err : "");
		dlclose(handle);
		if (backend_name != nullptr)
			*backend_name = "unavailable";
		if (failure_reason != nullptr)
			*failure_reason = g_provider.unavailable_reason;
		return false;
	}

	char init_err[512] = {0};
	YaapJitProviderVTable vt{};
	if (!init_fn(&vt, init_err, sizeof(init_err)) ||
		vt.abi_version != YAAP_JIT_PROVIDER_ABI_VERSION ||
		vt.compile_deform == nullptr ||
		vt.release_context == nullptr)
	{
		g_provider.available = false;
		if (init_err[0] != '\0')
			strlcpy(g_provider.unavailable_reason, init_err, sizeof(g_provider.unavailable_reason));
		else
			std::snprintf(g_provider.unavailable_reason, sizeof(g_provider.unavailable_reason),
						  "provider init failed or ABI mismatch in %s", chosen_path.c_str());
		dlclose(handle);
		if (backend_name != nullptr)
			*backend_name = "unavailable";
		if (failure_reason != nullptr)
			*failure_reason = g_provider.unavailable_reason;
		return false;
	}

	if (vt.set_object_cache_callbacks != nullptr)
		vt.set_object_cache_callbacks(pg_yaap_jit_shm_cache_callbacks());

	g_provider.dl_handle = handle;
	g_provider.vtable = vt;
	g_provider.available = true;
	g_provider.unavailable_reason[0] = '\0';

	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		elog(DEBUG2, "pg_yaap: loaded JIT provider pid=%d name=%s path=%s",
			 MyProcPid,
			 g_provider.vtable.backend_name != nullptr ? g_provider.vtable.backend_name : wanted,
			 chosen_path.c_str());

	if (backend_name != nullptr)
		*backend_name = (g_provider.vtable.backend_name != nullptr)
			? g_provider.vtable.backend_name
			: wanted;
	if (failure_reason != nullptr)
		*failure_reason = nullptr;
	return true;
}

static bool
pg_yaap_jit_deform_supported(TupleDesc desc,
							 const DeformProgram *program,
							 const char **failure_reason)
{
	if (desc == nullptr || program == nullptr)
	{
		if (failure_reason != nullptr)
			*failure_reason = "missing tuple descriptor or deform program";
		return false;
	}
	if (program->ntargets <= 0)
	{
		if (failure_reason != nullptr)
			*failure_reason = "deform program has no target columns";
		return false;
	}
	if (program->last_att_index < 0 || program->last_att_index >= desc->natts)
	{
		if (failure_reason != nullptr)
			*failure_reason = "deform program references attribute outside tuple descriptor";
		return false;
	}
	for (int att_index = 0; att_index <= program->last_att_index; ++att_index)
	{
		CompactAttribute *att = TupleDescCompactAttr(desc, att_index);
		if (att->attlen == -2 || att->attlen < -1 || att->attlen == 0)
		{
			if (failure_reason != nullptr)
				*failure_reason = "cstring or invalid-length attributes are not supported by deform JIT";
			return false;
		}
	}
	for (int i = 0; i < program->ntargets; i++)
	{
		const DeformTarget &target = program->targets[i];
		CompactAttribute *att = TupleDescCompactAttr(desc, target.att_index);

		if (i > 0 && program->targets[i - 1].att_index > target.att_index)
		{
			if (failure_reason != nullptr)
				*failure_reason = "deform targets must be sorted by attribute number";
			return false;
		}
		if (target.att_index < 0 || target.att_index >= desc->natts ||
			target.dst_col >= yaap::core::kDataChunkMaxSlots)
		{
			if (failure_reason != nullptr)
				*failure_reason = "deform target exceeds DataChunk slot limit";
			return false;
		}
		if (att->attisdropped)
		{
			if (failure_reason != nullptr)
				*failure_reason = "dropped attributes are not supported by deform JIT";
			return false;
		}
		if (att->atthasmissing)
		{
			if (failure_reason != nullptr)
				*failure_reason = "missing default attributes are not supported by deform JIT";
			return false;
		}
		if (att->attlen == -2)
		{
			if (failure_reason != nullptr)
				*failure_reason = "cstring attributes are not supported by deform JIT";
			return false;
		}
	}
	return true;
}

static DeformJitCacheKey
build_cache_key(TupleDesc desc, const DeformProgram *program, bool want_batch)
{
	DeformJitCacheKey key;
	key.want_batch = want_batch;
	key.last_att_index = program->last_att_index;
	if (program->last_att_index >= 0)
	{
		key.atts.reserve(static_cast<size_t>(program->last_att_index + 1));
		for (int att_index = 0; att_index <= program->last_att_index; ++att_index)
		{
			CompactAttribute *att = TupleDescCompactAttr(desc, att_index);
			key.atts.push_back(YaapJitAttMeta{
				static_cast<int16_t>(att->attlen),
				static_cast<uint8_t>(att->attalignby),
				static_cast<uint8_t>(att->attnullability != ATTNULLABLE_VALID ? 1 : 0),
				static_cast<uint8_t>(att->attisdropped ? 1 : 0)
			});
		}
	}
	key.targets.reserve(static_cast<size_t>(program->ntargets));
	for (int i = 0; i < program->ntargets; ++i)
	{
		const DeformTarget &t = program->targets[i];
		const Form_pg_attribute tatt = TupleDescAttr(desc, t.att_index);
		/* Domain columns carry atttypmod = -1; decode at the base typmod, or at
		 * the compile-time statistics-sized typmod override for bare NUMERIC. */
		const int32_t typmod = (t.typmod_override >= static_cast<int32_t>(VARHDRSZ))
			? t.typmod_override
			: yaap::postgres::PgEffectiveAttTypmod(tatt->atttypid, tatt->atttypmod);
		key.targets.push_back(YaapJitTargetMeta{
			static_cast<int16_t>(t.att_index),
			t.dst_col,
			static_cast<uint8_t>(t.decode_kind),
			0,
			t.fixed_byte_len,
			static_cast<int32_t>(yaap::postgres::PgGetNumericPrecisionFromTypmod(typmod)),
			static_cast<int32_t>(yaap::postgres::PgGetNumericScaleFromTypmod(typmod)),
			t.chunk_slot,
			0
		});
	}
	return key;
}

}  // namespace

bool
pg_yaap_try_compile_jit_deform_to_datachunk(TupleDesc desc,
											 const DeformProgram *program,
											 JitDeformFunc *out_func,
											 void **out_context,
											 const char **failure_reason,
											 JitDeformBatchFunc *out_batch_func,
											 uint64_t *out_compile_ns,
											 bool *out_cache_hit)
{
	if (out_func != nullptr)
		*out_func = nullptr;
	if (out_batch_func != nullptr)
		*out_batch_func = nullptr;
	if (out_compile_ns != nullptr)
		*out_compile_ns = 0;
	if (out_cache_hit != nullptr)
		*out_cache_hit = false;

	if (!ensure_jit_provider_loaded(failure_reason, nullptr))
		return false;

	if (!pg_yaap_jit_deform_supported(desc, program, failure_reason))
		return false;

	const bool want_batch = (out_batch_func != nullptr);
	const bool use_cache = (out_context == nullptr || *out_context == nullptr);
	DeformJitCacheKey cache_key = build_cache_key(desc, program, want_batch);

	if (use_cache)
	{
		auto &cache = DeformJitCache();
		for (auto &entry : cache)
		{
			if (entry.key == cache_key)
			{
				entry.last_use_tick = ++g_deform_jit_cache_tick;
				if (out_func != nullptr)
					*out_func = entry.fn;
				if (out_batch_func != nullptr)
					*out_batch_func = entry.batch_fn;
				if (out_context != nullptr)
					*out_context = nullptr;
				if (out_compile_ns != nullptr)
					*out_compile_ns = 0;
				if (out_cache_hit != nullptr)
					*out_cache_hit = true;
				if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
					elog(DEBUG2, "pg_yaap: deform JIT L1 cache hit pid=%d targets=%d last_att=%d",
						 MyProcPid, program->ntargets, program->last_att_index);
				return true;
			}
		}
	}

	if (use_cache)
		pg_yaap_jit_shm_cache_preattach();

	YaapJitCompileRequest req{};
	req.abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
	req.layout = &kLayoutInfo;
	req.helpers = &kRuntimeHelpers;
	req.atts = cache_key.atts.data();
	req.natts = static_cast<int32_t>(cache_key.atts.size());
	req.targets = cache_key.targets.data();
	req.ntargets = static_cast<int32_t>(cache_key.targets.size());
	req.last_att_index = program->last_att_index;
	req.want_batch = want_batch;
	req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
	req.bypass_obj_cache = !use_cache;

	YaapJitCompileResult res{};
	char err_buf[512] = {0};
	const bool compiled_ok =
		g_provider.vtable.compile_deform(&req, &res, err_buf, sizeof(err_buf)) &&
		res.scalar_fn != nullptr &&
		(!want_batch || res.batch_fn != nullptr);

	if (!compiled_ok)
	{
		if (res.context != nullptr)
			release_provider_context(res.context);
		strlcpy(g_last_compile_error,
				(err_buf[0] != '\0') ? err_buf : "JIT compilation failed",
				sizeof(g_last_compile_error));
		if (failure_reason != nullptr)
			*failure_reason = g_last_compile_error;
		return false;
	}

	JitDeformFunc scalar_fn = reinterpret_cast<JitDeformFunc>(res.scalar_fn);
	JitDeformBatchFunc batch_fn = reinterpret_cast<JitDeformBatchFunc>(res.batch_fn);

	if (out_func != nullptr)
		*out_func = scalar_fn;
	if (out_batch_func != nullptr)
		*out_batch_func = batch_fn;
	if (out_compile_ns != nullptr)
		*out_compile_ns = res.compile_ns;
	if (out_cache_hit != nullptr)
		*out_cache_hit = res.obj_cache_hit;

	if (use_cache)
	{
		/* Defer LRU eviction (> kMaxDeformJitCacheEntries) to query boundaries
		 * so active scan operators never execute unmapped ORC ResourceTrackers. */
		DeformJitCache().push_back(DeformJitCacheEntry{
			std::move(cache_key),
			res.context,
			scalar_fn,
			batch_fn,
			res.compile_ns,
			++g_deform_jit_cache_tick
		});
		if (out_context != nullptr)
			*out_context = nullptr;
	}
	else
	{
		if (out_context != nullptr)
			*out_context = res.context;
		if (res.context != nullptr)
			LiveNonCachedContexts().push_back(res.context);
	}

	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		elog(DEBUG2,
			 "pg_yaap: deform JIT %s pid=%d provider=%s total_ms=%.3f ir_ms=%.3f opt_ms=%.3f link_ms=%.3f",
			 res.obj_cache_hit ? "SHM .o link hit" : "cold compile",
			 MyProcPid,
			 g_provider.vtable.backend_name != nullptr ? g_provider.vtable.backend_name : "yaap_llvmjit",
			 static_cast<double>(res.compile_ns) / 1e6,
			 static_cast<double>(res.ir_build_ns) / 1e6,
			 static_cast<double>(res.opt_pass_ns) / 1e6,
			 static_cast<double>(res.codegen_link_ns) / 1e6);

	return true;
}

void
pg_yaap_release_llvm_jit_context(void *context)
{
	if (context == nullptr)
		return;
	if (g_deform_jit_cache_mcxt != nullptr)
	{
		auto &live = LiveNonCachedContexts();
		auto it = std::find(live.begin(), live.end(), context);
		if (it != live.end())
			live.erase(it);
	}
	release_provider_context(context);
}

}  // namespace pg_yaap

extern "C" void
pg_yaap_jit_enter_execution(void)
{
	++pg_yaap::g_active_jit_exec_depth;
}

extern "C" void
pg_yaap_jit_leave_execution(void)
{
	pg_yaap::pg_yaap_jit_shm_cache_abort_owned_claims();
	if (pg_yaap::g_active_jit_exec_depth > 0)
		--pg_yaap::g_active_jit_exec_depth;
	if (pg_yaap::g_active_jit_exec_depth > 0)
		return;
	if (pg_yaap::g_pending_provider_invalidate)
	{
		pg_yaap::g_pending_provider_invalidate = false;
		pg_yaap::unload_provider();
		return;
	}
	if (pg_yaap::g_deform_jit_cache_mcxt != nullptr)
	{
		auto &live = pg_yaap::LiveNonCachedContexts();
		while (!live.empty())
		{
			void *ctx = live.back();
			live.pop_back();
			pg_yaap::release_provider_context(ctx);
		}
	}
	pg_yaap::trim_deform_jit_cache_at_query_boundary();
}

extern "C" void
pg_yaap_proc_exit_release_jit_contexts(int /*code*/, Datum /*arg*/)
{
	pg_yaap::pg_yaap_jit_shm_cache_abort_owned_claims();
	if (pg_yaap::g_active_jit_exec_depth > 0)
		return;
	if (pg_yaap::g_pending_provider_invalidate)
	{
		pg_yaap::g_pending_provider_invalidate = false;
		pg_yaap::unload_provider();
		return;
	}
	pg_yaap::clear_all_jit_contexts();
}

extern "C" bool
pg_yaap_jit_deform_is_available(const char **failure_reason, const char **backend_name)
{
	return pg_yaap::ensure_jit_provider_loaded(failure_reason, backend_name);
}

extern "C" void
pg_yaap_jit_invalidate_cache(void)
{
	if (pg_yaap::g_active_jit_exec_depth > 0)
	{
		pg_yaap::g_pending_provider_invalidate = true;
		return;
	}
	pg_yaap::g_pending_provider_invalidate = false;
	pg_yaap::unload_provider();
}
