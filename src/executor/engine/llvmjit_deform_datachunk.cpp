extern "C" {
#include "postgres.h"

#ifdef USE_LLVM

#include <llvm-c/Core.h>

#include "access/htup_details.h"
#include "access/tupmacs.h"
#include "access/tupdesc_details.h"
#include "fmgr.h"
#include "jit/jit.h"
#include "jit/llvmjit.h"
#include "jit/llvmjit_emit.h"
#include "miscadmin.h"
#include "storage/fd.h"
#include "storage/ipc.h"
#include "utils/builtins.h"
#include "utils/numeric.h"
#include "utils/resowner.h"
#include "varatt.h"
#endif
}

#include "yaap_engine.hpp"
#include "llvmjit_deform_datachunk.h"

#ifdef USE_LLVM

#include <algorithm>
#include <dlfcn.h>
#include <cstdio>
#include <vector>

extern "C" bool pg_yaap_trace_hooks;

namespace pg_yaap {

typedef void *(*llvm_create_context_type)(int);
typedef char *(*llvm_expand_funcname_type)(void *, const char *);
typedef void *(*llvm_get_function_type)(void *, const char *);
typedef LLVMModuleRef (*llvm_mutable_module_type)(LLVMJitContext *);
typedef LLVMTypeRef (*llvm_pg_var_type_type)(const char *);
typedef void (*llvm_release_context_direct_type)(LLVMJitContext *);
typedef void (*llvm_jit_provider_init_type)(JitProviderCallbacks *);

static llvm_create_context_type pg_llvm_create_context = nullptr;
static llvm_expand_funcname_type pg_llvm_expand_funcname = nullptr;
static llvm_get_function_type pg_llvm_get_function = nullptr;
static llvm_mutable_module_type pg_llvm_mutable_module = nullptr;
static llvm_pg_var_type_type pg_llvm_pg_var_type = nullptr;
static llvm_release_context_direct_type pg_llvm_release_context_direct = nullptr;
static JitProviderReleaseContextCB pg_llvm_provider_release_context = nullptr;
static std::vector<JitContext *> pg_yaap_live_jit_contexts;
static uint64_t pg_yaap_deform_jit_serial = 0;

static void
release_llvm_context_impl(LLVMJitContext *context)
{
	if (context == nullptr)
		return;
	if (pg_llvm_release_context_direct != nullptr)
	{
		pg_llvm_release_context_direct(context);
		return;
	}
	if (pg_llvm_provider_release_context != nullptr)
	{
		pg_llvm_provider_release_context(&context->base);
		pfree(context);
	}
}

static void
unregister_jit_context(JitContext *context)
{
	auto it = std::find(pg_yaap_live_jit_contexts.begin(),
						pg_yaap_live_jit_contexts.end(),
						context);
	if (it != pg_yaap_live_jit_contexts.end())
		pg_yaap_live_jit_contexts.erase(it);
}

static bool
jit_symbols_resolved()
{
	return pg_llvm_create_context != nullptr &&
		pg_llvm_expand_funcname != nullptr &&
		pg_llvm_get_function != nullptr &&
		pg_llvm_mutable_module != nullptr &&
		pg_llvm_pg_var_type != nullptr &&
		(pg_llvm_release_context_direct != nullptr ||
		 pg_llvm_provider_release_context != nullptr);
}

static bool
resolve_jit_symbols_from_handle(void *h)
{
	llvm_create_context_type create_context;
	llvm_expand_funcname_type expand_funcname;
	llvm_get_function_type get_function;
	llvm_mutable_module_type mutable_module;
	llvm_pg_var_type_type pg_var_type;
	llvm_release_context_direct_type release_context_direct;
	llvm_jit_provider_init_type provider_init;
	JitProviderCallbacks callbacks{};

	if (!h)
		return false;

	create_context = (llvm_create_context_type) dlsym(h, "llvm_create_context");
	expand_funcname = (llvm_expand_funcname_type) dlsym(h, "llvm_expand_funcname");
	get_function = (llvm_get_function_type) dlsym(h, "llvm_get_function");
	mutable_module = (llvm_mutable_module_type) dlsym(h, "llvm_mutable_module");
	pg_var_type = (llvm_pg_var_type_type) dlsym(h, "llvm_pg_var_type");
	release_context_direct = (llvm_release_context_direct_type) dlsym(h, "llvm_release_context_direct");
	provider_init = (llvm_jit_provider_init_type) dlsym(h, "_PG_jit_provider_init");
	if (provider_init != nullptr)
		provider_init(&callbacks);

	if (create_context == nullptr ||
		expand_funcname == nullptr ||
		get_function == nullptr ||
		mutable_module == nullptr ||
		pg_var_type == nullptr ||
		(release_context_direct == nullptr && callbacks.release_context == nullptr))
		return false;

	pg_llvm_create_context = create_context;
	pg_llvm_expand_funcname = expand_funcname;
	pg_llvm_get_function = get_function;
	pg_llvm_mutable_module = mutable_module;
	pg_llvm_pg_var_type = pg_var_type;
	pg_llvm_release_context_direct = release_context_direct;
	pg_llvm_provider_release_context = callbacks.release_context;
	return true;
}

static bool
resolve_jit_symbols_from_process()
{
	void *h = dlopen(NULL, RTLD_NOW | RTLD_GLOBAL);

	return resolve_jit_symbols_from_handle(h);
}

static bool
resolve_jit_symbols_from_provider(const char *provider_path)
{
	void *h;
	bool resolved;

	h = dlopen(provider_path, RTLD_NOW | RTLD_GLOBAL);
	if (!h)
		return false;

	resolved = resolve_jit_symbols_from_handle(h);
	dlclose(h);
	return resolved;
}

static bool
load_jit_symbols(const char **failure_reason)
{
	char provider_path[MAXPGPATH];
	const char *provider_name;

	if (jit_symbols_resolved())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: deform JIT pid=%d reusing already-resolved LLVM entry points",
				 MyProcPid);
		return true;
	}
	if (resolve_jit_symbols_from_process())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: deform JIT pid=%d resolved LLVM entry points from process",
				 MyProcPid);
		return true;
	}

	provider_name = (jit_provider != nullptr && jit_provider[0] != '\0') ?
		jit_provider : "llvmjit";
	snprintf(provider_path, sizeof(provider_path), "%s/%s%s",
			 pkglib_path, provider_name, DLSUFFIX);

	if (!pg_file_exists(provider_path))
	{
		if (failure_reason != nullptr)
			*failure_reason = "configured JIT provider library is not present";
		return false;
	}

	load_file(provider_path, false);
	if (resolve_jit_symbols_from_process())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: deform JIT pid=%d loaded provider %s and resolved LLVM entry points",
				 MyProcPid, provider_name);
		return true;
	}
	if (resolve_jit_symbols_from_provider(provider_path))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: deform JIT pid=%d resolved LLVM entry points from provider handle %s",
				 MyProcPid, provider_name);
		return true;
	}

	if (failure_reason != nullptr)
		*failure_reason = "loaded JIT provider but LLVM entry points are unavailable";
	return false;
}

void
pg_yaap_register_llvm_jit_context(JitContext *context)
{
	if (context == nullptr)
		return;
	if (std::find(pg_yaap_live_jit_contexts.begin(),
				  pg_yaap_live_jit_contexts.end(),
				  context) == pg_yaap_live_jit_contexts.end())
		pg_yaap_live_jit_contexts.push_back(context);
}

void
pg_yaap_release_llvm_jit_context(JitContext *context)
{
	if (context == nullptr)
		return;
	unregister_jit_context(context);
	if (!load_jit_symbols(nullptr))
		return;
	release_llvm_context_impl(reinterpret_cast<LLVMJitContext *>(context));
}

static size_t
pg_yaap_release_all_registered_llvm_jit_contexts_for_proc_exit()
{
	size_t released = 0;

	if (!load_jit_symbols(nullptr))
		return 0;
	while (!pg_yaap_live_jit_contexts.empty())
	{
		JitContext *context = pg_yaap_live_jit_contexts.back();

		pg_yaap_live_jit_contexts.pop_back();
		if (context == nullptr)
			continue;
		release_llvm_context_impl(reinterpret_cast<LLVMJitContext *>(context));
		released++;
	}
	return released;
}

}  /* namespace pg_yaap */

extern "C" void pg_yaap_proc_exit_release_jit_contexts(int code, Datum arg);

extern "C" void
pg_yaap_proc_exit_release_jit_contexts(int /*code*/, Datum /*arg*/)
{
	(void) pg_yaap::pg_yaap_release_all_registered_llvm_jit_contexts_for_proc_exit();
}

namespace pg_yaap {

static inline LLVMValueRef
pg_yaap_l_sizet_const(LLVMTypeRef type_sizet, size_t i)
{
	return LLVMConstInt(type_sizet, i, false);
}

static inline LLVMValueRef
pg_yaap_l_ptr_const(LLVMTypeRef type_sizet, void *ptr, LLVMTypeRef type)
{
	LLVMValueRef c = LLVMConstInt(type_sizet, (uintptr_t) ptr, false);
	return LLVMConstIntToPtr(c, type);
}

static bool
pg_yaap_jit_deform_supported(TupleDesc desc,
							  const DeformProgram *program,
							  const char **failure_reason)
{
	if (desc == nullptr || program == nullptr) {
		if (failure_reason != nullptr)
			*failure_reason = "missing tuple descriptor or deform program";
		return false;
	}
	if (program->ntargets <= 0)
		return false;
	if (program->last_att_index < 0 || program->last_att_index >= desc->natts) {
		if (failure_reason != nullptr)
			*failure_reason = "deform program references attribute outside tuple descriptor";
		return false;
	}
	for (int i = 0; i < program->ntargets; i++) {
		const DeformTarget &target = program->targets[i];
		CompactAttribute *att = TupleDescCompactAttr(desc, target.att_index);

		if (i > 0 && program->targets[i - 1].att_index > target.att_index) {
			if (failure_reason != nullptr)
				*failure_reason = "deform targets must be sorted by attribute number";
			return false;
		}
		if (target.att_index < 0 || target.att_index >= desc->natts || target.dst_col >= kMaxDeformTargets) {
			if (failure_reason != nullptr)
				*failure_reason = "deform target exceeds fixed column limit";
			return false;
		}
		if (att->attisdropped) {
			if (failure_reason != nullptr)
				*failure_reason = "dropped attributes are not supported by deform JIT";
			return false;
		}
		/* atthasmissing is intentionally not rejected here. The JIT-generated code
		 * has attunavail blocks that null out targets for short tuples. */
			if (att->attlen == -2) {
				if (failure_reason != nullptr)
					*failure_reason = "cstring attributes are not supported by deform JIT";
				return false;
			}
		}
		return true;
	}

static constexpr int kJitFastNumericScale = 2;

static void pg_yaap_jit_store_numeric_int64_fast(const char *ptr, int64_t *dst) {
	DecodeNumeric64ToSlot(ptr, 18, kJitFastNumericScale, dst);
}

static void pg_yaap_jit_store_numeric64_scaled(const char *ptr,
                                               int64_t *dst,
                                               int32_t target_prec,
                                               int32_t target_scale) {
	DecodeNumeric64ToSlot(ptr, target_prec, target_scale, dst);
}

static void pg_yaap_jit_store_numeric128_scaled(const char *ptr,
                                                void *dst,
                                                int32_t target_scale) {
	DecodeNumeric128ToSlot(ptr, target_scale, reinterpret_cast<NumericWideInt *>(dst));
}

static void pg_yaap_jit_store_stringref(const char *ptr, void *dst) {
	struct varlena *v = (struct varlena *) ptr;
	struct varlena *detoasted = VARATT_IS_EXTENDED(v) ? pg_detoast_datum_packed(v) : v;
	char *vptr = VARDATA_ANY(detoasted);
	int len = VARSIZE_ANY_EXHDR(detoasted);
	uint64_t pref = 0;
	if (len > 0)
		memcpy(&pref, vptr, len > 8 ? 8 : len);
	((uint32_t*)dst)[0] = len;
	((uint32_t*)dst)[1] = 0;
	((uint64_t*)((char*)dst + 8))[0] = pref;
	if (detoasted != v)
		pfree(detoasted);
}

static void
pg_yaap_jit_store_stringref_owned(const char *ptr, void *dst, void *chunk_ptr)
{
	DataChunk<DEFAULT_CHUNK_SIZE> *chunk =
		reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr);
	VecStringRef ref;
	struct varlena *v;
	struct varlena *detoasted;
	char *vptr;
	int len;

	if (chunk == nullptr)
	{
		pg_yaap_jit_store_stringref(ptr, dst);
		return;
	}

	v = (struct varlena *) ptr;
	detoasted = VARATT_IS_EXTENDED(v) ? pg_detoast_datum_packed(v) : v;
	vptr = VARDATA_ANY(detoasted);
	len = VARSIZE_ANY_EXHDR(detoasted);
	ref = chunk->store_string_bytes(vptr, (uint32_t) len);
	memcpy(dst, &ref, sizeof(ref));
	if (detoasted != v)
		pfree(detoasted);
}

static void
pg_yaap_jit_store_nameref_owned(const char *ptr, void *dst, void *chunk_ptr)
{
	DataChunk<DEFAULT_CHUNK_SIZE> *chunk =
		reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr);
	uint32_t len = static_cast<uint32_t>(strnlen(ptr, NAMEDATALEN));
	if (chunk == nullptr)
	{
		uint64_t pref = 0;
		if (len > 0)
			memcpy(&pref, ptr, len > 8 ? 8 : len);
		((uint32_t *) dst)[0] = len;
		((uint32_t *) dst)[1] = 0;
		((uint64_t *) ((char *) dst + 8))[0] = pref;
		return;
	}
	VecStringRef ref = chunk->store_string_bytes(ptr, len);
	memcpy(dst, &ref, sizeof(ref));
}

/*
 * Bug G: BPCHAR(1) payload lives behind the varlena header; emitting the raw
 * datum byte yields garbage and breaks HashAgg dedupe. This helper performs
 * the varlena header skip that the JIT switch case for kBpchar1 calls into,
 * so that l_returnflag / l_linestatus reach the int32 column as the actual
 * character byte.
 */
static void pg_yaap_jit_store_bpchar1_uint8(const char *ptr, uint8_t *dst)
{
	struct varlena *v = (struct varlena *) ptr;
	const char *vptr = VARDATA_ANY(v);
	int len = VARSIZE_ANY_EXHDR(v);
	*dst = (len > 0) ? static_cast<uint8_t>(vptr[0]) : 0;
}

static void
jit_deform_fixed_bytes(const char *ptr, void *dst, void *chunk_ptr, uint32_t len)
{
	DataChunk<DEFAULT_CHUNK_SIZE> *chunk =
		reinterpret_cast<DataChunk<DEFAULT_CHUNK_SIZE> *>(chunk_ptr);
	if (chunk == nullptr)
	{
		uint64_t pref = 0;
		if (len > 0)
			memcpy(&pref, ptr, len > 8 ? 8 : len);
		((uint32_t *) dst)[0] = len;
		((uint32_t *) dst)[1] = 0;
		((uint64_t *) ((char *) dst + 8))[0] = pref;
		return;
	}
	VecStringRef ref = chunk->store_string_bytes(ptr, len);
	memcpy(dst, &ref, sizeof(ref));
}

static LLVMValueRef
build_numeric_scale2_fast_store_helper(LLVMModuleRef mod,
										 LLVMContextRef lc,
										 LLVMTypeRef num_fn_ty,
										 LLVMValueRef v_num_fallback_fn,
										 const char *parent_funcname)
{
	LLVMTypeRef type_i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef type_i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef type_i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef type_i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef type_i64 = LLVMInt64TypeInContext(lc);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);
	LLVMValueRef v_func;
	LLVMValueRef v_ptr;
	LLVMValueRef v_dst;
	LLVMValueRef payload_ptr_p;
	LLVMValueRef payload_size_p;
	LLVMValueRef digits_ptr_p;
	LLVMValueRef ndigits_p;
	LLVMValueRef weight_p;
	LLVMValueRef negative_p;
	LLVMValueRef accum_p;
	LLVMValueRef idx_p;
	LLVMValueRef frac_digit_p;
	LLVMBasicBlockRef b_entry;
	LLVMBasicBlockRef b_oneb;
	LLVMBasicBlockRef b_fourb;
	LLVMBasicBlockRef b_parse;
	LLVMBasicBlockRef b_parse_dispatch;
	LLVMBasicBlockRef b_short;
	LLVMBasicBlockRef b_long;
	LLVMBasicBlockRef b_decode_init;
	LLVMBasicBlockRef b_int_cond;
	LLVMBasicBlockRef b_int_body;
	LLVMBasicBlockRef b_int_load_digit;
	LLVMBasicBlockRef b_int_latch;
	LLVMBasicBlockRef b_frac_prep;
	LLVMBasicBlockRef b_frac_load;
	LLVMBasicBlockRef b_frac_check;
	LLVMBasicBlockRef b_trailing_cond;
	LLVMBasicBlockRef b_trailing_body;
	LLVMBasicBlockRef b_store;
	LLVMBasicBlockRef b_fallback;
	char helper_name[128];

	auto load_i8 = [&](LLVMValueRef ptr, const char *name) {
		LLVMValueRef v = LLVMBuildLoad2(b, type_i8, ptr, name);
		LLVMSetAlignment(v, 1);
		return v;
	};
	auto load_i16_from_i8 = [&](LLVMValueRef ptr, const char *name) {
		LLVMValueRef p = LLVMBuildBitCast(b, ptr, l_ptr(type_i16), "");
		LLVMValueRef v = LLVMBuildLoad2(b, type_i16, p, name);
		LLVMSetAlignment(v, 1);
		return v;
	};
	auto load_i32_from_i8 = [&](LLVMValueRef ptr, const char *name) {
		LLVMValueRef p = LLVMBuildBitCast(b, ptr, l_ptr(type_i32), "");
		LLVMValueRef v = LLVMBuildLoad2(b, type_i32, p, name);
		LLVMSetAlignment(v, 1);
		return v;
	};
	auto gep_i8 = [&](LLVMValueRef base, LLVMValueRef idx, const char *name) {
		LLVMValueRef idxs[1] = {idx};
		return LLVMBuildGEP2(b, type_i8, base, idxs, 1, name);
	};
	auto gep_const_i8 = [&](LLVMValueRef base, int offset, const char *name) {
		LLVMValueRef idx = LLVMConstInt(type_i32, offset, false);
		return gep_i8(base, idx, name);
	};

	snprintf(helper_name, sizeof(helper_name), "%s_numeric_s2_fast", parent_funcname);
	v_func = LLVMAddFunction(mod, helper_name, num_fn_ty);
	LLVMSetLinkage(v_func, LLVMInternalLinkage);
	v_ptr = LLVMGetParam(v_func, 0);
	v_dst = LLVMGetParam(v_func, 1);

	b_entry = LLVMAppendBasicBlockInContext(lc, v_func, "entry");
	b_oneb = LLVMAppendBasicBlockInContext(lc, v_func, "oneb");
	b_fourb = LLVMAppendBasicBlockInContext(lc, v_func, "fourb");
	b_parse = LLVMAppendBasicBlockInContext(lc, v_func, "parse");
	b_parse_dispatch = LLVMAppendBasicBlockInContext(lc, v_func, "parse_dispatch");
	b_short = LLVMAppendBasicBlockInContext(lc, v_func, "short");
	b_long = LLVMAppendBasicBlockInContext(lc, v_func, "long");
	b_decode_init = LLVMAppendBasicBlockInContext(lc, v_func, "decode_init");
	b_int_cond = LLVMAppendBasicBlockInContext(lc, v_func, "int_cond");
	b_int_body = LLVMAppendBasicBlockInContext(lc, v_func, "int_body");
	b_int_load_digit = LLVMAppendBasicBlockInContext(lc, v_func, "int_load_digit");
	b_int_latch = LLVMAppendBasicBlockInContext(lc, v_func, "int_latch");
	b_frac_prep = LLVMAppendBasicBlockInContext(lc, v_func, "frac_prep");
	b_frac_load = LLVMAppendBasicBlockInContext(lc, v_func, "frac_load");
	b_frac_check = LLVMAppendBasicBlockInContext(lc, v_func, "frac_check");
	b_trailing_cond = LLVMAppendBasicBlockInContext(lc, v_func, "trailing_cond");
	b_trailing_body = LLVMAppendBasicBlockInContext(lc, v_func, "trailing_body");
	b_store = LLVMAppendBasicBlockInContext(lc, v_func, "store");
	b_fallback = LLVMAppendBasicBlockInContext(lc, v_func, "fallback");

	LLVMPositionBuilderAtEnd(b, b_entry);
	payload_ptr_p = LLVMBuildAlloca(b, l_ptr(type_i8), "payload_ptr");
	payload_size_p = LLVMBuildAlloca(b, type_i32, "payload_size");
	digits_ptr_p = LLVMBuildAlloca(b, l_ptr(type_i8), "digits_ptr");
	ndigits_p = LLVMBuildAlloca(b, type_i32, "ndigits");
	weight_p = LLVMBuildAlloca(b, type_i32, "weight");
	negative_p = LLVMBuildAlloca(b, type_i1, "negative");
	accum_p = LLVMBuildAlloca(b, type_i64, "accum");
	idx_p = LLVMBuildAlloca(b, type_i32, "idx");
	frac_digit_p = LLVMBuildAlloca(b, type_i32, "frac_digit");
	{
		LLVMValueRef v_first_byte = load_i8(v_ptr, "varhdr1");
#ifdef WORDS_BIGENDIAN
		LLVMValueRef v_is_1b =
			LLVMBuildICmp(b, LLVMIntEQ,
						  LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0x80, false), ""),
						  LLVMConstInt(type_i8, 0x80, false),
						  "is_1b");
#else
		LLVMValueRef v_is_1b =
			LLVMBuildICmp(b, LLVMIntEQ,
						  LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0x01, false), ""),
						  LLVMConstInt(type_i8, 0x01, false),
						  "is_1b");
#endif
		LLVMBuildCondBr(b, v_is_1b, b_oneb, b_fourb);
	}

	LLVMPositionBuilderAtEnd(b, b_oneb);
	{
		LLVMValueRef v_first_byte = load_i8(v_ptr, "oneb_hdr");
#ifdef WORDS_BIGENDIAN
		LLVMValueRef v_is_external =
			LLVMBuildICmp(b, LLVMIntEQ, v_first_byte,
						  LLVMConstInt(type_i8, 0x80, false), "is_external");
		LLVMValueRef v_total_size =
			LLVMBuildZExt(b,
						  LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0x7F, false), ""),
						  type_i32,
						  "oneb_size");
#else
		LLVMValueRef v_is_external =
			LLVMBuildICmp(b, LLVMIntEQ, v_first_byte,
						  LLVMConstInt(type_i8, 0x01, false), "is_external");
		LLVMValueRef v_total_size =
			LLVMBuildZExt(b,
						  LLVMBuildLShr(b, v_first_byte, LLVMConstInt(type_i8, 1, false), ""),
						  type_i32,
						  "oneb_size");
#endif
		LLVMValueRef v_valid_size =
			LLVMBuildICmp(b, LLVMIntUGE, v_total_size, LLVMConstInt(type_i32, 1, false), "oneb_valid");
		LLVMValueRef v_ok = LLVMBuildAnd(b,
										 LLVMBuildNot(b, v_is_external, ""),
										 v_valid_size,
										 "oneb_ok");
		LLVMBuildStore(b, gep_const_i8(v_ptr, 1, ""), payload_ptr_p);
		LLVMBuildStore(b,
					   LLVMBuildSub(b, v_total_size, LLVMConstInt(type_i32, 1, false), ""),
					   payload_size_p);
		LLVMBuildCondBr(b, v_ok, b_parse, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_fourb);
	{
		LLVMValueRef v_first_byte = load_i8(v_ptr, "fourb_hdr1");
		LLVMValueRef v_header32 = load_i32_from_i8(v_ptr, "fourb_hdr");
#ifdef WORDS_BIGENDIAN
		LLVMValueRef v_is_compressed =
			LLVMBuildICmp(b, LLVMIntEQ,
						  LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0xC0, false), ""),
						  LLVMConstInt(type_i8, 0x40, false),
						  "is_compressed");
		LLVMValueRef v_total_size =
			LLVMBuildAnd(b, v_header32, LLVMConstInt(type_i32, 0x3FFFFFFF, false), "fourb_size");
#else
		LLVMValueRef v_is_compressed =
			LLVMBuildICmp(b, LLVMIntEQ,
						  LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0x03, false), ""),
						  LLVMConstInt(type_i8, 0x02, false),
						  "is_compressed");
		LLVMValueRef v_total_size =
			LLVMBuildAnd(b,
						 LLVMBuildLShr(b, v_header32, LLVMConstInt(type_i32, 2, false), ""),
						 LLVMConstInt(type_i32, 0x3FFFFFFF, false),
						 "fourb_size");
#endif
		LLVMValueRef v_valid_size =
			LLVMBuildICmp(b, LLVMIntUGE, v_total_size, LLVMConstInt(type_i32, 4, false), "fourb_valid");
		LLVMValueRef v_ok = LLVMBuildAnd(b,
										 LLVMBuildNot(b, v_is_compressed, ""),
										 v_valid_size,
										 "fourb_ok");
		LLVMBuildStore(b, gep_const_i8(v_ptr, 4, ""), payload_ptr_p);
		LLVMBuildStore(b,
					   LLVMBuildSub(b, v_total_size, LLVMConstInt(type_i32, 4, false), ""),
					   payload_size_p);
		LLVMBuildCondBr(b, v_ok, b_parse, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_parse);
	{
		LLVMValueRef v_payload_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), payload_ptr_p, "payload_ptr");
		LLVMValueRef v_payload_size = LLVMBuildLoad2(b, type_i32, payload_size_p, "payload_size");
		LLVMValueRef v_header16;
		LLVMValueRef v_signmask;
		LLVMValueRef v_is_special;

		(void) v_payload_size;
		v_header16 = load_i16_from_i8(v_payload_ptr, "numeric_hdr");
		v_signmask = LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0xC000, false), "signmask");
		v_is_special =
			LLVMBuildICmp(b, LLVMIntEQ, v_signmask,
						  LLVMConstInt(type_i16, 0xC000, false), "is_special");
		LLVMBuildCondBr(b, v_is_special, b_fallback, b_parse_dispatch);
	}

	LLVMPositionBuilderAtEnd(b, b_parse_dispatch);
	{
		LLVMValueRef v_payload_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), payload_ptr_p, "payload_ptr");
		LLVMValueRef v_header16 = load_i16_from_i8(v_payload_ptr, "numeric_hdr_dispatch");
		LLVMValueRef v_signmask = LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0xC000, false), "signmask_dispatch");
		LLVMValueRef v_is_short =
			LLVMBuildICmp(b, LLVMIntEQ, v_signmask,
						  LLVMConstInt(type_i16, 0x8000, false), "is_short_dispatch");
		LLVMBuildCondBr(b, v_is_short, b_short, b_long);
	}

	LLVMPositionBuilderAtEnd(b, b_short);
	{
		LLVMValueRef v_payload_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), payload_ptr_p, "payload_ptr");
		LLVMValueRef v_payload_size = LLVMBuildLoad2(b, type_i32, payload_size_p, "payload_size");
		LLVMValueRef v_header16 = load_i16_from_i8(v_payload_ptr, "short_hdr");
		LLVMValueRef v_body_bytes;
		LLVMValueRef v_weight_bits;
		LLVMValueRef v_weight_signed;
		LLVMValueRef v_dscale;
		LLVMValueRef v_negative;
		LLVMValueRef v_valid;

		v_valid = LLVMBuildICmp(b, LLVMIntUGE, v_payload_size, LLVMConstInt(type_i32, 2, false), "short_has_hdr");
		v_body_bytes = LLVMBuildSub(b, v_payload_size, LLVMConstInt(type_i32, 2, false), "short_body");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntEQ,
											 LLVMBuildAnd(b, v_body_bytes, LLVMConstInt(type_i32, 1, false), ""),
											 LLVMConstInt(type_i32, 0, false),
											 "short_even"),
							   "short_valid");
		v_dscale = LLVMBuildAnd(b,
								LLVMBuildLShr(b,
											  LLVMBuildZExt(b,
															LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x1F80, false), ""),
															type_i32, ""),
											  LLVMConstInt(type_i32, 7, false), ""),
								LLVMConstInt(type_i32, 0xFF, false),
								"short_dscale");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntULE, v_dscale, LLVMConstInt(type_i32, kJitFastNumericScale, false), ""),
							   "short_scale_ok");
		v_weight_bits =
			LLVMBuildZExt(b, LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x003F, false), ""), type_i32, "short_weight_bits");
		v_weight_signed =
			LLVMBuildSelect(b,
							LLVMBuildICmp(b, LLVMIntNE,
										  LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x0040, false), ""),
										  LLVMConstInt(type_i16, 0, false),
										  "short_weight_neg"),
							LLVMBuildOr(b, v_weight_bits, LLVMConstInt(type_i32, ~0x003F, true), ""),
							v_weight_bits,
							"short_weight");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntSLE, v_weight_signed, LLVMConstInt(type_i32, 3, true), ""),
							   "short_weight_ok");
		v_negative =
			LLVMBuildICmp(b, LLVMIntNE,
						  LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x2000, false), ""),
						  LLVMConstInt(type_i16, 0, false),
						  "short_negative");
		LLVMBuildStore(b, gep_const_i8(v_payload_ptr, 2, ""), digits_ptr_p);
		LLVMBuildStore(b, LLVMBuildLShr(b, v_body_bytes, LLVMConstInt(type_i32, 1, false), ""), ndigits_p);
		LLVMBuildStore(b, v_weight_signed, weight_p);
		LLVMBuildStore(b, v_negative, negative_p);
		LLVMBuildCondBr(b, v_valid, b_decode_init, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_long);
	{
		LLVMValueRef v_payload_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), payload_ptr_p, "payload_ptr");
		LLVMValueRef v_payload_size = LLVMBuildLoad2(b, type_i32, payload_size_p, "payload_size");
		LLVMValueRef v_header16 = load_i16_from_i8(v_payload_ptr, "long_hdr");
		LLVMValueRef v_body_bytes;
		LLVMValueRef v_dscale;
		LLVMValueRef v_negative;
		LLVMValueRef v_valid;
		LLVMValueRef v_weight =
			LLVMBuildSExt(b,
						  load_i16_from_i8(gep_const_i8(v_payload_ptr, 2, ""),
										 "long_weight"),
						  type_i32,
						  "long_weight32");

		v_valid = LLVMBuildICmp(b, LLVMIntUGE, v_payload_size, LLVMConstInt(type_i32, 4, false), "long_has_hdr");
		v_body_bytes = LLVMBuildSub(b, v_payload_size, LLVMConstInt(type_i32, 4, false), "long_body");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntEQ,
											 LLVMBuildAnd(b, v_body_bytes, LLVMConstInt(type_i32, 1, false), ""),
											 LLVMConstInt(type_i32, 0, false),
											 "long_even"),
							   "long_valid");
		v_dscale =
			LLVMBuildAnd(b,
						 LLVMBuildZExt(b,
									   LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x3FFF, false), ""),
									   type_i32,
									   ""),
						 LLVMConstInt(type_i32, 0x3FFF, false),
						 "long_dscale");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntULE, v_dscale, LLVMConstInt(type_i32, kJitFastNumericScale, false), ""),
							   "long_scale_ok");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntSLE, v_weight, LLVMConstInt(type_i32, 3, true), ""),
							   "long_weight_ok");
		v_negative =
			LLVMBuildICmp(b, LLVMIntEQ,
						  LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0xC000, false), ""),
						  LLVMConstInt(type_i16, 0x4000, false),
						  "long_negative");
		LLVMBuildStore(b, gep_const_i8(v_payload_ptr, 4, ""), digits_ptr_p);
		LLVMBuildStore(b, LLVMBuildLShr(b, v_body_bytes, LLVMConstInt(type_i32, 1, false), ""), ndigits_p);
		LLVMBuildStore(b, v_weight, weight_p);
		LLVMBuildStore(b, v_negative, negative_p);
		LLVMBuildCondBr(b, v_valid, b_decode_init, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_decode_init);
	LLVMBuildStore(b, LLVMConstInt(type_i64, 0, false), accum_p);
	LLVMBuildStore(b, LLVMConstInt(type_i32, 0, false), idx_p);
	LLVMBuildBr(b, b_int_cond);

	LLVMPositionBuilderAtEnd(b, b_int_cond);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "idx");
		LLVMValueRef v_weight = LLVMBuildLoad2(b, type_i32, weight_p, "weight");
		LLVMValueRef v_continue =
			LLVMBuildICmp(b, LLVMIntSLE, v_idx, v_weight, "int_continue");
		LLVMBuildCondBr(b, v_continue, b_int_body, b_frac_prep);
	}

	LLVMPositionBuilderAtEnd(b, b_int_body);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "idx");
		LLVMValueRef v_ndigits = LLVMBuildLoad2(b, type_i32, ndigits_p, "ndigits");
		LLVMValueRef v_has_digit =
			LLVMBuildICmp(b, LLVMIntSLT, v_idx, v_ndigits, "has_digit");
		LLVMValueRef v_accum =
			LLVMBuildMul(b, LLVMBuildLoad2(b, type_i64, accum_p, "accum"),
						 LLVMConstInt(type_i64, VOLVEC_NBASE, false),
						 "accum_mul");
		LLVMBuildStore(b, v_accum, accum_p);
		LLVMBuildCondBr(b, v_has_digit, b_int_load_digit, b_int_latch);
	}

	LLVMPositionBuilderAtEnd(b, b_int_load_digit);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "idx");
		LLVMValueRef v_digits_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), digits_ptr_p, "digits_ptr");
		LLVMValueRef v_digit_ptr =
			gep_i8(v_digits_ptr,
				   LLVMBuildMul(b, v_idx, LLVMConstInt(type_i32, 2, false), ""),
				   "");
		LLVMValueRef v_digit =
			LLVMBuildSExt(b, load_i16_from_i8(v_digit_ptr, "digit"), type_i64, "digit64");
		LLVMBuildStore(b,
					   LLVMBuildAdd(b, LLVMBuildLoad2(b, type_i64, accum_p, "accum"), v_digit, "accum_add"),
					   accum_p);
		LLVMBuildBr(b, b_int_latch);
	}

	LLVMPositionBuilderAtEnd(b, b_int_latch);
	LLVMBuildStore(b,
				   LLVMBuildAdd(b, LLVMBuildLoad2(b, type_i32, idx_p, "idx"),
								LLVMConstInt(type_i32, 1, false), "idx_next"),
				   idx_p);
	LLVMBuildBr(b, b_int_cond);

	LLVMPositionBuilderAtEnd(b, b_frac_prep);
	{
		LLVMValueRef v_weight = LLVMBuildLoad2(b, type_i32, weight_p, "weight");
		LLVMValueRef v_frac_index =
			LLVMBuildAdd(b, v_weight, LLVMConstInt(type_i32, 1, false), "frac_index");
		LLVMValueRef v_ndigits = LLVMBuildLoad2(b, type_i32, ndigits_p, "ndigits");
		LLVMValueRef v_in_range =
			LLVMBuildAnd(b,
						 LLVMBuildICmp(b, LLVMIntSGE, v_frac_index, LLVMConstInt(type_i32, 0, false), ""),
						 LLVMBuildICmp(b, LLVMIntSLT, v_frac_index, v_ndigits, ""),
						 "frac_in_range");
		LLVMBuildStore(b, LLVMConstInt(type_i32, 0, false), frac_digit_p);
		LLVMBuildStore(b, v_frac_index, idx_p);
		LLVMBuildCondBr(b, v_in_range, b_frac_load, b_frac_check);
	}

	LLVMPositionBuilderAtEnd(b, b_frac_load);
	{
		LLVMValueRef v_frac_index = LLVMBuildLoad2(b, type_i32, idx_p, "frac_index");
		LLVMValueRef v_digits_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), digits_ptr_p, "digits_ptr");
		LLVMValueRef v_digit_ptr =
			gep_i8(v_digits_ptr,
				   LLVMBuildMul(b, v_frac_index, LLVMConstInt(type_i32, 2, false), ""),
				   "");
		LLVMBuildStore(b,
					   LLVMBuildSExt(b, load_i16_from_i8(v_digit_ptr, "frac_digit16"), type_i32, "frac_digit32"),
					   frac_digit_p);
		LLVMBuildBr(b, b_frac_check);
	}

	LLVMPositionBuilderAtEnd(b, b_frac_check);
	{
		LLVMValueRef v_frac_digit = LLVMBuildLoad2(b, type_i32, frac_digit_p, "frac_digit");
		LLVMValueRef v_is_exact =
			LLVMBuildICmp(b, LLVMIntEQ,
						  LLVMBuildURem(b, v_frac_digit, LLVMConstInt(type_i32, 100, false), ""),
						  LLVMConstInt(type_i32, 0, false),
						  "frac_exact");
		LLVMValueRef v_start =
			LLVMBuildAdd(b, LLVMBuildLoad2(b, type_i32, idx_p, "frac_index"),
						 LLVMConstInt(type_i32, 1, false), "trail_start");
		LLVMValueRef v_nonneg_start =
			LLVMBuildSelect(b,
							LLVMBuildICmp(b, LLVMIntSGE, v_start, LLVMConstInt(type_i32, 0, false), ""),
							v_start,
							LLVMConstInt(type_i32, 0, false),
							"trail_start_nonneg");

		LLVMBuildStore(b,
					   LLVMBuildAdd(b,
									LLVMBuildMul(b, LLVMBuildLoad2(b, type_i64, accum_p, "accum"),
												 LLVMConstInt(type_i64, 100, false), ""),
									LLVMBuildZExt(b,
												  LLVMBuildUDiv(b, v_frac_digit, LLVMConstInt(type_i32, 100, false), ""),
												  type_i64,
												  ""),
									"scaled_accum"),
					   accum_p);
		LLVMBuildStore(b, v_nonneg_start, idx_p);
		LLVMBuildCondBr(b, v_is_exact, b_trailing_cond, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_trailing_cond);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "trail_idx");
		LLVMValueRef v_ndigits = LLVMBuildLoad2(b, type_i32, ndigits_p, "ndigits");
		LLVMValueRef v_continue =
			LLVMBuildICmp(b, LLVMIntSLT, v_idx, v_ndigits, "trail_continue");
		LLVMBuildCondBr(b, v_continue, b_trailing_body, b_store);
	}

	LLVMPositionBuilderAtEnd(b, b_trailing_body);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "trail_idx");
		LLVMValueRef v_digits_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), digits_ptr_p, "digits_ptr");
		LLVMValueRef v_digit_ptr =
			gep_i8(v_digits_ptr,
				   LLVMBuildMul(b, v_idx, LLVMConstInt(type_i32, 2, false), ""),
				   "");
		LLVMValueRef v_digit = load_i16_from_i8(v_digit_ptr, "trail_digit");
		LLVMBuildStore(b,
					   LLVMBuildAdd(b, v_idx, LLVMConstInt(type_i32, 1, false), "trail_next"),
					   idx_p);
		LLVMBuildCondBr(b,
						LLVMBuildICmp(b, LLVMIntEQ, v_digit, LLVMConstInt(type_i16, 0, false), "trail_zero"),
						b_trailing_cond,
						b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_store);
	{
		LLVMValueRef v_accum = LLVMBuildLoad2(b, type_i64, accum_p, "accum");
		LLVMValueRef v_negative = LLVMBuildLoad2(b, type_i1, negative_p, "negative");
		LLVMValueRef v_final =
			LLVMBuildSelect(b, v_negative,
							LLVMBuildSub(b, LLVMConstInt(type_i64, 0, false), v_accum, "neg_accum"),
							v_accum,
							"final");
		LLVMBuildStore(b, v_final, v_dst);
		LLVMBuildRetVoid(b);
	}

	LLVMPositionBuilderAtEnd(b, b_fallback);
	{
		LLVMValueRef args[] = {v_ptr, v_dst};
		l_call(b, num_fn_ty, v_num_fallback_fn, args, 2, "");
		LLVMBuildRetVoid(b);
	}

	LLVMDisposeBuilder(b);
	return v_func;
}

static LLVMValueRef
compile_deform_to_datachunk(LLVMJitContext *context,
							   TupleDesc desc,
							   const DeformProgram *program,
							   const char *funcname)
{
	LLVMModuleRef mod = pg_llvm_mutable_module(context);
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);
	
	LLVMTypeRef type_i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef type_i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef type_i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef type_i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef type_f32 = LLVMFloatTypeInContext(lc);
	LLVMTypeRef type_f64 = LLVMDoubleTypeInContext(lc);
	LLVMTypeRef type_sizet = pg_llvm_pg_var_type("TypeSizeT");
	LLVMTypeRef type_heap_tuple_header = pg_llvm_pg_var_type("StructHeapTupleHeaderData");

	if (type_sizet == nullptr || type_heap_tuple_header == nullptr) {
		LLVMDisposeBuilder(b); return nullptr;
	}

	/* SIGNATURE: (HeapTupleHeader tuphdr, void** col_data, void** col_validity, uint32 row_idx, void *owner_chunk) */
	LLVMTypeRef param_types[5];
	param_types[0] = l_ptr(type_heap_tuple_header);
	param_types[1] = l_ptr(l_ptr(type_i8));
	param_types[2] = l_ptr(l_ptr(type_i8));
	param_types[3] = type_i32;
	param_types[4] = l_ptr(type_i8);

	LLVMTypeRef func_sig = LLVMFunctionType(LLVMVoidTypeInContext(lc), param_types, 5, 0);
	LLVMValueRef v_func = LLVMAddFunction(mod, funcname, func_sig);
	LLVMValueRef v_tuphdr = LLVMGetParam(v_func, 0);
	LLVMValueRef v_col_data = LLVMGetParam(v_func, 1);
	LLVMValueRef v_col_validity = LLVMGetParam(v_func, 2);
	LLVMValueRef v_row_idx = LLVMGetParam(v_func, 3);
	LLVMValueRef v_owner_chunk = LLVMGetParam(v_func, 4);

	LLVMTypeRef num_fn_args[2] = { l_ptr(type_i8), l_ptr(type_i64) };
	LLVMTypeRef num64_scaled_fn_args[4] = { l_ptr(type_i8), l_ptr(type_i64), type_i32, type_i32 };
	LLVMTypeRef num128_scaled_fn_args[3] = { l_ptr(type_i8), l_ptr(type_i8), type_i32 };
	LLVMTypeRef str_fn_args[3] = { l_ptr(type_i8), l_ptr(type_i8), l_ptr(type_i8) };
	LLVMTypeRef fixed_fn_args[4] = { l_ptr(type_i8), l_ptr(type_i8), l_ptr(type_i8), type_i32 };
	LLVMTypeRef bpchar1_fn_args[2] = { l_ptr(type_i8), l_ptr(type_i8) };
	LLVMTypeRef num_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), num_fn_args, 2, 0);
	LLVMTypeRef num64_scaled_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), num64_scaled_fn_args, 4, 0);
	LLVMTypeRef num128_scaled_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), num128_scaled_fn_args, 3, 0);
	LLVMTypeRef str_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), str_fn_args, 3, 0);
	LLVMTypeRef fixed_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), fixed_fn_args, 4, 0);
	LLVMTypeRef bpchar1_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), bpchar1_fn_args, 2, 0);

	LLVMTypeRef varsize_any_args[1] = { l_ptr(type_i8) };
	LLVMTypeRef varsize_any_ty = LLVMFunctionType(type_sizet, varsize_any_args, 1, 0);
	LLVMValueRef v_num_fn = pg_yaap_l_ptr_const(type_sizet, reinterpret_cast<void*>(&pg_yaap_jit_store_numeric_int64_fast), l_ptr(num_fn_ty));
	LLVMValueRef v_num64_scaled_fn = pg_yaap_l_ptr_const(type_sizet, reinterpret_cast<void*>(&pg_yaap_jit_store_numeric64_scaled), l_ptr(num64_scaled_fn_ty));
	LLVMValueRef v_num128_scaled_fn = pg_yaap_l_ptr_const(type_sizet, reinterpret_cast<void*>(&pg_yaap_jit_store_numeric128_scaled), l_ptr(num128_scaled_fn_ty));
	LLVMValueRef v_str_fn = pg_yaap_l_ptr_const(type_sizet, reinterpret_cast<void*>(&pg_yaap_jit_store_stringref_owned), l_ptr(str_fn_ty));
	LLVMValueRef v_name_fn = pg_yaap_l_ptr_const(type_sizet, reinterpret_cast<void*>(&pg_yaap_jit_store_nameref_owned), l_ptr(str_fn_ty));
	LLVMValueRef v_fixed_fn = pg_yaap_l_ptr_const(type_sizet, reinterpret_cast<void*>(&jit_deform_fixed_bytes), l_ptr(fixed_fn_ty));
	LLVMValueRef v_bpchar1_fn = pg_yaap_l_ptr_const(type_sizet, reinterpret_cast<void*>(&pg_yaap_jit_store_bpchar1_uint8), l_ptr(bpchar1_fn_ty));
	LLVMValueRef v_varsize_any_fn = pg_yaap_l_ptr_const(type_sizet, reinterpret_cast<void*>(&varsize_any), l_ptr(varsize_any_ty));
	LLVMValueRef v_num_fast_s2_fn = build_numeric_scale2_fast_store_helper(mod, lc, num_fn_ty, v_num_fn, funcname);

	LLVMBasicBlockRef b_entry = LLVMAppendBasicBlockInContext(lc, v_func, "entry");
	LLVMBasicBlockRef b_out = LLVMAppendBasicBlockInContext(lc, v_func, "out");
	LLVMPositionBuilderAtEnd(b, b_entry);

	LLVMValueRef v_offp = LLVMBuildAlloca(b, type_sizet, "offp");
	LLVMBuildStore(b, pg_yaap_l_sizet_const(type_sizet, 0), v_offp);
	LLVMValueRef v_infomask1 =
		l_load_struct_gep(b,
						  type_heap_tuple_header,
						  v_tuphdr,
						  FIELDNO_HEAPTUPLEHEADERDATA_INFOMASK,
						  "infomask1");
	LLVMValueRef v_infomask2 =
		l_load_struct_gep(b,
						  type_heap_tuple_header,
						  v_tuphdr,
						  FIELDNO_HEAPTUPLEHEADERDATA_INFOMASK2,
						  "infomask2");
	LLVMValueRef v_bits =
		LLVMBuildBitCast(b,
						 l_struct_gep(b,
									  type_heap_tuple_header,
									  v_tuphdr,
									  FIELDNO_HEAPTUPLEHEADERDATA_BITS,
									  ""),
						 l_ptr(type_i8),
						 "t_bits");
	LLVMValueRef v_hasnulls =
		LLVMBuildICmp(b, LLVMIntNE,
					  LLVMBuildAnd(b,
								   LLVMConstInt(type_i16, HEAP_HASNULL, false),
								   v_infomask1, ""),
					  LLVMConstInt(type_i16, 0, false),
					  "hasnulls");
	LLVMValueRef v_maxatt =
		LLVMBuildAnd(b,
					 LLVMConstInt(type_i16, HEAP_NATTS_MASK, false),
					 v_infomask2,
					 "maxatt");
	LLVMValueRef v_hoff =
		LLVMBuildZExt(b,
					  l_load_struct_gep(b,
										type_heap_tuple_header,
										v_tuphdr,
										FIELDNO_HEAPTUPLEHEADERDATA_HOFF,
										""),
					  type_i32,
					  "t_hoff");
	LLVMValueRef v_tupdata_base =
		l_gep(b,
			  type_i8,
			  LLVMBuildBitCast(b, v_tuphdr, l_ptr(type_i8), ""),
			  &v_hoff, 1,
			  "tupdata_base");

	if (program->last_att_index < 0) {
		LLVMBuildBr(b, b_out);
	} else {
		int numeric_target_count = 0;
		for (int i = 0; i < program->ntargets; i++) {
			if (program->targets[i].decode_kind == yaap::adapter::postgres::PgDeformKind::kNumeric)
				++numeric_target_count;
		}
		int bpchar_block_id = 0;
		std::vector<LLVMBasicBlockRef> attcheck(program->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attstart(program->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attnonnull(program->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attnull(program->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attalign(program->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attstore(program->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attunavail(program->last_att_index + 1);

		for (int att_index = 0; att_index <= program->last_att_index; att_index++) {
			attcheck[att_index] = l_bb_append_v(v_func, "att.%d.check", att_index);
			attstart[att_index] = l_bb_append_v(v_func, "att.%d.start", att_index);
			attnonnull[att_index] = l_bb_append_v(v_func, "att.%d.nonnull", att_index);
			attnull[att_index] = l_bb_append_v(v_func, "att.%d.null", att_index);
			attalign[att_index] = l_bb_append_v(v_func, "att.%d.align", att_index);
			attstore[att_index] = l_bb_append_v(v_func, "att.%d.store", att_index);
			attunavail[att_index] = l_bb_append_v(v_func, "att.%d.unavail", att_index);
		}

		static_assert(offsetof(ValidityMask<DEFAULT_CHUNK_SIZE>, words) == 0,
					  "JIT assumes ValidityMask::words starts at offset 0");
		static_assert(sizeof(bool) == 1,
					  "JIT assumes ValidityMask::all_valid is 1 byte");

		auto store_target_null = [&](const DeformTarget &target) {
			LLVMValueRef v_dst_idx = LLVMConstInt(type_i32, target.dst_col, false);
			LLVMValueRef v_vm_ptr_ptr = LLVMBuildGEP2(b, l_ptr(type_i8), v_col_validity, &v_dst_idx, 1, "");
			LLVMValueRef v_vm_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), v_vm_ptr_ptr, "");

			LLVMValueRef v_word_idx = LLVMBuildLShr(b, v_row_idx, LLVMConstInt(type_i32, 6, false), "");
			LLVMValueRef v_bit_idx32 = LLVMBuildAnd(b, v_row_idx, LLVMConstInt(type_i32, 63, false), "");
			LLVMValueRef v_bit_idx64 = LLVMBuildZExt(b, v_bit_idx32, type_i64, "");
			LLVMValueRef v_bit_mask = LLVMBuildShl(b, LLVMConstInt(type_i64, 1, false), v_bit_idx64, "");
			LLVMValueRef v_clear_mask = LLVMBuildNot(b, v_bit_mask, "");

			LLVMValueRef v_words_ptr = LLVMBuildBitCast(b, v_vm_ptr, l_ptr(type_i64), "");
			LLVMValueRef v_word_ptr = LLVMBuildGEP2(b, type_i64, v_words_ptr, &v_word_idx, 1, "");
			LLVMValueRef v_old_word = LLVMBuildLoad2(b, type_i64, v_word_ptr, "");
			LLVMValueRef v_new_word = LLVMBuildAnd(b, v_old_word, v_clear_mask, "");
			LLVMBuildStore(b, v_new_word, v_word_ptr);

			LLVMValueRef v_all_valid_off = LLVMConstInt(
				type_i32,
				static_cast<uint32_t>(offsetof(ValidityMask<DEFAULT_CHUNK_SIZE>, all_valid)),
				false);
			LLVMValueRef v_all_valid_ptr = LLVMBuildGEP2(b, type_i8, v_vm_ptr, &v_all_valid_off, 1, "");
			LLVMBuildStore(b, LLVMConstInt(type_i8, 0, false), v_all_valid_ptr);
		};

		auto store_target_notnull = [&](const DeformTarget &target, LLVMValueRef v_attdatap) {
			LLVMValueRef v_dst_idx = LLVMConstInt(type_i32, target.dst_col, false);
			LLVMValueRef v_data_ptr_ptr = LLVMBuildGEP2(b, l_ptr(type_i8), v_col_data, &v_dst_idx, 1, "");
			LLVMValueRef v_data_array = LLVMBuildLoad2(b, l_ptr(type_i8), v_data_ptr_ptr, "");

			using yaap::adapter::postgres::PgDeformKind;
			switch (target.decode_kind) {
				case PgDeformKind::kBool1:
				{
					LLVMValueRef v_val8 = LLVMBuildLoad2(b, type_i8, v_attdatap, "val_bool8");
					LLVMValueRef v_nz = LLVMBuildICmp(b, LLVMIntNE, v_val8,
						LLVMConstInt(type_i8, 0, false), "val_bool_nz");
					LLVMValueRef v_val = LLVMBuildZExt(b, v_nz, type_i8, "val_bool_u8");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i8, v_data_array, &v_row_idx, 1, "dest_bool");
					LLVMBuildStore(b, v_val, v_dest);
					break;
				}
				case PgDeformKind::kChar1:
				{
					LLVMValueRef v_val8 = LLVMBuildLoad2(b, type_i8, v_attdatap, "val_char8");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i8, v_data_array, &v_row_idx, 1, "dest_char");
					LLVMBuildStore(b, v_val8, v_dest);
					break;
				}
				case PgDeformKind::kInt16:
				{
					LLVMValueRef v_val16 = LLVMBuildLoad2(b, type_i16,
						LLVMBuildBitCast(b, v_attdatap, l_ptr(type_i16), ""), "val_i16");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i16,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_i16), ""),
						&v_row_idx, 1, "dest_i16");
					LLVMBuildStore(b, v_val16, v_dest);
					break;
				}
				case PgDeformKind::kInt32:
				case PgDeformKind::kDate32:
				case PgDeformKind::kUInt32:
				{
					LLVMValueRef v_val = LLVMBuildLoad2(b, type_i32,
						LLVMBuildBitCast(b, v_attdatap, l_ptr(type_i32), ""), "val_i32");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i32,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_i32), ""),
						&v_row_idx, 1, "dest_i32");
					LLVMBuildStore(b, v_val, v_dest);
					break;
				}
				case PgDeformKind::kInt64:
				{
					LLVMValueRef v_val = LLVMBuildLoad2(b, type_i64,
						LLVMBuildBitCast(b, v_attdatap, l_ptr(type_i64), ""), "val_i64");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i64,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_i64), ""),
						&v_row_idx, 1, "dest_i64");
					LLVMBuildStore(b, v_val, v_dest);
					break;
				}
				case PgDeformKind::kFloat4:
				{
					LLVMValueRef v_val32 = LLVMBuildLoad2(b, type_f32,
						LLVMBuildBitCast(b, v_attdatap, l_ptr(type_f32), ""), "val_f32");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_f32,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_f32), ""),
						&v_row_idx, 1, "dest_f32");
					LLVMBuildStore(b, v_val32, v_dest);
					break;
				}
				case PgDeformKind::kFloat8:
				{
					LLVMValueRef v_val = LLVMBuildLoad2(b, type_f64,
						LLVMBuildBitCast(b, v_attdatap, l_ptr(type_f64), ""), "val_f64");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_f64,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_f64), ""),
						&v_row_idx, 1, "dest_f64");
					LLVMBuildStore(b, v_val, v_dest);
					break;
				}
				case PgDeformKind::kBpchar1:
				{
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i8, v_data_array, &v_row_idx, 1, "dest_bpchar1");
#ifndef WORDS_BIGENDIAN
					const int bid = bpchar_block_id++;
					LLVMBasicBlockRef bb_fast = l_bb_append_v(v_func, "bpchar1.%d.fast", bid);
					LLVMBasicBlockRef bb_hasbyte = l_bb_append_v(v_func, "bpchar1.%d.hasbyte", bid);
					LLVMBasicBlockRef bb_empty = l_bb_append_v(v_func, "bpchar1.%d.empty", bid);
					LLVMBasicBlockRef bb_slow = l_bb_append_v(v_func, "bpchar1.%d.slow", bid);
					LLVMBasicBlockRef bb_merge = l_bb_append_v(v_func, "bpchar1.%d.merge", bid);

					LLVMValueRef v_hdr = LLVMBuildLoad2(b, type_i8, v_attdatap, "bpchar_hdr");
					LLVMValueRef v_is_1b = LLVMBuildAnd(b,
						LLVMBuildICmp(b, LLVMIntEQ,
							LLVMBuildAnd(b, v_hdr, LLVMConstInt(type_i8, 0x01, false), ""),
							LLVMConstInt(type_i8, 0x01, false), ""),
						LLVMBuildICmp(b, LLVMIntNE,
							v_hdr, LLVMConstInt(type_i8, 0x01, false), ""),
						"bpchar_is_short1b");
					LLVMBuildCondBr(b, v_is_1b, bb_fast, bb_slow);

					LLVMPositionBuilderAtEnd(b, bb_fast);
					LLVMValueRef v_len = LLVMBuildAnd(b,
						LLVMBuildLShr(b, v_hdr, LLVMConstInt(type_i8, 1, false), ""),
						LLVMConstInt(type_i8, 0x7F, false), "bpchar_len");
					LLVMValueRef v_ge2 = LLVMBuildICmp(b, LLVMIntUGE,
						v_len, LLVMConstInt(type_i8, 2, false), "bpchar_ge2");
					LLVMBuildCondBr(b, v_ge2, bb_hasbyte, bb_empty);

					LLVMPositionBuilderAtEnd(b, bb_hasbyte);
					LLVMValueRef off1 = LLVMConstInt(type_i32, 1, false);
					LLVMValueRef v_ch_ptr = LLVMBuildGEP2(b, type_i8, v_attdatap, &off1, 1, "bpchar_chp");
					LLVMValueRef v_ch_i8 = LLVMBuildLoad2(b, type_i8, v_ch_ptr, "bpchar_ch8");
					LLVMBuildStore(b, v_ch_i8, v_dest);
					LLVMBuildBr(b, bb_merge);

					LLVMPositionBuilderAtEnd(b, bb_empty);
					LLVMBuildStore(b, LLVMConstInt(type_i8, 0, false), v_dest);
					LLVMBuildBr(b, bb_merge);

					LLVMPositionBuilderAtEnd(b, bb_slow);
					LLVMValueRef args[] = {v_attdatap, v_dest};
					l_call(b, bpchar1_fn_ty, v_bpchar1_fn, args, 2, "");
					LLVMBuildBr(b, bb_merge);

					LLVMPositionBuilderAtEnd(b, bb_merge);
#else
					LLVMValueRef args[] = {v_attdatap, v_dest};
					l_call(b, bpchar1_fn_ty, v_bpchar1_fn, args, 2, "");
#endif
					break;
				}
				case PgDeformKind::kNumeric:
				{
					const int32 atttypmod = TupleDescAttr(desc, target.att_index)->atttypmod;
					const int target_prec = GetNumericPrecisionFromTypmod(atttypmod);
					const int target_scale = GetNumericScaleFromTypmod(atttypmod);
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i64,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_i64), ""),
						&v_row_idx, 1, "dest_num");
					if (target_scale == kJitFastNumericScale && target_prec > 0 && target_prec <= 18)
					{
						LLVMValueRef args[] = {v_attdatap, v_dest};
						LLVMValueRef v_call = l_call(b, num_fn_ty, v_num_fast_s2_fn, args, 2, "");
						if (numeric_target_count <= 1)
							l_callsite_alwaysinline(v_call);
					}
					else
					{
						LLVMValueRef args[] = {
							v_attdatap,
							v_dest,
							LLVMConstInt(type_i32, static_cast<uint64_t>(static_cast<int32_t>(target_prec)), true),
							LLVMConstInt(type_i32, static_cast<uint64_t>(static_cast<int32_t>(target_scale)), true)
						};
						l_call(b, num64_scaled_fn_ty, v_num64_scaled_fn, args, 4, "");
					}
					break;
				}
				case PgDeformKind::kNumeric128:
				{
					const int32 atttypmod = TupleDescAttr(desc, target.att_index)->atttypmod;
					const int target_scale = GetNumericScaleFromTypmod(atttypmod);
					LLVMTypeRef type_arr16 = LLVMArrayType(type_i8, 16);
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_arr16,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_arr16), ""),
						&v_row_idx, 1, "dest_num128");
					LLVMValueRef v_dest_i8 = LLVMBuildBitCast(b, v_dest, l_ptr(type_i8), "");
					LLVMValueRef args[] = {
						v_attdatap,
						v_dest_i8,
						LLVMConstInt(type_i32, static_cast<uint64_t>(static_cast<int32_t>(target_scale)), true)
					};
					l_call(b, num128_scaled_fn_ty, v_num128_scaled_fn, args, 3, "");
					break;
				}
				case PgDeformKind::kStringRef:
				case PgDeformKind::kVarlenaRaw:
				case PgDeformKind::kName:
				{
					LLVMTypeRef type_arr16 = LLVMArrayType(type_i8, 16);
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_arr16,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_arr16), ""),
						&v_row_idx, 1, "dest_str");
					LLVMValueRef v_dest_i8 = LLVMBuildBitCast(b, v_dest, l_ptr(type_i8), "");
					LLVMValueRef v_owner_chunk_i8 =
						LLVMBuildBitCast(b, v_owner_chunk, l_ptr(type_i8), "");
					LLVMValueRef args[] = {v_attdatap, v_dest_i8, v_owner_chunk_i8};
					l_call(b, str_fn_ty,
						   target.decode_kind == PgDeformKind::kName ? v_name_fn : v_str_fn,
						   args, 3, "");
					break;
				}
				case PgDeformKind::kFixedBytes:
				{
					CompactAttribute *att_meta = TupleDescCompactAttr(desc, target.att_index);
					uint32_t flen = target.fixed_byte_len > 0
						? static_cast<uint32_t>(target.fixed_byte_len)
						: (att_meta->attlen > 0 ? static_cast<uint32_t>(att_meta->attlen) : 0u);
					LLVMTypeRef type_arr16 = LLVMArrayType(type_i8, 16);
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_arr16,
						LLVMBuildBitCast(b, v_data_array, l_ptr(type_arr16), ""),
						&v_row_idx, 1, "dest_fixed");
					LLVMValueRef v_dest_i8 = LLVMBuildBitCast(b, v_dest, l_ptr(type_i8), "");
					LLVMValueRef v_owner_chunk_i8 =
						LLVMBuildBitCast(b, v_owner_chunk, l_ptr(type_i8), "");
					LLVMValueRef v_flen = LLVMConstInt(type_i32, flen, false);
					LLVMValueRef args[] = {v_attdatap, v_dest_i8, v_owner_chunk_i8, v_flen};
					l_call(b, fixed_fn_ty, v_fixed_fn, args, 4, "");
					break;
				}
			}
		};

		LLVMBuildBr(b, attcheck[0]);

		int target_idx = 0;
		for (int att_index = 0; att_index <= program->last_att_index; att_index++) {
			CompactAttribute *att = TupleDescCompactAttr(desc, att_index);
			LLVMBasicBlockRef b_next = (att_index == program->last_att_index) ? b_out : attcheck[att_index + 1];
			int current_target_idx = target_idx;
			int target_end_idx = current_target_idx;
			while (target_end_idx < program->ntargets &&
				   program->targets[target_end_idx].att_index == att_index)
				target_end_idx++;

			LLVMPositionBuilderAtEnd(b, attcheck[att_index]);
			LLVMBuildCondBr(b,
							LLVMBuildICmp(b, LLVMIntULE, v_maxatt,
										  LLVMConstInt(type_i16, att_index, false), ""),
							attunavail[att_index],
							attstart[att_index]);

			LLVMPositionBuilderAtEnd(b, attstart[att_index]);
			if (att->attnullability != ATTNULLABLE_VALID) {
				LLVMValueRef v_nullbyteno = LLVMConstInt(type_i32, att_index >> 3, false);
				LLVMValueRef v_nullbytemask = LLVMConstInt(type_i8, 1 << (att_index & 0x07), false);
				LLVMValueRef v_nullbyte = l_load_gep1(b, type_i8, v_bits, v_nullbyteno, "attnullbyte");
				LLVMValueRef v_nullbit =
					LLVMBuildICmp(b, LLVMIntEQ,
								  LLVMBuildAnd(b, v_nullbyte, v_nullbytemask, ""),
								  LLVMConstInt(type_i8, 0, false),
								  "attisnull");
				LLVMValueRef v_attisnull = LLVMBuildAnd(b, v_hasnulls, v_nullbit, "");
				LLVMBuildCondBr(b, v_attisnull, attnull[att_index], attnonnull[att_index]);
			} else {
				LLVMBuildBr(b, attnonnull[att_index]);
			}

			LLVMPositionBuilderAtEnd(b, attnull[att_index]);
			for (int i = current_target_idx; i < target_end_idx; i++)
				store_target_null(program->targets[i]);
			LLVMBuildBr(b, b_next);

			LLVMPositionBuilderAtEnd(b, attnonnull[att_index]);
			if (att->attalignby > 1) {
				if (att->attlen == -1) {
					LLVMValueRef v_off = LLVMBuildLoad2(b, type_sizet, v_offp, "off");
					LLVMValueRef v_possible_padbyte = l_load_gep1(b, type_i8, v_tupdata_base, v_off, "padbyte");
					LLVMValueRef v_ispad = LLVMBuildICmp(b, LLVMIntEQ,
														 v_possible_padbyte,
														 LLVMConstInt(type_i8, 0, false),
														 "ispadbyte");
					LLVMBuildCondBr(b, v_ispad, attalign[att_index], attstore[att_index]);
				} else {
					LLVMBuildBr(b, attalign[att_index]);
				}
			} else {
				LLVMBuildBr(b, attstore[att_index]);
			}

			LLVMPositionBuilderAtEnd(b, attalign[att_index]);
			{
				int align_bytes = att->attalignby;
				LLVMValueRef v_off = LLVMBuildLoad2(b, type_sizet, v_offp, "off");
				LLVMValueRef v_aligned_off =
					LLVMBuildAnd(b,
								 LLVMBuildAdd(b, v_off, pg_yaap_l_sizet_const(type_sizet, align_bytes - 1), ""),
								 pg_yaap_l_sizet_const(type_sizet, ~((Size) align_bytes - 1)),
								 "aligned_off");
				LLVMBuildStore(b, v_aligned_off, v_offp);
			}
			LLVMBuildBr(b, attstore[att_index]);

			LLVMPositionBuilderAtEnd(b, attstore[att_index]);
			{
				LLVMValueRef v_off = LLVMBuildLoad2(b, type_sizet, v_offp, "off");
				LLVMValueRef v_attdatap = LLVMBuildGEP2(b, type_i8, v_tupdata_base, &v_off, 1, "attdatap");

				for (int i = current_target_idx; i < target_end_idx; i++)
					store_target_notnull(program->targets[i], v_attdatap);

				LLVMValueRef v_new_off;
				if (att->attlen > 0) {
					v_new_off = LLVMBuildAdd(b, v_off, pg_yaap_l_sizet_const(type_sizet, att->attlen), "next_off");
					LLVMBuildStore(b, v_new_off, v_offp);
				} else {
					/* Task A: inline VARATT_IS_1B fast path (byte0&1 ⇒ len=(byte0>>1)&0x7F);
					 * Q1 NUMERIC(15,2) is always short-header (was 57 samples in varsize_any).
					 * Long/external/compressed fall through to varsize_any for correctness. */
					LLVMBasicBlockRef bb_short = l_bb_append_v(v_func, "att.%d.varshort", att_index);
					LLVMBasicBlockRef bb_long = l_bb_append_v(v_func, "att.%d.varlong", att_index);
					LLVMBasicBlockRef bb_merge = l_bb_append_v(v_func, "att.%d.varmerge", att_index);

					LLVMValueRef v_byte0 = LLVMBuildLoad2(b, type_i8, v_attdatap, "varhdr_byte0");
					LLVMValueRef v_has_1b_tag = LLVMBuildICmp(b, LLVMIntEQ,
															 LLVMBuildAnd(b, v_byte0, LLVMConstInt(type_i8, 0x01, false), ""),
															 LLVMConstInt(type_i8, 0x01, false),
															 "is_1b_hdr");
					LLVMValueRef v_not_1b_e = LLVMBuildICmp(b, LLVMIntNE,
														  v_byte0,
														  LLVMConstInt(type_i8, 0x01, false),
														  "not_1b_e");
					LLVMValueRef v_is_short = LLVMBuildAnd(b, v_has_1b_tag, v_not_1b_e, "is_short_1b");
					LLVMBuildCondBr(b, v_is_short, bb_short, bb_long);

					LLVMPositionBuilderAtEnd(b, bb_short);
					LLVMValueRef v_short_len = LLVMBuildAnd(b,
															 LLVMBuildLShr(b, v_byte0, LLVMConstInt(type_i8, 1, false), ""),
															 LLVMConstInt(type_i8, 0x7F, false),
															 "short_len");
					LLVMValueRef v_short_incby = LLVMBuildZExt(b, v_short_len, type_sizet, "short_incby");
					LLVMBuildBr(b, bb_merge);

					LLVMPositionBuilderAtEnd(b, bb_long);
					/* Task A: no callsite attrs on the long path. The pre-B.2 straight-line
					 * call had alwaysinline+ro, but adding a phi-merge after the call invalidated
					 * the inliner's predecessor map intermittently (cold-cache 1/10 PANIC repro).
					 * varsize_any is an external function pointer constant; alwaysinline cannot
					 * actually inline it, so dropping the attr is functionally equivalent. */
					LLVMValueRef v_long_incby = l_call(b,
													   varsize_any_ty,
													   v_varsize_any_fn,
													   &v_attdatap, 1,
													   "varsize_any");
					LLVMBuildBr(b, bb_merge);

					LLVMPositionBuilderAtEnd(b, bb_merge);
					LLVMValueRef v_incby_phi = LLVMBuildPhi(b, type_sizet, "incby_phi");
					LLVMValueRef incby_vals[2] = { v_short_incby, v_long_incby };
					LLVMBasicBlockRef incby_bbs[2] = { bb_short, bb_long };
					LLVMAddIncoming(v_incby_phi, incby_vals, incby_bbs, 2);
					v_new_off = LLVMBuildAdd(b, v_off, v_incby_phi, "next_off");
					LLVMBuildStore(b, v_new_off, v_offp);
				}
			}
			LLVMBuildBr(b, b_next);

			LLVMPositionBuilderAtEnd(b, attunavail[att_index]);
			for (int i = current_target_idx; i < program->ntargets; i++)
				store_target_null(program->targets[i]);
			LLVMBuildBr(b, b_out);

			target_idx = target_end_idx;
		}
	}

	LLVMPositionBuilderAtEnd(b, b_out);
	LLVMBuildRetVoid(b);
	LLVMDisposeBuilder(b);
	return v_func;
}

static LLVMValueRef
compile_deform_batch_wrapper(LLVMJitContext *context,
							 LLVMValueRef v_scalar_fn,
							 const char *batch_funcname)
{
	LLVMModuleRef mod = pg_llvm_mutable_module(context);
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef type_i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef type_i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef type_heap_tuple_header = pg_llvm_pg_var_type("StructHeapTupleHeaderData");
	if (type_heap_tuple_header == nullptr)
	{
		LLVMDisposeBuilder(b);
		return nullptr;
	}

	LLVMTypeRef type_hdr_ptr = l_ptr(type_heap_tuple_header);
	LLVMTypeRef scalar_param_types[5] = {
		type_hdr_ptr,
		l_ptr(l_ptr(type_i8)),
		l_ptr(l_ptr(type_i8)),
		type_i32,
		l_ptr(type_i8)
	};
	LLVMTypeRef scalar_sig = LLVMFunctionType(LLVMVoidTypeInContext(lc), scalar_param_types, 5, 0);

	/* SIGNATURE: (const HeapTupleHeader *tuphdrs, uint32 n, void **col_data, void **col_validity, uint32 base_row_idx, void *owner_chunk) */
	LLVMTypeRef param_types[6] = {
		l_ptr(type_hdr_ptr),
		type_i32,
		l_ptr(l_ptr(type_i8)),
		l_ptr(l_ptr(type_i8)),
		type_i32,
		l_ptr(type_i8)
	};
	LLVMTypeRef func_sig = LLVMFunctionType(LLVMVoidTypeInContext(lc), param_types, 6, 0);
	LLVMValueRef v_func = LLVMAddFunction(mod, batch_funcname, func_sig);
	LLVMValueRef v_tuphdrs = LLVMGetParam(v_func, 0);
	LLVMValueRef v_n = LLVMGetParam(v_func, 1);
	LLVMValueRef v_col_data = LLVMGetParam(v_func, 2);
	LLVMValueRef v_col_validity = LLVMGetParam(v_func, 3);
	LLVMValueRef v_base_row_idx = LLVMGetParam(v_func, 4);
	LLVMValueRef v_owner_chunk = LLVMGetParam(v_func, 5);

	LLVMBasicBlockRef b_entry = LLVMAppendBasicBlockInContext(lc, v_func, "entry");
	LLVMBasicBlockRef b_cond = LLVMAppendBasicBlockInContext(lc, v_func, "loop.cond");
	LLVMBasicBlockRef b_body = LLVMAppendBasicBlockInContext(lc, v_func, "loop.body");
	LLVMBasicBlockRef b_out = LLVMAppendBasicBlockInContext(lc, v_func, "out");

	LLVMPositionBuilderAtEnd(b, b_entry);
	LLVMValueRef v_idx_p = LLVMBuildAlloca(b, type_i32, "idx_p");
	LLVMBuildStore(b, LLVMConstInt(type_i32, 0, false), v_idx_p);
	LLVMBuildBr(b, b_cond);

	LLVMPositionBuilderAtEnd(b, b_cond);
	LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, v_idx_p, "idx");
	LLVMValueRef v_more = LLVMBuildICmp(b, LLVMIntULT, v_idx, v_n, "more");
	LLVMBuildCondBr(b, v_more, b_body, b_out);

	LLVMPositionBuilderAtEnd(b, b_body);
	LLVMValueRef v_hdr_ptr = LLVMBuildGEP2(b, type_hdr_ptr, v_tuphdrs, &v_idx, 1, "hdr_ptr");
	LLVMValueRef v_tuphdr = LLVMBuildLoad2(b, type_hdr_ptr, v_hdr_ptr, "tuphdr");
	LLVMValueRef v_row_idx = LLVMBuildAdd(b, v_base_row_idx, v_idx, "row_idx");
	LLVMValueRef args[5] = {
		v_tuphdr,
		v_col_data,
		v_col_validity,
		v_row_idx,
		v_owner_chunk
	};
	LLVMValueRef v_call = l_call(b, scalar_sig, v_scalar_fn, args, 5, "");
	l_callsite_alwaysinline(v_call);
	LLVMValueRef v_next_idx = LLVMBuildAdd(b, v_idx, LLVMConstInt(type_i32, 1, false), "idx_next");
	LLVMBuildStore(b, v_next_idx, v_idx_p);
	LLVMBuildBr(b, b_cond);

	LLVMPositionBuilderAtEnd(b, b_out);
	LLVMBuildRetVoid(b);
	LLVMDisposeBuilder(b);
	return v_func;
}

struct DeformJitAttMeta {
	int16_t attlen;
	uint8_t attalignby;
	uint8_t attnullability;
	uint8_t attisdropped;

	bool operator==(const DeformJitAttMeta &other) const noexcept
	{
		return attlen == other.attlen &&
			attalignby == other.attalignby &&
			attnullability == other.attnullability &&
			attisdropped == other.attisdropped;
	}
};

struct DeformJitTargetKey {
	int16_t att_index;
	uint16_t dst_col;
	uint8_t decode_kind;
	uint16_t fixed_byte_len;
	int32_t atttypmod;

	bool operator==(const DeformJitTargetKey &other) const noexcept
	{
		return att_index == other.att_index &&
			dst_col == other.dst_col &&
			decode_kind == other.decode_kind &&
			fixed_byte_len == other.fixed_byte_len &&
			atttypmod == other.atttypmod;
	}
};

struct DeformJitCacheKey {
	bool want_batch = false;
	int32_t last_att_index = -1;
	std::vector<DeformJitAttMeta> atts;
	std::vector<DeformJitTargetKey> targets;

	bool operator==(const DeformJitCacheKey &other) const noexcept
	{
		return want_batch == other.want_batch &&
			last_att_index == other.last_att_index &&
			atts == other.atts &&
			targets == other.targets;
	}
};

struct DeformJitCacheEntry {
	DeformJitCacheKey key;
	LLVMJitContext *context = nullptr;
	JitDeformFunc fn = nullptr;
	JitDeformBatchFunc batch_fn = nullptr;
	uint64_t last_use_tick = 0;
};

static constexpr size_t kMaxDeformJitCacheEntries = 256;
static std::vector<DeformJitCacheEntry> pg_yaap_deform_jit_cache;
static uint64_t pg_yaap_deform_jit_cache_tick = 0;
static ResourceOwner pg_yaap_deform_jit_cache_resowner = nullptr;
static bool pg_yaap_deform_jit_exit_hook_registered = false;

static DeformJitCacheKey
BuildDeformJitCacheKey(TupleDesc desc, const DeformProgram *program, bool want_batch)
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
			key.atts.push_back(DeformJitAttMeta{
				static_cast<int16_t>(att->attlen),
				static_cast<uint8_t>(att->attalignby),
				static_cast<uint8_t>(att->attnullability),
				static_cast<uint8_t>(att->attisdropped ? 1 : 0)
			});
		}
	}
	key.targets.reserve(static_cast<size_t>(program->ntargets));
	for (int i = 0; i < program->ntargets; ++i)
	{
		const DeformTarget &t = program->targets[i];
		const int32_t typmod = TupleDescAttr(desc, t.att_index)->atttypmod;
		key.targets.push_back(DeformJitTargetKey{
			static_cast<int16_t>(t.att_index),
			t.dst_col,
			static_cast<uint8_t>(t.decode_kind),
			t.fixed_byte_len,
			typmod
		});
	}
	return key;
}

static void
pg_yaap_release_deform_jit_cache_on_exit(int /*code*/, Datum /*arg*/)
{
	ResourceOwner old_owner = CurrentResourceOwner;
	if (pg_yaap_deform_jit_cache_resowner != nullptr)
		CurrentResourceOwner = pg_yaap_deform_jit_cache_resowner;
	if (load_jit_symbols(nullptr))
	{
		for (auto &entry : pg_yaap_deform_jit_cache)
		{
			if (entry.context != nullptr)
				release_llvm_context_impl(entry.context);
		}
	}
	pg_yaap_deform_jit_cache.clear();
	pg_yaap_deform_jit_cache_resowner = nullptr;
	CurrentResourceOwner = old_owner;
}

static ResourceOwner
EnsureDeformJitCacheResOwner()
{
	if (!pg_yaap_deform_jit_exit_hook_registered)
	{
		before_shmem_exit(pg_yaap_release_deform_jit_cache_on_exit, (Datum) 0);
		pg_yaap_deform_jit_exit_hook_registered = true;
	}
	if (pg_yaap_deform_jit_cache_resowner == nullptr)
		pg_yaap_deform_jit_cache_resowner = ResourceOwnerCreate(NULL, "pg_yaap deform jit cache");
	return pg_yaap_deform_jit_cache_resowner;
}

bool
pg_yaap_try_compile_jit_deform_to_datachunk(TupleDesc desc,
											 const DeformProgram *program,
											 JitDeformFunc *out_func,
											 JitContext **out_context,
											 const char **failure_reason,
											 JitDeformBatchFunc *out_batch_func)
{
	LLVMJitContext * volatile context = nullptr;
	LLVMValueRef fn = nullptr;
	char * volatile funcname = nullptr;
	char * volatile batch_funcname = nullptr;
	volatile bool created_context = false;
	volatile bool success = false;
	uint64_t serial;

	if (out_func != nullptr) *out_func = nullptr;
	if (out_batch_func != nullptr) *out_batch_func = nullptr;
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: deform JIT compile begin pid=%d targets=%d last_att=%d",
			 MyProcPid,
			 program != nullptr ? program->ntargets : -1,
			 program != nullptr ? program->last_att_index : -1);

	if (!load_jit_symbols(failure_reason)) {
		if (failure_reason != nullptr && *failure_reason == nullptr)
			*failure_reason = "failed to load PostgreSQL LLVM entry points";
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: deform JIT compile pid=%d failed during symbol load reason=%s",
				 MyProcPid,
				 (failure_reason != nullptr && *failure_reason != nullptr) ? *failure_reason : "unknown");
		return false;
	}
	if (!pg_yaap_jit_deform_supported(desc, program, failure_reason))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: deform JIT compile pid=%d rejected by support check reason=%s",
				 MyProcPid,
				 (failure_reason != nullptr && *failure_reason != nullptr) ? *failure_reason : "unknown");
		return false;
	}

	const bool use_cache = (out_context == nullptr || *out_context == nullptr);
	DeformJitCacheKey cache_key;
	if (use_cache)
	{
		cache_key = BuildDeformJitCacheKey(desc, program, out_batch_func != nullptr);
		for (auto &entry : pg_yaap_deform_jit_cache)
		{
			if (entry.key == cache_key)
			{
				entry.last_use_tick = ++pg_yaap_deform_jit_cache_tick;
				if (out_func != nullptr)
					*out_func = entry.fn;
				if (out_batch_func != nullptr)
					*out_batch_func = entry.batch_fn;
				if (out_context != nullptr)
					*out_context = nullptr;
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: deform JIT cache hit pid=%d targets=%d last_att=%d",
						 MyProcPid, program->ntargets, program->last_att_index);
				return true;
			}
		}
	}

	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	ResourceOwner volatile saved_owner = CurrentResourceOwner;
	if (use_cache)
	{
		MemoryContextSwitchTo(TopMemoryContext);
		CurrentResourceOwner = EnsureDeformJitCacheResOwner();
	}

	if (out_context != nullptr && *out_context != nullptr)
		context = (LLVMJitContext *) *out_context;
	else {
		PG_TRY();
		{
			context = (LLVMJitContext *) pg_llvm_create_context(PGJIT_PERFORM | PGJIT_DEFORM | PGJIT_OPT3);
		}
		PG_CATCH();
		{
			if (use_cache)
			{
				CurrentResourceOwner = saved_owner;
				MemoryContextSwitchTo(saved_mcxt);
			}
			PG_RE_THROW();
		}
		PG_END_TRY();
		if (context == nullptr)
		{
			if (use_cache)
			{
				CurrentResourceOwner = saved_owner;
				MemoryContextSwitchTo(saved_mcxt);
			}
			if (failure_reason != nullptr)
				*failure_reason = "llvm_create_context returned null";
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: deform JIT compile pid=%d failed to create LLVM context",
					 MyProcPid);
			return false;
		}
		created_context = true;
	}
	char base_name[96];
	serial = ++pg_yaap_deform_jit_serial;
	snprintf(base_name, sizeof(base_name), "pg_yaap_deform_to_chunk_%p_%llu",
			 (const void *) context,
			 (unsigned long long) serial);
	funcname = pg_llvm_expand_funcname(context, base_name);
	if (funcname == nullptr)
	{
		if (created_context)
			release_llvm_context_impl(context);
		if (use_cache)
		{
			CurrentResourceOwner = saved_owner;
			MemoryContextSwitchTo(saved_mcxt);
		}
		if (failure_reason != nullptr)
			*failure_reason = "llvm_expand_funcname returned null";
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: deform JIT compile pid=%d failed to allocate function name",
				 MyProcPid);
		return false;
	}
	if (out_batch_func != nullptr)
	{
		char batch_base_name[96];
		snprintf(batch_base_name, sizeof(batch_base_name), "pg_yaap_deform_batch_to_chunk_%p_%llu",
				 (const void *) context,
				 (unsigned long long) serial);
		batch_funcname = pg_llvm_expand_funcname(context, batch_base_name);
		if (batch_funcname == nullptr)
		{
			pfree(funcname);
			if (created_context)
				release_llvm_context_impl(context);
			if (use_cache)
			{
				CurrentResourceOwner = saved_owner;
				MemoryContextSwitchTo(saved_mcxt);
			}
			if (failure_reason != nullptr)
				*failure_reason = "llvm_expand_funcname returned null";
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: deform JIT compile pid=%d failed to allocate batch function name",
					 MyProcPid);
			return false;
		}
	}
	JitDeformFunc volatile compiled_fn = nullptr;
	JitDeformBatchFunc volatile compiled_batch_fn = nullptr;
	PG_TRY();
	{
		fn = compile_deform_to_datachunk(context, desc, program, funcname);
		if (fn == nullptr) {
			if (failure_reason != nullptr) *failure_reason = "failed to build LLVM deform function";
			success = false;
		} else {
			LLVMValueRef batch_fn = nullptr;
			if (out_batch_func != nullptr)
				batch_fn = compile_deform_batch_wrapper(context, fn, batch_funcname);
			if (out_batch_func != nullptr && batch_fn == nullptr)
			{
				if (failure_reason != nullptr) *failure_reason = "failed to build LLVM deform batch wrapper";
				success = false;
			}
			else
			{
				if (out_func != nullptr)
				{
					compiled_fn = reinterpret_cast<JitDeformFunc>(pg_llvm_get_function(context, funcname));
					*out_func = compiled_fn;
				}
				if (out_batch_func != nullptr)
				{
					compiled_batch_fn = reinterpret_cast<JitDeformBatchFunc>(pg_llvm_get_function(context, batch_funcname));
					*out_batch_func = compiled_batch_fn;
				}
				success = (out_func == nullptr || compiled_fn != nullptr) &&
						  (out_batch_func == nullptr || compiled_batch_fn != nullptr);
				if (!success)
				{
					if (out_func != nullptr) *out_func = nullptr;
					if (out_batch_func != nullptr) *out_batch_func = nullptr;
					if (failure_reason != nullptr)
						*failure_reason = "llvm_get_function returned null";
				}
				if (success)
				{
					if (use_cache)
					{
						if (pg_yaap_deform_jit_cache.size() >= kMaxDeformJitCacheEntries)
						{
							auto lru_it = std::min_element(
								pg_yaap_deform_jit_cache.begin(),
								pg_yaap_deform_jit_cache.end(),
								[](const DeformJitCacheEntry &a, const DeformJitCacheEntry &b) {
									return a.last_use_tick < b.last_use_tick;
								});
							if (lru_it != pg_yaap_deform_jit_cache.end())
							{
								if (lru_it->context != nullptr)
									release_llvm_context_impl(lru_it->context);
								*lru_it = std::move(pg_yaap_deform_jit_cache.back());
								pg_yaap_deform_jit_cache.pop_back();
							}
						}
						pg_yaap_deform_jit_cache.push_back(DeformJitCacheEntry{
							std::move(cache_key),
							context,
							compiled_fn,
							compiled_batch_fn,
							++pg_yaap_deform_jit_cache_tick
						});
						if (out_context != nullptr)
							*out_context = nullptr;
					}
					else
					{
						if (out_context != nullptr && *out_context == nullptr)
							*out_context = &context->base;
						pg_yaap_register_llvm_jit_context(&context->base);
					}
					if (pg_yaap_trace_hooks)
						elog(LOG, "pg_yaap: deform JIT compile pid=%d succeeded func=%s",
							 MyProcPid, funcname);
				}
				else if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: deform JIT compile pid=%d failed to resolve callable symbol func=%s",
						 MyProcPid, funcname);
			}
		}
	}
	PG_CATCH();
	{
		if (created_context)
			release_llvm_context_impl(context);
		if (out_context != nullptr && created_context)
			*out_context = nullptr;
		if (funcname != nullptr)
			pfree(funcname);
		if (batch_funcname != nullptr)
			pfree(batch_funcname);
		if (use_cache)
		{
			CurrentResourceOwner = saved_owner;
			MemoryContextSwitchTo(saved_mcxt);
		}
		PG_RE_THROW();
	}
	PG_END_TRY();

	if (!success && created_context)
		release_llvm_context_impl(context);
	if (out_context != nullptr && created_context && !success)
		*out_context = nullptr;
	if (use_cache)
	{
		CurrentResourceOwner = saved_owner;
		MemoryContextSwitchTo(saved_mcxt);
	}
	pfree(funcname);
	if (batch_funcname != nullptr)
		pfree(batch_funcname);
	return success;
}

} /* namespace pg_yaap */

#else

namespace pg_yaap {
}

#endif
