#include "vector/yaap_jit_provider.h"

#include <llvm-c/Analysis.h>
#include <llvm-c/Core.h>
#include <llvm-c/Error.h>
#include <llvm-c/LLJIT.h>
#include <llvm-c/Orc.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/Transforms/PassBuilder.h>
#include <llvm/Config/llvm-config.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

/*
 * Lifetime contract: statically linked into pg_yaap and shut down during
 * before_shmem_exit (when PostgreSQL's FatalError flag may already be set and
 * DSM teardown is imminent). Never add static/global/thread_local objects whose
 * destructors call PostgreSQL APIs or access DSM / PG host-context allocations.
 */
static constexpr int64_t kNumericNBase = 10000;
static std::atomic<uint64_t> g_jit_symbol_serial{0};

/*
 * Process-local bound runtime helper table:
 *
 * Emitted deform IR never bakes virtual function pointers as integer constants
 * (`inttoptr` is forbidden for cross-process PIC .o sharing). Instead, deform
 * modules call external symbol names (`yaap_df_hlp_*`) registered once into
 * the process's singleton MainJITDylib via LLVMOrcAbsoluteSymbols.
 */
static YaapJitRuntimeHelpers g_bound_deform_helpers{};

extern "C" {

static void
yaap_df_hlp_num64_fast(const char *ptr, int64_t *dst, void *chunk_ptr, uint16_t chunk_slot)
{
	g_bound_deform_helpers.store_numeric64_fast(ptr, dst, chunk_ptr, chunk_slot);
}

static void
yaap_df_hlp_num64_scaled(const char *ptr, int64_t *dst, int32_t prec, int32_t scale, void *chunk_ptr, uint16_t chunk_slot)
{
	g_bound_deform_helpers.store_numeric64_scaled(ptr, dst, prec, scale, chunk_ptr, chunk_slot);
}

static void
yaap_df_hlp_num128_scaled(const char *ptr, void *dst, int32_t scale, void *chunk_ptr, uint16_t chunk_slot)
{
	g_bound_deform_helpers.store_numeric128_scaled(ptr, dst, scale, chunk_ptr, chunk_slot);
}

static void
yaap_df_hlp_str_owned(const char *ptr, void *dst, void *chunk_ptr)
{
	g_bound_deform_helpers.store_stringref_owned(ptr, dst, chunk_ptr);
}

static void
yaap_df_hlp_name_owned(const char *ptr, void *dst, void *chunk_ptr)
{
	g_bound_deform_helpers.store_nameref_owned(ptr, dst, chunk_ptr);
}

static void
yaap_df_hlp_fixed_bytes(const char *ptr, void *dst, void *chunk_ptr, uint32_t len)
{
	g_bound_deform_helpers.store_fixed_bytes(ptr, dst, chunk_ptr, len);
}

static void
yaap_df_hlp_bpchar1_u8(const char *ptr, uint8_t *dst)
{
	g_bound_deform_helpers.store_bpchar1_uint8(ptr, dst);
}

static size_t
yaap_df_hlp_varsize_any(const void *ptr)
{
	return g_bound_deform_helpers.varsize_any(ptr);
}

}  // extern "C"

struct SharedOrcModuleEntry {
	LLVMOrcResourceTrackerRef rt = nullptr;
	uint64_t generation = 0;
	uint64_t key_hash = 0;
	std::vector<uint8_t> key_bytes;
	uint64_t scalar_addr = 0;
	uint64_t batch_addr = 0;
	uint32_t refcount = 1;
	bool uses_hash_sym = false;
};

struct YaapOrcModuleHandle {
	SharedOrcModuleEntry *entry = nullptr;
};

struct SingletonEngineState {
	bool initialized = false;
	bool native_target_ready = false;
	uint64_t generation = 1;
	LLVMOrcLLJITRef lljit = nullptr;
	LLVMTargetRef target = nullptr;
	std::string triple;
	std::string cpu;
	std::string features;
	LLVMTargetMachineRef pass_tm_fast = nullptr;
	LLVMTargetMachineRef pass_tm_o1 = nullptr;
	LLVMTargetMachineRef pass_tm_default = nullptr;
	LLVMTargetMachineRef pass_tm_aggressive = nullptr;
	std::vector<SharedOrcModuleEntry *> active_modules;

	uint64_t lljit_init_count = 0;
	uint64_t total_modules_compiled = 0;
	uint64_t live_tracked_modules = 0;
	uint64_t evicted_modules = 0;
	uint64_t object_cache_hits = 0;
	uint64_t object_cache_stores = 0;
};

static std::mutex g_engine_mu;
static SingletonEngineState g_engine;
static YaapJitObjCacheCallbacks g_obj_cache_cbs{};

static void
write_err(char *err_buf, size_t err_buf_len, const char *msg)
{
	if (err_buf == nullptr || err_buf_len == 0)
		return;
	if (msg == nullptr)
		msg = "unknown LLVM JIT error";
	std::snprintf(err_buf, err_buf_len, "%s", msg);
}

static bool
consume_llvm_error(LLVMErrorRef err, std::string *out_msg)
{
	if (err == nullptr)
		return false;
	char *msg = LLVMGetErrorMessage(err);
	if (out_msg != nullptr)
		*out_msg = (msg != nullptr) ? msg : "unknown LLVM error";
	if (msg != nullptr)
		LLVMDisposeErrorMessage(msg);
	return true;
}

static bool
register_deform_helper_symbols_locked(LLVMOrcLLJITRef lljit, std::string *out_err)
{
	struct SymBind {
		const char *name;
		uintptr_t addr;
	};
	const SymBind binds[8] = {
		{"yaap_df_hlp_num64_fast",    reinterpret_cast<uintptr_t>(&yaap_df_hlp_num64_fast)},
		{"yaap_df_hlp_num64_scaled",  reinterpret_cast<uintptr_t>(&yaap_df_hlp_num64_scaled)},
		{"yaap_df_hlp_num128_scaled", reinterpret_cast<uintptr_t>(&yaap_df_hlp_num128_scaled)},
		{"yaap_df_hlp_str_owned",     reinterpret_cast<uintptr_t>(&yaap_df_hlp_str_owned)},
		{"yaap_df_hlp_name_owned",    reinterpret_cast<uintptr_t>(&yaap_df_hlp_name_owned)},
		{"yaap_df_hlp_fixed_bytes",   reinterpret_cast<uintptr_t>(&yaap_df_hlp_fixed_bytes)},
		{"yaap_df_hlp_bpchar1_u8",    reinterpret_cast<uintptr_t>(&yaap_df_hlp_bpchar1_u8)},
		{"yaap_df_hlp_varsize_any",   reinterpret_cast<uintptr_t>(&yaap_df_hlp_varsize_any)},
	};

	LLVMOrcCSymbolMapPair pairs[8]{};
	for (size_t i = 0; i < 8; ++i)
	{
		pairs[i].Name = LLVMOrcLLJITMangleAndIntern(lljit, binds[i].name);
		pairs[i].Sym.Address = static_cast<LLVMOrcExecutorAddress>(binds[i].addr);
		pairs[i].Sym.Flags.GenericFlags =
			LLVMJITSymbolGenericFlagsExported | LLVMJITSymbolGenericFlagsCallable;
		pairs[i].Sym.Flags.TargetFlags = 0;
	}

	LLVMOrcMaterializationUnitRef mu = LLVMOrcAbsoluteSymbols(pairs, 8);
	LLVMOrcJITDylibRef main_jd = LLVMOrcLLJITGetMainJITDylib(lljit);
	LLVMErrorRef def_err = LLVMOrcJITDylibDefine(main_jd, mu);
	if (def_err != nullptr)
	{
		LLVMOrcDisposeMaterializationUnit(mu);
		(void) consume_llvm_error(def_err, out_err);
		return false;
	}
	return true;
}

static bool
ensure_singleton_engine_locked(uint64_t *out_init_ns, std::string *out_err)
{
	if (out_init_ns != nullptr)
		*out_init_ns = 0;
	if (g_engine.initialized && g_engine.lljit != nullptr)
		return true;

	const auto t0 = std::chrono::steady_clock::now();
	if (!g_engine.native_target_ready)
	{
		LLVMInitializeNativeTarget();
		LLVMInitializeNativeAsmPrinter();
		LLVMInitializeNativeAsmParser();
		g_engine.native_target_ready = true;
	}

	char *triple_raw = LLVMGetDefaultTargetTriple();
	LLVMTargetRef target = nullptr;
	char *target_err = nullptr;
	if (triple_raw == nullptr || LLVMGetTargetFromTriple(triple_raw, &target, &target_err) != 0 || target == nullptr)
	{
		if (out_err != nullptr)
			*out_err = (target_err != nullptr) ? target_err : "LLVMGetTargetFromTriple failed";
		if (target_err != nullptr)
			LLVMDisposeMessage(target_err);
		if (triple_raw != nullptr)
			LLVMDisposeMessage(triple_raw);
		return false;
	}
	if (target_err != nullptr)
		LLVMDisposeMessage(target_err);

	char *cpu_raw = LLVMGetHostCPUName();
	char *feat_raw = LLVMGetHostCPUFeatures();
	const std::string triple_str = triple_raw;
	const std::string cpu_str = (cpu_raw != nullptr) ? cpu_raw : "";
	const std::string feat_str = (feat_raw != nullptr) ? feat_raw : "";
	LLVMDisposeMessage(triple_raw);
	if (cpu_raw != nullptr)
		LLVMDisposeMessage(cpu_raw);
	if (feat_raw != nullptr)
		LLVMDisposeMessage(feat_raw);

	LLVMTargetMachineRef lljit_tm = LLVMCreateTargetMachine(
		target,
		triple_str.c_str(),
		cpu_str.c_str(),
		feat_str.c_str(),
		LLVMCodeGenLevelDefault,
		LLVMRelocPIC,
		LLVMCodeModelDefault);
	if (lljit_tm == nullptr)
	{
		if (out_err != nullptr)
			*out_err = "LLVMCreateTargetMachine for LLJIT PIC failed";
		return false;
	}

	/* Takes ownership of lljit_tm and destroys it before returning. */
	LLVMOrcJITTargetMachineBuilderRef jtmb =
		LLVMOrcJITTargetMachineBuilderCreateFromTargetMachine(lljit_tm);

	LLVMOrcLLJITBuilderRef builder = LLVMOrcCreateLLJITBuilder();
	LLVMOrcLLJITBuilderSetJITTargetMachineBuilder(builder, jtmb);

	LLVMOrcLLJITRef lljit = nullptr;
	if (consume_llvm_error(LLVMOrcCreateLLJIT(&lljit, builder), out_err))
		return false;

	LLVMOrcDefinitionGeneratorRef dg = nullptr;
	LLVMErrorRef dg_err = LLVMOrcCreateDynamicLibrarySearchGeneratorForProcess(
		&dg, LLVMOrcLLJITGetGlobalPrefix(lljit), nullptr, nullptr);
	if (dg_err == nullptr && dg != nullptr)
		LLVMOrcJITDylibAddGenerator(LLVMOrcLLJITGetMainJITDylib(lljit), dg);
	else if (dg_err != nullptr)
		LLVMConsumeError(dg_err);

	if (!register_deform_helper_symbols_locked(lljit, out_err))
	{
		LLVMErrorRef d_err = LLVMOrcDisposeLLJIT(lljit);
		if (d_err != nullptr)
			LLVMConsumeError(d_err);
		return false;
	}

	g_engine.triple = triple_str;
	g_engine.cpu = cpu_str;
	g_engine.features = feat_str;
	g_engine.lljit = lljit;
	g_engine.target = target;
	g_engine.initialized = true;
	++g_engine.lljit_init_count;

	const auto t1 = std::chrono::steady_clock::now();
	if (out_init_ns != nullptr)
	{
		*out_init_ns = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
	}
	return true;
}

static uint8_t
resolve_effective_opt_tier(uint8_t tier)
{
	if (tier > YAAP_JIT_OPT_AGGRESSIVE_O3)
		return YAAP_JIT_OPT_LIGHT_O1;
	return tier;
}

static const char *
pass_pipeline_for_tier(uint8_t eff_tier)
{
	switch (eff_tier)
	{
		case YAAP_JIT_OPT_BASELINE_FAST: return "default<O0>";
		case YAAP_JIT_OPT_LIGHT_O1:      return "default<O1>";
		case YAAP_JIT_OPT_DEFAULT_O2:    return "default<O2>";
		case YAAP_JIT_OPT_AGGRESSIVE_O3: return "default<O3>";
		default:                         return "default<O1>";
	}
}

static LLVMTargetMachineRef
pass_target_machine_for_tier_locked(uint8_t eff_tier)
{
	LLVMTargetMachineRef *slot = &g_engine.pass_tm_o1;
	LLVMCodeGenOptLevel cg_level = LLVMCodeGenLevelLess;
	switch (eff_tier)
	{
		case YAAP_JIT_OPT_BASELINE_FAST:
			slot = &g_engine.pass_tm_fast;
			cg_level = LLVMCodeGenLevelNone;
			break;
		case YAAP_JIT_OPT_LIGHT_O1:
			slot = &g_engine.pass_tm_o1;
			cg_level = LLVMCodeGenLevelLess;
			break;
		case YAAP_JIT_OPT_DEFAULT_O2:
			slot = &g_engine.pass_tm_default;
			cg_level = LLVMCodeGenLevelDefault;
			break;
		case YAAP_JIT_OPT_AGGRESSIVE_O3:
			slot = &g_engine.pass_tm_aggressive;
			cg_level = LLVMCodeGenLevelAggressive;
			break;
		default:
			break;
	}
	if (*slot == nullptr && g_engine.target != nullptr)
	{
		*slot = LLVMCreateTargetMachine(
			g_engine.target,
			g_engine.triple.c_str(),
			g_engine.cpu.c_str(),
			g_engine.features.c_str(),
			cg_level,
			LLVMRelocPIC,
			LLVMCodeModelDefault);
	}
	return *slot;
}

static bool
allocate_thread_safe_llvm_context(LLVMOrcThreadSafeContextRef *out_tsc,
								  LLVMContextRef *out_lc)
{
#if LLVM_VERSION_MAJOR >= 21
	LLVMContextRef lc = LLVMContextCreate();
	if (lc == nullptr)
		return false;
	LLVMOrcThreadSafeContextRef tsc =
		LLVMOrcCreateNewThreadSafeContextFromLLVMContext(lc);
	if (tsc == nullptr)
	{
		LLVMContextDispose(lc);
		return false;
	}
#else
	LLVMOrcThreadSafeContextRef tsc = LLVMOrcCreateNewThreadSafeContext();
	if (tsc == nullptr)
		return false;
	LLVMContextRef lc = LLVMOrcThreadSafeContextGetContext(tsc);
	if (lc == nullptr)
	{
		LLVMOrcDisposeThreadSafeContext(tsc);
		return false;
	}
#endif
	*out_tsc = tsc;
	*out_lc = lc;
	return true;
}

static inline LLVMTypeRef
l_ptr(LLVMTypeRef t)
{
	return LLVMPointerType(t, 0);
}

static inline LLVMValueRef
l_sizet_const(LLVMTypeRef type_sizet, size_t i)
{
	return LLVMConstInt(type_sizet, i, 0);
}

static inline LLVMValueRef
l_gep(LLVMBuilderRef b, LLVMTypeRef t, LLVMValueRef v, LLVMValueRef *indices, unsigned nindices, const char *name)
{
	return LLVMBuildGEP2(b, t, v, indices, nindices, name);
}

static inline LLVMValueRef
l_struct_gep(LLVMBuilderRef b, LLVMTypeRef t, LLVMValueRef v, unsigned idx, const char *name)
{
	return LLVMBuildStructGEP2(b, t, v, idx, name);
}

static inline LLVMValueRef
l_load(LLVMBuilderRef b, LLVMTypeRef t, LLVMValueRef v, const char *name)
{
	return LLVMBuildLoad2(b, t, v, name);
}

static inline LLVMValueRef
l_load_struct_gep(LLVMBuilderRef b, LLVMTypeRef t, LLVMValueRef v, unsigned idx, const char *name)
{
	return l_load(b, LLVMStructGetTypeAtIndex(t, idx), l_struct_gep(b, t, v, idx, ""), name);
}

static inline LLVMValueRef
l_load_gep1(LLVMBuilderRef b, LLVMTypeRef t, LLVMValueRef v, LLVMValueRef idx, const char *name)
{
	return l_load(b, t, l_gep(b, t, v, &idx, 1, ""), name);
}

static inline LLVMValueRef
l_call(LLVMBuilderRef b, LLVMTypeRef fn_ty, LLVMValueRef fn, LLVMValueRef *args, unsigned nargs, const char *name)
{
	return LLVMBuildCall2(b, fn_ty, fn, args, nargs, name);
}

static inline LLVMValueRef
l_declare_ext_fn(LLVMModuleRef mod, const char *name, LLVMTypeRef fn_ty)
{
	LLVMValueRef fn = LLVMGetNamedFunction(mod, name);
	if (fn == nullptr)
		fn = LLVMAddFunction(mod, name, fn_ty);
	return fn;
}

static inline LLVMBasicBlockRef
l_bb_append_v(LLVMValueRef f, const char *fmt, ...)
{
	char buf[512];
	va_list args;
	va_start(args, fmt);
	std::vsnprintf(buf, sizeof(buf), fmt, args);
	va_end(args);
	LLVMContextRef lc = LLVMGetTypeContext(LLVMTypeOf(f));
	return LLVMAppendBasicBlockInContext(lc, f, buf);
}

static inline void
l_func_alwaysinline(LLVMValueRef fn_val)
{
	static const char attr_name[] = "alwaysinline";
	unsigned id = LLVMGetEnumAttributeKindForName(attr_name, sizeof(attr_name) - 1);
	LLVMContextRef lc = LLVMGetTypeContext(LLVMTypeOf(fn_val));
	LLVMAttributeRef ctx_attr = LLVMCreateEnumAttribute(lc, id, 0);
	LLVMAddAttributeAtIndex(fn_val, LLVMAttributeFunctionIndex, ctx_attr);
}

static inline void
l_param_add_enum_attr(LLVMValueRef fn_val, unsigned arg_zero_based, const char *attr_name, size_t attr_len)
{
	unsigned id = LLVMGetEnumAttributeKindForName(attr_name, attr_len);
	if (id == 0)
		return;
	LLVMContextRef lc = LLVMGetTypeContext(LLVMTypeOf(fn_val));
	LLVMAttributeRef attr = LLVMCreateEnumAttribute(lc, id, 0);
	LLVMAddAttributeAtIndex(fn_val, static_cast<LLVMAttributeIndex>(arg_zero_based + 1u), attr);
}

static inline void
l_callsite_alwaysinline(LLVMValueRef call_val)
{
	static const char attr_name[] = "alwaysinline";
	unsigned id = LLVMGetEnumAttributeKindForName(attr_name, sizeof(attr_name) - 1);
	LLVMAttributeRef attr =
		LLVMCreateEnumAttribute(LLVMGetTypeContext(LLVMTypeOf(call_val)), id, 0);
	LLVMAddCallSiteAttribute(call_val, LLVMAttributeFunctionIndex, attr);
}

static inline void
l_mark_invariant_load(LLVMContextRef lc, LLVMValueRef load_inst)
{
	unsigned kind = LLVMGetMDKindIDInContext(lc, "invariant.load", 14);
	LLVMMetadataRef empty_md = LLVMMDNodeInContext2(lc, nullptr, 0);
	LLVMSetMetadata(load_inst, kind, LLVMMetadataAsValue(lc, empty_md));
}

static LLVMTypeRef
build_heap_tuple_header_llvm_type(LLVMContextRef lc, const YaapJitLayoutInfo *layout)
{
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef elems[6] = {
		LLVMArrayType(i8, static_cast<unsigned>(layout->heap_hdr_ctid_offset)),
		LLVMArrayType(i8, static_cast<unsigned>(layout->heap_hdr_infomask2_offset -
												layout->heap_hdr_ctid_offset)),
		LLVMInt16TypeInContext(lc),
		LLVMInt16TypeInContext(lc),
		i8,
		LLVMArrayType(i8, 0)
	};
	LLVMTypeRef hdr_ty = LLVMStructCreateNamed(lc, "struct.HeapTupleHeaderData");
	LLVMStructSetBody(hdr_ty, elems, 6, /*Packed=*/1);
	return hdr_ty;
}

/*
 * Fast inline 16B YaapStringView builder for short 1-byte varlenas (<= 12B payload).
 *
 * Uses exact 8-4-2-1 power-of-two unaligned loads so it never reads past the
 * end of the tuple (page-boundary safe on 8 KiB PostgreSQL Heap buffers) and
 * leaves unused inline bytes zero-padded, bypassing C++ helper calls completely
 * for short VARCHAR / TEXT / BPCHAR values.
 */
static LLVMValueRef
build_inline_stringref_store_helper(LLVMModuleRef mod,
									LLVMContextRef lc,
									LLVMTypeRef str_fn_ty,
									LLVMValueRef v_str_fallback_fn,
									const char *parent_funcname)
{
	LLVMTypeRef type_i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef type_i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef type_i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef type_i64 = LLVMInt64TypeInContext(lc);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	char helper_name[160];
	std::snprintf(helper_name, sizeof(helper_name), "%s_str_inl12", parent_funcname);
	LLVMValueRef v_func = LLVMAddFunction(mod, helper_name, str_fn_ty);
	LLVMSetLinkage(v_func, LLVMInternalLinkage);

	LLVMValueRef v_ptr = LLVMGetParam(v_func, 0);
	LLVMValueRef v_dst = LLVMGetParam(v_func, 1);
	LLVMValueRef v_chunk = LLVMGetParam(v_func, 2);

	LLVMBasicBlockRef b_entry = LLVMAppendBasicBlockInContext(lc, v_func, "entry");
	LLVMBasicBlockRef b_chk_len = LLVMAppendBasicBlockInContext(lc, v_func, "chk_len");
	LLVMBasicBlockRef b_inl = LLVMAppendBasicBlockInContext(lc, v_func, "inl");
	LLVMBasicBlockRef b_c8 = LLVMAppendBasicBlockInContext(lc, v_func, "c8");
	LLVMBasicBlockRef b_m8 = LLVMAppendBasicBlockInContext(lc, v_func, "m8");
	LLVMBasicBlockRef b_c4 = LLVMAppendBasicBlockInContext(lc, v_func, "c4");
	LLVMBasicBlockRef b_m4 = LLVMAppendBasicBlockInContext(lc, v_func, "m4");
	LLVMBasicBlockRef b_c2 = LLVMAppendBasicBlockInContext(lc, v_func, "c2");
	LLVMBasicBlockRef b_m2 = LLVMAppendBasicBlockInContext(lc, v_func, "m2");
	LLVMBasicBlockRef b_c1 = LLVMAppendBasicBlockInContext(lc, v_func, "c1");
	LLVMBasicBlockRef b_done = LLVMAppendBasicBlockInContext(lc, v_func, "done");
	LLVMBasicBlockRef b_fallback = LLVMAppendBasicBlockInContext(lc, v_func, "fallback");

	auto gep_i8_const = [&](LLVMValueRef base, uint32_t off) {
		LLVMValueRef idx = LLVMConstInt(type_i32, off, 0);
		return LLVMBuildGEP2(b, type_i8, base, &idx, 1, "");
	};
	auto gep_i8_dyn = [&](LLVMValueRef base, LLVMValueRef off32) {
		return LLVMBuildGEP2(b, type_i8, base, &off32, 1, "");
	};

	LLVMPositionBuilderAtEnd(b, b_entry);
	LLVMValueRef v_hdr = LLVMBuildLoad2(b, type_i8, v_ptr, "hdr");
	LLVMValueRef v_tag1 = LLVMBuildICmp(
		b, LLVMIntEQ,
		LLVMBuildAnd(b, v_hdr, LLVMConstInt(type_i8, 0x01, 0), ""),
		LLVMConstInt(type_i8, 0x01, 0), "is_1b");
	LLVMValueRef v_not_ext = LLVMBuildICmp(
		b, LLVMIntNE, v_hdr, LLVMConstInt(type_i8, 0x01, 0), "not_1be");
	LLVMBuildCondBr(b, LLVMBuildAnd(b, v_tag1, v_not_ext, ""), b_chk_len, b_fallback);

	LLVMPositionBuilderAtEnd(b, b_chk_len);
	LLVMValueRef v_tot = LLVMBuildZExt(
		b, LLVMBuildLShr(b, v_hdr, LLVMConstInt(type_i8, 1, 0), ""), type_i32, "tot_len");
	LLVMValueRef v_ge1 = LLVMBuildICmp(b, LLVMIntUGE, v_tot, LLVMConstInt(type_i32, 1, 0), "");
	LLVMValueRef v_le13 = LLVMBuildICmp(b, LLVMIntULE, v_tot, LLVMConstInt(type_i32, 13, 0), "");
	LLVMBuildCondBr(b, LLVMBuildAnd(b, v_ge1, v_le13, ""), b_inl, b_fallback);

	LLVMPositionBuilderAtEnd(b, b_inl);
	LLVMValueRef v_len = LLVMBuildSub(b, v_tot, LLVMConstInt(type_i32, 1, 0), "pay_len");
	/* Zero-init 16-byte YaapStringView and write 32-bit length at offset 0 */
	LLVMValueRef st_z0 = LLVMBuildStore(
		b, LLVMConstInt(type_i64, 0, 0), LLVMBuildBitCast(b, v_dst, l_ptr(type_i64), ""));
	LLVMSetAlignment(st_z0, 4);
	LLVMValueRef st_z1 = LLVMBuildStore(
		b, LLVMConstInt(type_i64, 0, 0),
		LLVMBuildBitCast(b, gep_i8_const(v_dst, 8), l_ptr(type_i64), ""));
	LLVMSetAlignment(st_z1, 4);
	LLVMValueRef st_len = LLVMBuildStore(
		b, v_len, LLVMBuildBitCast(b, v_dst, l_ptr(type_i32), ""));
	LLVMSetAlignment(st_len, 4);

	LLVMValueRef v_src = gep_i8_const(v_ptr, 1);
	LLVMValueRef v_out = gep_i8_const(v_dst, 4);

	LLVMValueRef v_has8 = LLVMBuildICmp(
		b, LLVMIntNE, LLVMBuildAnd(b, v_len, LLVMConstInt(type_i32, 8, 0), ""),
		LLVMConstInt(type_i32, 0, 0), "");
	LLVMBuildCondBr(b, v_has8, b_c8, b_m8);

	LLVMPositionBuilderAtEnd(b, b_c8);
	{
		LLVMValueRef ld8 = LLVMBuildLoad2(b, type_i64, LLVMBuildBitCast(b, v_src, l_ptr(type_i64), ""), "");
		LLVMSetAlignment(ld8, 1);
		LLVMValueRef st8 = LLVMBuildStore(b, ld8, LLVMBuildBitCast(b, v_out, l_ptr(type_i64), ""));
		LLVMSetAlignment(st8, 4);
		LLVMBuildBr(b, b_m8);
	}

	LLVMPositionBuilderAtEnd(b, b_m8);
	LLVMValueRef off1 = LLVMBuildPhi(b, type_i32, "off1");
	{
		LLVMValueRef vals[2] = {LLVMConstInt(type_i32, 0, 0), LLVMConstInt(type_i32, 8, 0)};
		LLVMBasicBlockRef bbs[2] = {b_inl, b_c8};
		LLVMAddIncoming(off1, vals, bbs, 2);
	}
	LLVMValueRef v_has4 = LLVMBuildICmp(
		b, LLVMIntNE, LLVMBuildAnd(b, v_len, LLVMConstInt(type_i32, 4, 0), ""),
		LLVMConstInt(type_i32, 0, 0), "");
	LLVMBuildCondBr(b, v_has4, b_c4, b_m4);

	LLVMPositionBuilderAtEnd(b, b_c4);
	{
		LLVMValueRef ld4 = LLVMBuildLoad2(
			b, type_i32, LLVMBuildBitCast(b, gep_i8_dyn(v_src, off1), l_ptr(type_i32), ""), "");
		LLVMSetAlignment(ld4, 1);
		LLVMValueRef st4 = LLVMBuildStore(
			b, ld4, LLVMBuildBitCast(b, gep_i8_dyn(v_out, off1), l_ptr(type_i32), ""));
		LLVMSetAlignment(st4, 4);
	}
	LLVMValueRef off1_p4 = LLVMBuildAdd(b, off1, LLVMConstInt(type_i32, 4, 0), "off1_p4");
	LLVMBuildBr(b, b_m4);

	LLVMPositionBuilderAtEnd(b, b_m4);
	LLVMValueRef off2 = LLVMBuildPhi(b, type_i32, "off2");
	{
		LLVMValueRef vals[2] = {off1, off1_p4};
		LLVMBasicBlockRef bbs[2] = {b_m8, b_c4};
		LLVMAddIncoming(off2, vals, bbs, 2);
	}
	LLVMValueRef v_has2 = LLVMBuildICmp(
		b, LLVMIntNE, LLVMBuildAnd(b, v_len, LLVMConstInt(type_i32, 2, 0), ""),
		LLVMConstInt(type_i32, 0, 0), "");
	LLVMBuildCondBr(b, v_has2, b_c2, b_m2);

	LLVMPositionBuilderAtEnd(b, b_c2);
	{
		LLVMValueRef ld2 = LLVMBuildLoad2(
			b, type_i16, LLVMBuildBitCast(b, gep_i8_dyn(v_src, off2), l_ptr(type_i16), ""), "");
		LLVMSetAlignment(ld2, 1);
		LLVMValueRef st2 = LLVMBuildStore(
			b, ld2, LLVMBuildBitCast(b, gep_i8_dyn(v_out, off2), l_ptr(type_i16), ""));
		LLVMSetAlignment(st2, 2);
	}
	LLVMValueRef off2_p2 = LLVMBuildAdd(b, off2, LLVMConstInt(type_i32, 2, 0), "off2_p2");
	LLVMBuildBr(b, b_m2);

	LLVMPositionBuilderAtEnd(b, b_m2);
	LLVMValueRef off3 = LLVMBuildPhi(b, type_i32, "off3");
	{
		LLVMValueRef vals[2] = {off2, off2_p2};
		LLVMBasicBlockRef bbs[2] = {b_m4, b_c2};
		LLVMAddIncoming(off3, vals, bbs, 2);
	}
	LLVMValueRef v_has1 = LLVMBuildICmp(
		b, LLVMIntNE, LLVMBuildAnd(b, v_len, LLVMConstInt(type_i32, 1, 0), ""),
		LLVMConstInt(type_i32, 0, 0), "");
	LLVMBuildCondBr(b, v_has1, b_c1, b_done);

	LLVMPositionBuilderAtEnd(b, b_c1);
	{
		LLVMValueRef ld1 = LLVMBuildLoad2(b, type_i8, gep_i8_dyn(v_src, off3), "");
		LLVMBuildStore(b, ld1, gep_i8_dyn(v_out, off3));
		LLVMBuildBr(b, b_done);
	}

	LLVMPositionBuilderAtEnd(b, b_done);
	LLVMBuildRetVoid(b);

	LLVMPositionBuilderAtEnd(b, b_fallback);
	{
		LLVMValueRef args[3] = {v_ptr, v_dst, v_chunk};
		l_call(b, str_fn_ty, v_str_fallback_fn, args, 3, "");
		LLVMBuildRetVoid(b);
	}

	LLVMDisposeBuilder(b);
	return v_func;
}

static LLVMValueRef
build_numeric_scale2_fast_store_helper(LLVMModuleRef mod,
									   LLVMContextRef lc,
									   const YaapJitLayoutInfo *layout,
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
	const int32_t fast_scale = layout->fast_numeric_scale;
	const bool big_endian = layout->big_endian;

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
		LLVMValueRef idx = LLVMConstInt(type_i32, offset, 0);
		return gep_i8(base, idx, name);
	};

	char helper_name[160];
	std::snprintf(helper_name, sizeof(helper_name), "%s_numeric_s2_fast", parent_funcname);
	LLVMValueRef v_func = LLVMAddFunction(mod, helper_name, num_fn_ty);
	LLVMSetLinkage(v_func, LLVMInternalLinkage);
	LLVMValueRef v_ptr = LLVMGetParam(v_func, 0);
	LLVMValueRef v_dst = LLVMGetParam(v_func, 1);
	LLVMValueRef v_chunk = LLVMGetParam(v_func, 2);
	LLVMValueRef v_chunk_slot = LLVMGetParam(v_func, 3);

	LLVMBasicBlockRef b_entry = LLVMAppendBasicBlockInContext(lc, v_func, "entry");
	LLVMBasicBlockRef b_oneb = LLVMAppendBasicBlockInContext(lc, v_func, "oneb");
	LLVMBasicBlockRef b_fourb = LLVMAppendBasicBlockInContext(lc, v_func, "fourb");
	LLVMBasicBlockRef b_parse = LLVMAppendBasicBlockInContext(lc, v_func, "parse");
	LLVMBasicBlockRef b_parse_dispatch = LLVMAppendBasicBlockInContext(lc, v_func, "parse_dispatch");
	LLVMBasicBlockRef b_short = LLVMAppendBasicBlockInContext(lc, v_func, "short");
	LLVMBasicBlockRef b_long = LLVMAppendBasicBlockInContext(lc, v_func, "long");
	LLVMBasicBlockRef b_decode_init = LLVMAppendBasicBlockInContext(lc, v_func, "decode_init");
	LLVMBasicBlockRef b_int_cond = LLVMAppendBasicBlockInContext(lc, v_func, "int_cond");
	LLVMBasicBlockRef b_int_body = LLVMAppendBasicBlockInContext(lc, v_func, "int_body");
	LLVMBasicBlockRef b_int_load_digit = LLVMAppendBasicBlockInContext(lc, v_func, "int_load_digit");
	LLVMBasicBlockRef b_int_latch = LLVMAppendBasicBlockInContext(lc, v_func, "int_latch");
	LLVMBasicBlockRef b_frac_prep = LLVMAppendBasicBlockInContext(lc, v_func, "frac_prep");
	LLVMBasicBlockRef b_frac_load = LLVMAppendBasicBlockInContext(lc, v_func, "frac_load");
	LLVMBasicBlockRef b_frac_check = LLVMAppendBasicBlockInContext(lc, v_func, "frac_check");
	LLVMBasicBlockRef b_trailing_cond = LLVMAppendBasicBlockInContext(lc, v_func, "trailing_cond");
	LLVMBasicBlockRef b_trailing_body = LLVMAppendBasicBlockInContext(lc, v_func, "trailing_body");
	LLVMBasicBlockRef b_store = LLVMAppendBasicBlockInContext(lc, v_func, "store");
	LLVMBasicBlockRef b_fallback = LLVMAppendBasicBlockInContext(lc, v_func, "fallback");

	LLVMPositionBuilderAtEnd(b, b_entry);
	LLVMValueRef payload_ptr_p = LLVMBuildAlloca(b, l_ptr(type_i8), "payload_ptr");
	LLVMValueRef payload_size_p = LLVMBuildAlloca(b, type_i32, "payload_size");
	LLVMValueRef digits_ptr_p = LLVMBuildAlloca(b, l_ptr(type_i8), "digits_ptr");
	LLVMValueRef ndigits_p = LLVMBuildAlloca(b, type_i32, "ndigits");
	LLVMValueRef weight_p = LLVMBuildAlloca(b, type_i32, "weight");
	LLVMValueRef negative_p = LLVMBuildAlloca(b, type_i1, "negative");
	LLVMValueRef accum_p = LLVMBuildAlloca(b, type_i64, "accum");
	LLVMValueRef idx_p = LLVMBuildAlloca(b, type_i32, "idx");
	LLVMValueRef frac_digit_p = LLVMBuildAlloca(b, type_i32, "frac_digit");
	{
		LLVMValueRef v_first_byte = load_i8(v_ptr, "varhdr1");
		LLVMValueRef v_is_1b = big_endian
			? LLVMBuildICmp(b, LLVMIntEQ,
							LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0x80, 0), ""),
							LLVMConstInt(type_i8, 0x80, 0), "is_1b")
			: LLVMBuildICmp(b, LLVMIntEQ,
							LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0x01, 0), ""),
							LLVMConstInt(type_i8, 0x01, 0), "is_1b");
		LLVMBuildCondBr(b, v_is_1b, b_oneb, b_fourb);
	}

	LLVMPositionBuilderAtEnd(b, b_oneb);
	{
		LLVMValueRef v_first_byte = load_i8(v_ptr, "oneb_hdr");
		LLVMValueRef v_is_external = big_endian
			? LLVMBuildICmp(b, LLVMIntEQ, v_first_byte, LLVMConstInt(type_i8, 0x80, 0), "is_external")
			: LLVMBuildICmp(b, LLVMIntEQ, v_first_byte, LLVMConstInt(type_i8, 0x01, 0), "is_external");
		LLVMValueRef v_total_size = big_endian
			? LLVMBuildZExt(b, LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0x7F, 0), ""), type_i32, "oneb_size")
			: LLVMBuildZExt(b, LLVMBuildLShr(b, v_first_byte, LLVMConstInt(type_i8, 1, 0), ""), type_i32, "oneb_size");
		LLVMValueRef v_valid_size =
			LLVMBuildICmp(b, LLVMIntUGE, v_total_size, LLVMConstInt(type_i32, 1, 0), "oneb_valid");
		LLVMValueRef v_ok = LLVMBuildAnd(b, LLVMBuildNot(b, v_is_external, ""), v_valid_size, "oneb_ok");
		LLVMBuildStore(b, gep_const_i8(v_ptr, 1, ""), payload_ptr_p);
		LLVMBuildStore(b, LLVMBuildSub(b, v_total_size, LLVMConstInt(type_i32, 1, 0), ""), payload_size_p);
		LLVMBuildCondBr(b, v_ok, b_parse, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_fourb);
	{
		LLVMValueRef v_first_byte = load_i8(v_ptr, "fourb_hdr1");
		LLVMValueRef v_header32 = load_i32_from_i8(v_ptr, "fourb_hdr");
		LLVMValueRef v_is_compressed = big_endian
			? LLVMBuildICmp(b, LLVMIntEQ,
							LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0xC0, 0), ""),
							LLVMConstInt(type_i8, 0x40, 0), "is_compressed")
			: LLVMBuildICmp(b, LLVMIntEQ,
							LLVMBuildAnd(b, v_first_byte, LLVMConstInt(type_i8, 0x03, 0), ""),
							LLVMConstInt(type_i8, 0x02, 0), "is_compressed");
		LLVMValueRef v_total_size = big_endian
			? LLVMBuildAnd(b, v_header32, LLVMConstInt(type_i32, 0x3FFFFFFF, 0), "fourb_size")
			: LLVMBuildAnd(b,
						   LLVMBuildLShr(b, v_header32, LLVMConstInt(type_i32, 2, 0), ""),
						   LLVMConstInt(type_i32, 0x3FFFFFFF, 0), "fourb_size");
		LLVMValueRef v_valid_size =
			LLVMBuildICmp(b, LLVMIntUGE, v_total_size, LLVMConstInt(type_i32, 4, 0), "fourb_valid");
		LLVMValueRef v_ok = LLVMBuildAnd(b, LLVMBuildNot(b, v_is_compressed, ""), v_valid_size, "fourb_ok");
		LLVMBuildStore(b, gep_const_i8(v_ptr, 4, ""), payload_ptr_p);
		LLVMBuildStore(b, LLVMBuildSub(b, v_total_size, LLVMConstInt(type_i32, 4, 0), ""), payload_size_p);
		LLVMBuildCondBr(b, v_ok, b_parse, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_parse);
	{
		LLVMValueRef v_payload_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), payload_ptr_p, "payload_ptr");
		LLVMValueRef v_header16 = load_i16_from_i8(v_payload_ptr, "numeric_hdr");
		LLVMValueRef v_signmask = LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0xC000, 0), "signmask");
		LLVMValueRef v_is_special =
			LLVMBuildICmp(b, LLVMIntEQ, v_signmask, LLVMConstInt(type_i16, 0xC000, 0), "is_special");
		LLVMBuildCondBr(b, v_is_special, b_fallback, b_parse_dispatch);
	}

	LLVMPositionBuilderAtEnd(b, b_parse_dispatch);
	{
		LLVMValueRef v_payload_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), payload_ptr_p, "payload_ptr");
		LLVMValueRef v_header16 = load_i16_from_i8(v_payload_ptr, "numeric_hdr_dispatch");
		LLVMValueRef v_signmask = LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0xC000, 0), "signmask_dispatch");
		LLVMValueRef v_is_short =
			LLVMBuildICmp(b, LLVMIntEQ, v_signmask, LLVMConstInt(type_i16, 0x8000, 0), "is_short_dispatch");
		LLVMBuildCondBr(b, v_is_short, b_short, b_long);
	}

	LLVMPositionBuilderAtEnd(b, b_short);
	{
		LLVMValueRef v_payload_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), payload_ptr_p, "payload_ptr");
		LLVMValueRef v_payload_size = LLVMBuildLoad2(b, type_i32, payload_size_p, "payload_size");
		LLVMValueRef v_header16 = load_i16_from_i8(v_payload_ptr, "short_hdr");
		LLVMValueRef v_valid = LLVMBuildICmp(b, LLVMIntUGE, v_payload_size, LLVMConstInt(type_i32, 2, 0), "short_has_hdr");
		LLVMValueRef v_body_bytes = LLVMBuildSub(b, v_payload_size, LLVMConstInt(type_i32, 2, 0), "short_body");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntEQ,
											 LLVMBuildAnd(b, v_body_bytes, LLVMConstInt(type_i32, 1, 0), ""),
											 LLVMConstInt(type_i32, 0, 0), "short_even"),
							   "short_valid");
		LLVMValueRef v_dscale = LLVMBuildAnd(b,
			LLVMBuildLShr(b,
						  LLVMBuildZExt(b,
										LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x1F80, 0), ""),
										type_i32, ""),
						  LLVMConstInt(type_i32, 7, 0), ""),
			LLVMConstInt(type_i32, 0xFF, 0), "short_dscale");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntULE, v_dscale, LLVMConstInt(type_i32, fast_scale, 0), ""),
							   "short_scale_ok");
		LLVMValueRef v_weight_bits =
			LLVMBuildZExt(b, LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x003F, 0), ""), type_i32, "short_weight_bits");
		LLVMValueRef v_weight_signed =
			LLVMBuildSelect(b,
							LLVMBuildICmp(b, LLVMIntNE,
										  LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x0040, 0), ""),
										  LLVMConstInt(type_i16, 0, 0), "short_weight_neg"),
							LLVMBuildOr(b, v_weight_bits, LLVMConstInt(type_i32, static_cast<uint64_t>(~0x003F), 1), ""),
							v_weight_bits, "short_weight");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntSLE, v_weight_signed, LLVMConstInt(type_i32, 3, 1), ""),
							   "short_weight_ok");
		LLVMValueRef v_negative =
			LLVMBuildICmp(b, LLVMIntNE,
						  LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x2000, 0), ""),
						  LLVMConstInt(type_i16, 0, 0), "short_negative");
		LLVMBuildStore(b, gep_const_i8(v_payload_ptr, 2, ""), digits_ptr_p);
		LLVMBuildStore(b, LLVMBuildLShr(b, v_body_bytes, LLVMConstInt(type_i32, 1, 0), ""), ndigits_p);
		LLVMBuildStore(b, v_weight_signed, weight_p);
		LLVMBuildStore(b, v_negative, negative_p);
		LLVMBuildCondBr(b, v_valid, b_decode_init, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_long);
	{
		LLVMValueRef v_payload_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), payload_ptr_p, "payload_ptr");
		LLVMValueRef v_payload_size = LLVMBuildLoad2(b, type_i32, payload_size_p, "payload_size");
		LLVMValueRef v_header16 = load_i16_from_i8(v_payload_ptr, "long_hdr");
		LLVMValueRef v_weight = LLVMBuildSExt(b,
			load_i16_from_i8(gep_const_i8(v_payload_ptr, 2, ""), "long_weight"),
			type_i32, "long_weight32");
		LLVMValueRef v_valid = LLVMBuildICmp(b, LLVMIntUGE, v_payload_size, LLVMConstInt(type_i32, 4, 0), "long_has_hdr");
		LLVMValueRef v_body_bytes = LLVMBuildSub(b, v_payload_size, LLVMConstInt(type_i32, 4, 0), "long_body");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntEQ,
											 LLVMBuildAnd(b, v_body_bytes, LLVMConstInt(type_i32, 1, 0), ""),
											 LLVMConstInt(type_i32, 0, 0), "long_even"),
							   "long_valid");
		LLVMValueRef v_dscale = LLVMBuildAnd(b,
			LLVMBuildZExt(b, LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0x3FFF, 0), ""), type_i32, ""),
			LLVMConstInt(type_i32, 0x3FFF, 0), "long_dscale");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntULE, v_dscale, LLVMConstInt(type_i32, fast_scale, 0), ""),
							   "long_scale_ok");
		v_valid = LLVMBuildAnd(b, v_valid,
							   LLVMBuildICmp(b, LLVMIntSLE, v_weight, LLVMConstInt(type_i32, 3, 1), ""),
							   "long_weight_ok");
		LLVMValueRef v_negative =
			LLVMBuildICmp(b, LLVMIntEQ,
						  LLVMBuildAnd(b, v_header16, LLVMConstInt(type_i16, 0xC000, 0), ""),
						  LLVMConstInt(type_i16, 0x4000, 0), "long_negative");
		LLVMBuildStore(b, gep_const_i8(v_payload_ptr, 4, ""), digits_ptr_p);
		LLVMBuildStore(b, LLVMBuildLShr(b, v_body_bytes, LLVMConstInt(type_i32, 1, 0), ""), ndigits_p);
		LLVMBuildStore(b, v_weight, weight_p);
		LLVMBuildStore(b, v_negative, negative_p);
		LLVMBuildCondBr(b, v_valid, b_decode_init, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_decode_init);
	LLVMBuildStore(b, LLVMConstInt(type_i64, 0, 0), accum_p);
	LLVMBuildStore(b, LLVMConstInt(type_i32, 0, 0), idx_p);
	LLVMBuildBr(b, b_int_cond);

	LLVMPositionBuilderAtEnd(b, b_int_cond);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "idx");
		LLVMValueRef v_weight = LLVMBuildLoad2(b, type_i32, weight_p, "weight");
		LLVMValueRef v_continue = LLVMBuildICmp(b, LLVMIntSLE, v_idx, v_weight, "int_continue");
		LLVMBuildCondBr(b, v_continue, b_int_body, b_frac_prep);
	}

	LLVMPositionBuilderAtEnd(b, b_int_body);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "idx");
		LLVMValueRef v_ndigits = LLVMBuildLoad2(b, type_i32, ndigits_p, "ndigits");
		LLVMValueRef v_has_digit = LLVMBuildICmp(b, LLVMIntSLT, v_idx, v_ndigits, "has_digit");
		LLVMValueRef v_accum =
			LLVMBuildMul(b, LLVMBuildLoad2(b, type_i64, accum_p, "accum"),
						 LLVMConstInt(type_i64, kNumericNBase, 0), "accum_mul");
		LLVMBuildStore(b, v_accum, accum_p);
		LLVMBuildCondBr(b, v_has_digit, b_int_load_digit, b_int_latch);
	}

	LLVMPositionBuilderAtEnd(b, b_int_load_digit);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "idx");
		LLVMValueRef v_digits_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), digits_ptr_p, "digits_ptr");
		LLVMValueRef v_digit_ptr =
			gep_i8(v_digits_ptr, LLVMBuildMul(b, v_idx, LLVMConstInt(type_i32, 2, 0), ""), "");
		LLVMValueRef v_digit = LLVMBuildSExt(b, load_i16_from_i8(v_digit_ptr, "digit"), type_i64, "digit64");
		LLVMBuildStore(b,
					   LLVMBuildAdd(b, LLVMBuildLoad2(b, type_i64, accum_p, "accum"), v_digit, "accum_add"),
					   accum_p);
		LLVMBuildBr(b, b_int_latch);
	}

	LLVMPositionBuilderAtEnd(b, b_int_latch);
	LLVMBuildStore(b,
				   LLVMBuildAdd(b, LLVMBuildLoad2(b, type_i32, idx_p, "idx"),
								LLVMConstInt(type_i32, 1, 0), "idx_next"),
				   idx_p);
	LLVMBuildBr(b, b_int_cond);

	LLVMPositionBuilderAtEnd(b, b_frac_prep);
	{
		LLVMValueRef v_weight = LLVMBuildLoad2(b, type_i32, weight_p, "weight");
		LLVMValueRef v_frac_index = LLVMBuildAdd(b, v_weight, LLVMConstInt(type_i32, 1, 0), "frac_index");
		LLVMValueRef v_ndigits = LLVMBuildLoad2(b, type_i32, ndigits_p, "ndigits");
		LLVMValueRef v_in_range =
			LLVMBuildAnd(b,
						 LLVMBuildICmp(b, LLVMIntSGE, v_frac_index, LLVMConstInt(type_i32, 0, 0), ""),
						 LLVMBuildICmp(b, LLVMIntSLT, v_frac_index, v_ndigits, ""),
						 "frac_in_range");
		LLVMBuildStore(b, LLVMConstInt(type_i32, 0, 0), frac_digit_p);
		LLVMBuildStore(b, v_frac_index, idx_p);
		LLVMBuildCondBr(b, v_in_range, b_frac_load, b_frac_check);
	}

	LLVMPositionBuilderAtEnd(b, b_frac_load);
	{
		LLVMValueRef v_frac_index = LLVMBuildLoad2(b, type_i32, idx_p, "frac_index");
		LLVMValueRef v_digits_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), digits_ptr_p, "digits_ptr");
		LLVMValueRef v_digit_ptr =
			gep_i8(v_digits_ptr, LLVMBuildMul(b, v_frac_index, LLVMConstInt(type_i32, 2, 0), ""), "");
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
						  LLVMBuildURem(b, v_frac_digit, LLVMConstInt(type_i32, 100, 0), ""),
						  LLVMConstInt(type_i32, 0, 0), "frac_exact");
		LLVMValueRef v_start =
			LLVMBuildAdd(b, LLVMBuildLoad2(b, type_i32, idx_p, "frac_index"),
						 LLVMConstInt(type_i32, 1, 0), "trail_start");
		LLVMValueRef v_nonneg_start =
			LLVMBuildSelect(b,
							LLVMBuildICmp(b, LLVMIntSGE, v_start, LLVMConstInt(type_i32, 0, 0), ""),
							v_start, LLVMConstInt(type_i32, 0, 0), "trail_start_nonneg");
		LLVMBuildStore(b,
					   LLVMBuildAdd(b,
									LLVMBuildMul(b, LLVMBuildLoad2(b, type_i64, accum_p, "accum"),
												 LLVMConstInt(type_i64, 100, 0), ""),
									LLVMBuildZExt(b,
												  LLVMBuildUDiv(b, v_frac_digit, LLVMConstInt(type_i32, 100, 0), ""),
												  type_i64, ""),
									"scaled_accum"),
					   accum_p);
		LLVMBuildStore(b, v_nonneg_start, idx_p);
		LLVMBuildCondBr(b, v_is_exact, b_trailing_cond, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_trailing_cond);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "trail_idx");
		LLVMValueRef v_ndigits = LLVMBuildLoad2(b, type_i32, ndigits_p, "ndigits");
		LLVMValueRef v_continue = LLVMBuildICmp(b, LLVMIntSLT, v_idx, v_ndigits, "trail_continue");
		LLVMBuildCondBr(b, v_continue, b_trailing_body, b_store);
	}

	LLVMPositionBuilderAtEnd(b, b_trailing_body);
	{
		LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, idx_p, "trail_idx");
		LLVMValueRef v_digits_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), digits_ptr_p, "digits_ptr");
		LLVMValueRef v_digit_ptr =
			gep_i8(v_digits_ptr, LLVMBuildMul(b, v_idx, LLVMConstInt(type_i32, 2, 0), ""), "");
		LLVMValueRef v_digit = load_i16_from_i8(v_digit_ptr, "trail_digit");
		LLVMBuildStore(b, LLVMBuildAdd(b, v_idx, LLVMConstInt(type_i32, 1, 0), "trail_next"), idx_p);
		LLVMBuildCondBr(b,
						LLVMBuildICmp(b, LLVMIntEQ, v_digit, LLVMConstInt(type_i16, 0, 0), "trail_zero"),
						b_trailing_cond, b_fallback);
	}

	LLVMPositionBuilderAtEnd(b, b_store);
	{
		LLVMValueRef v_accum = LLVMBuildLoad2(b, type_i64, accum_p, "accum");
		LLVMValueRef v_negative = LLVMBuildLoad2(b, type_i1, negative_p, "negative");
		LLVMValueRef v_final =
			LLVMBuildSelect(b, v_negative,
							LLVMBuildSub(b, LLVMConstInt(type_i64, 0, 0), v_accum, "neg_accum"),
							v_accum, "final");
		LLVMBuildStore(b, v_final, v_dst);
		LLVMBuildRetVoid(b);
	}

	LLVMPositionBuilderAtEnd(b, b_fallback);
	{
		LLVMValueRef args[] = {v_ptr, v_dst, v_chunk, v_chunk_slot};
		l_call(b, num_fn_ty, v_num_fallback_fn, args, 4, "");
		LLVMBuildRetVoid(b);
	}

	LLVMDisposeBuilder(b);
	return v_func;
}

static LLVMValueRef
compile_deform_to_datachunk(LLVMModuleRef mod,
							const YaapJitCompileRequest *req,
							LLVMTypeRef type_sizet,
							LLVMTypeRef type_heap_tuple_header,
							const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);
	const YaapJitLayoutInfo *layout = req->layout;

	LLVMTypeRef type_i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef type_i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef type_i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef type_i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef type_f32 = LLVMFloatTypeInContext(lc);
	LLVMTypeRef type_f64 = LLVMDoubleTypeInContext(lc);

	LLVMTypeRef param_types[5] = {
		l_ptr(type_heap_tuple_header),
		l_ptr(l_ptr(type_i8)),
		l_ptr(l_ptr(type_i8)),
		type_i32,
		l_ptr(type_i8)
	};
	LLVMTypeRef func_sig = LLVMFunctionType(LLVMVoidTypeInContext(lc), param_types, 5, 0);
	LLVMValueRef v_func = LLVMAddFunction(mod, funcname, func_sig);
	if (req->want_batch)
		l_func_alwaysinline(v_func);
	LLVMValueRef v_tuphdr = LLVMGetParam(v_func, 0);
	LLVMValueRef v_col_data = LLVMGetParam(v_func, 1);
	LLVMValueRef v_col_validity = LLVMGetParam(v_func, 2);
	LLVMValueRef v_row_idx = LLVMGetParam(v_func, 3);
	LLVMValueRef v_owner_chunk = LLVMGetParam(v_func, 4);

	LLVMTypeRef num_fn_args[4] = { l_ptr(type_i8), l_ptr(type_i64), l_ptr(type_i8), type_i16 };
	LLVMTypeRef num64_scaled_fn_args[6] = { l_ptr(type_i8), l_ptr(type_i64), type_i32, type_i32, l_ptr(type_i8), type_i16 };
	LLVMTypeRef num128_scaled_fn_args[5] = { l_ptr(type_i8), l_ptr(type_i8), type_i32, l_ptr(type_i8), type_i16 };
	LLVMTypeRef str_fn_args[3] = { l_ptr(type_i8), l_ptr(type_i8), l_ptr(type_i8) };
	LLVMTypeRef fixed_fn_args[4] = { l_ptr(type_i8), l_ptr(type_i8), l_ptr(type_i8), type_i32 };
	LLVMTypeRef bpchar1_fn_args[2] = { l_ptr(type_i8), l_ptr(type_i8) };
	LLVMTypeRef varsize_any_args[1] = { l_ptr(type_i8) };

	LLVMTypeRef num_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), num_fn_args, 4, 0);
	LLVMTypeRef num64_scaled_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), num64_scaled_fn_args, 6, 0);
	LLVMTypeRef num128_scaled_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), num128_scaled_fn_args, 5, 0);
	LLVMTypeRef str_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), str_fn_args, 3, 0);
	LLVMTypeRef fixed_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), fixed_fn_args, 4, 0);
	LLVMTypeRef bpchar1_fn_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), bpchar1_fn_args, 2, 0);
	LLVMTypeRef varsize_any_ty = LLVMFunctionType(type_sizet, varsize_any_args, 1, 0);

	/* 100% PIC external symbol declarations resolved per-process via JITLink */
	LLVMValueRef v_num_fn = l_declare_ext_fn(mod, "yaap_df_hlp_num64_fast", num_fn_ty);
	LLVMValueRef v_num64_scaled_fn = l_declare_ext_fn(mod, "yaap_df_hlp_num64_scaled", num64_scaled_fn_ty);
	LLVMValueRef v_num128_scaled_fn = l_declare_ext_fn(mod, "yaap_df_hlp_num128_scaled", num128_scaled_fn_ty);
	LLVMValueRef v_str_fn = l_declare_ext_fn(mod, "yaap_df_hlp_str_owned", str_fn_ty);
	LLVMValueRef v_name_fn = l_declare_ext_fn(mod, "yaap_df_hlp_name_owned", str_fn_ty);
	LLVMValueRef v_fixed_fn = l_declare_ext_fn(mod, "yaap_df_hlp_fixed_bytes", fixed_fn_ty);
	LLVMValueRef v_bpchar1_fn = l_declare_ext_fn(mod, "yaap_df_hlp_bpchar1_u8", bpchar1_fn_ty);
	LLVMValueRef v_varsize_any_fn = l_declare_ext_fn(mod, "yaap_df_hlp_varsize_any", varsize_any_ty);

	int numeric_fast_target_count = 0;
	int inline_str_target_count = 0;
	for (int32_t i = 0; i < req->ntargets; i++)
	{
		if (req->targets[i].decode_kind == YAAP_JIT_DECODE_NUMERIC &&
			req->targets[i].numeric_scale == layout->fast_numeric_scale &&
			req->targets[i].numeric_prec > 0 &&
			req->targets[i].numeric_prec <= 18)
		{
			++numeric_fast_target_count;
		}
		else if (!layout->big_endian &&
				 (req->targets[i].decode_kind == YAAP_JIT_DECODE_STRING_REF ||
				  req->targets[i].decode_kind == YAAP_JIT_DECODE_VARLENA_RAW))
		{
			++inline_str_target_count;
		}
	}
	LLVMValueRef v_num_fast_s2_fn = (numeric_fast_target_count > 0)
		? build_numeric_scale2_fast_store_helper(mod, lc, layout, num_fn_ty, v_num_fn, funcname)
		: nullptr;
	LLVMValueRef v_str_inl12_fn = (inline_str_target_count > 0)
		? build_inline_stringref_store_helper(mod, lc, str_fn_ty, v_str_fn, funcname)
		: nullptr;

	l_param_add_enum_attr(v_func, 1, "noalias", 7);
	l_param_add_enum_attr(v_func, 2, "noalias", 7);

	LLVMBasicBlockRef b_entry = LLVMAppendBasicBlockInContext(lc, v_func, "entry");
	LLVMBasicBlockRef b_out = LLVMAppendBasicBlockInContext(lc, v_func, "out");
	LLVMPositionBuilderAtEnd(b, b_entry);

	LLVMValueRef v_offp = LLVMBuildAlloca(b, type_sizet, "offp");
	LLVMBuildStore(b, l_sizet_const(type_sizet, 0), v_offp);
	LLVMValueRef v_infomask1 = l_load_struct_gep(b, type_heap_tuple_header, v_tuphdr, 3, "infomask1");
	LLVMValueRef v_infomask2 = l_load_struct_gep(b, type_heap_tuple_header, v_tuphdr, 2, "infomask2");
	LLVMValueRef v_bits = LLVMBuildBitCast(b, l_struct_gep(b, type_heap_tuple_header, v_tuphdr, 5, ""), l_ptr(type_i8), "t_bits");
	LLVMValueRef v_hasnulls = LLVMBuildICmp(b, LLVMIntNE,
											LLVMBuildAnd(b, LLVMConstInt(type_i16, layout->heap_hasnull_mask, 0), v_infomask1, ""),
											LLVMConstInt(type_i16, 0, 0), "hasnulls");
	LLVMValueRef v_maxatt = LLVMBuildAnd(b, LLVMConstInt(type_i16, layout->heap_natts_mask, 0), v_infomask2, "maxatt");
	LLVMValueRef v_hoff = LLVMBuildZExt(b, l_load_struct_gep(b, type_heap_tuple_header, v_tuphdr, 4, ""), type_i32, "t_hoff");
	LLVMValueRef v_tupdata_base = l_gep(b, type_i8, LLVMBuildBitCast(b, v_tuphdr, l_ptr(type_i8), ""), &v_hoff, 1, "tupdata_base");

	if (req->last_att_index < 0)
	{
		LLVMBuildBr(b, b_out);
	}
	else
	{
		int bpchar_block_id = 0;
		std::vector<LLVMBasicBlockRef> attcheck(req->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attstart(req->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attnonnull(req->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attnull(req->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attalign(req->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attstore(req->last_att_index + 1);
		std::vector<LLVMBasicBlockRef> attunavail(req->last_att_index + 1);

		for (int32_t att_index = 0; att_index <= req->last_att_index; att_index++)
		{
			attcheck[att_index] = l_bb_append_v(v_func, "att.%d.check", att_index);
			attstart[att_index] = l_bb_append_v(v_func, "att.%d.start", att_index);
			attnonnull[att_index] = l_bb_append_v(v_func, "att.%d.nonnull", att_index);
			attnull[att_index] = l_bb_append_v(v_func, "att.%d.null", att_index);
			attalign[att_index] = l_bb_append_v(v_func, "att.%d.align", att_index);
			attstore[att_index] = l_bb_append_v(v_func, "att.%d.store", att_index);
			attunavail[att_index] = l_bb_append_v(v_func, "att.%d.unavail", att_index);
		}

		auto store_target_null = [&](const YaapJitTargetMeta &target) {
			LLVMValueRef v_dst_idx = LLVMConstInt(type_i32, target.dst_col, 0);
			LLVMValueRef v_vm_ptr_ptr = LLVMBuildGEP2(b, l_ptr(type_i8), v_col_validity, &v_dst_idx, 1, "");
			LLVMValueRef v_vm_ptr = LLVMBuildLoad2(b, l_ptr(type_i8), v_vm_ptr_ptr, "");
			l_mark_invariant_load(lc, v_vm_ptr);

			LLVMValueRef v_word_idx = LLVMBuildLShr(b, v_row_idx, LLVMConstInt(type_i32, 6, 0), "");
			LLVMValueRef v_bit_idx32 = LLVMBuildAnd(b, v_row_idx, LLVMConstInt(type_i32, 63, 0), "");
			LLVMValueRef v_bit_idx64 = LLVMBuildZExt(b, v_bit_idx32, type_i64, "");
			LLVMValueRef v_bit_mask = LLVMBuildShl(b, LLVMConstInt(type_i64, 1, 0), v_bit_idx64, "");
			LLVMValueRef v_clear_mask = LLVMBuildNot(b, v_bit_mask, "");

			LLVMValueRef v_words_ptr = LLVMBuildBitCast(b, v_vm_ptr, l_ptr(type_i64), "");
			LLVMValueRef v_word_ptr = LLVMBuildGEP2(b, type_i64, v_words_ptr, &v_word_idx, 1, "");
			LLVMValueRef v_old_word = LLVMBuildLoad2(b, type_i64, v_word_ptr, "");
			LLVMValueRef v_new_word = LLVMBuildAnd(b, v_old_word, v_clear_mask, "");
			LLVMBuildStore(b, v_new_word, v_word_ptr);

			LLVMValueRef v_all_valid_off = LLVMConstInt(type_i32, layout->validity_all_valid_offset, 0);
			LLVMValueRef v_all_valid_ptr = LLVMBuildGEP2(b, type_i8, v_vm_ptr, &v_all_valid_off, 1, "");
			LLVMBuildStore(b, LLVMConstInt(type_i8, 0, 0), v_all_valid_ptr);
		};

		auto store_target_notnull = [&](const YaapJitTargetMeta &target, LLVMValueRef v_attdatap) {
			LLVMValueRef v_dst_idx = LLVMConstInt(type_i32, target.dst_col, 0);
			LLVMValueRef v_data_ptr_ptr = LLVMBuildGEP2(b, l_ptr(type_i8), v_col_data, &v_dst_idx, 1, "");
			LLVMValueRef v_data_array = LLVMBuildLoad2(b, l_ptr(type_i8), v_data_ptr_ptr, "");
			l_mark_invariant_load(lc, v_data_array);

			switch (static_cast<YaapJitDecodeKind>(target.decode_kind))
			{
				case YAAP_JIT_DECODE_BOOL1:
				{
					LLVMValueRef v_val8 = LLVMBuildLoad2(b, type_i8, v_attdatap, "val_bool8");
					LLVMValueRef v_nz = LLVMBuildICmp(b, LLVMIntNE, v_val8, LLVMConstInt(type_i8, 0, 0), "val_bool_nz");
					LLVMValueRef v_val = LLVMBuildZExt(b, v_nz, type_i8, "val_bool_u8");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i8, v_data_array, &v_row_idx, 1, "dest_bool");
					LLVMBuildStore(b, v_val, v_dest);
					break;
				}
				case YAAP_JIT_DECODE_CHAR1:
				{
					LLVMValueRef v_val8 = LLVMBuildLoad2(b, type_i8, v_attdatap, "val_char8");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i8, v_data_array, &v_row_idx, 1, "dest_char");
					LLVMBuildStore(b, v_val8, v_dest);
					break;
				}
				case YAAP_JIT_DECODE_INT16:
				{
					LLVMValueRef v_val16 = LLVMBuildLoad2(b, type_i16, LLVMBuildBitCast(b, v_attdatap, l_ptr(type_i16), ""), "val_i16");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i16, LLVMBuildBitCast(b, v_data_array, l_ptr(type_i16), ""), &v_row_idx, 1, "dest_i16");
					LLVMBuildStore(b, v_val16, v_dest);
					break;
				}
				case YAAP_JIT_DECODE_INT32:
				case YAAP_JIT_DECODE_DATE32:
				case YAAP_JIT_DECODE_UINT32:
				{
					LLVMValueRef v_val = LLVMBuildLoad2(b, type_i32, LLVMBuildBitCast(b, v_attdatap, l_ptr(type_i32), ""), "val_i32");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i32, LLVMBuildBitCast(b, v_data_array, l_ptr(type_i32), ""), &v_row_idx, 1, "dest_i32");
					LLVMBuildStore(b, v_val, v_dest);
					break;
				}
				case YAAP_JIT_DECODE_INT64:
				{
					LLVMValueRef v_val = LLVMBuildLoad2(b, type_i64, LLVMBuildBitCast(b, v_attdatap, l_ptr(type_i64), ""), "val_i64");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i64, LLVMBuildBitCast(b, v_data_array, l_ptr(type_i64), ""), &v_row_idx, 1, "dest_i64");
					LLVMBuildStore(b, v_val, v_dest);
					break;
				}
				case YAAP_JIT_DECODE_FLOAT4:
				{
					LLVMValueRef v_val32 = LLVMBuildLoad2(b, type_f32, LLVMBuildBitCast(b, v_attdatap, l_ptr(type_f32), ""), "val_f32");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_f32, LLVMBuildBitCast(b, v_data_array, l_ptr(type_f32), ""), &v_row_idx, 1, "dest_f32");
					LLVMBuildStore(b, v_val32, v_dest);
					break;
				}
				case YAAP_JIT_DECODE_FLOAT8:
				{
					LLVMValueRef v_val = LLVMBuildLoad2(b, type_f64, LLVMBuildBitCast(b, v_attdatap, l_ptr(type_f64), ""), "val_f64");
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_f64, LLVMBuildBitCast(b, v_data_array, l_ptr(type_f64), ""), &v_row_idx, 1, "dest_f64");
					LLVMBuildStore(b, v_val, v_dest);
					break;
				}
				case YAAP_JIT_DECODE_BPCHAR1:
				{
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i8, v_data_array, &v_row_idx, 1, "dest_bpchar1");
					if (!layout->big_endian)
					{
						const int bid = bpchar_block_id++;
						LLVMBasicBlockRef bb_fast = l_bb_append_v(v_func, "bpchar1.%d.fast", bid);
						LLVMBasicBlockRef bb_hasbyte = l_bb_append_v(v_func, "bpchar1.%d.hasbyte", bid);
						LLVMBasicBlockRef bb_empty = l_bb_append_v(v_func, "bpchar1.%d.empty", bid);
						LLVMBasicBlockRef bb_slow = l_bb_append_v(v_func, "bpchar1.%d.slow", bid);
						LLVMBasicBlockRef bb_merge = l_bb_append_v(v_func, "bpchar1.%d.merge", bid);

						LLVMValueRef v_hdr = LLVMBuildLoad2(b, type_i8, v_attdatap, "bpchar_hdr");
						LLVMValueRef v_is_1b = LLVMBuildAnd(b,
							LLVMBuildICmp(b, LLVMIntEQ, LLVMBuildAnd(b, v_hdr, LLVMConstInt(type_i8, 0x01, 0), ""), LLVMConstInt(type_i8, 0x01, 0), ""),
							LLVMBuildICmp(b, LLVMIntNE, v_hdr, LLVMConstInt(type_i8, 0x01, 0), ""),
							"bpchar_is_short1b");
						LLVMBuildCondBr(b, v_is_1b, bb_fast, bb_slow);

						LLVMPositionBuilderAtEnd(b, bb_fast);
						LLVMValueRef v_len = LLVMBuildAnd(b,
							LLVMBuildLShr(b, v_hdr, LLVMConstInt(type_i8, 1, 0), ""),
							LLVMConstInt(type_i8, 0x7F, 0), "bpchar_len");
						LLVMValueRef v_ge2 = LLVMBuildICmp(b, LLVMIntUGE, v_len, LLVMConstInt(type_i8, 2, 0), "bpchar_ge2");
						LLVMBuildCondBr(b, v_ge2, bb_hasbyte, bb_empty);

						LLVMPositionBuilderAtEnd(b, bb_hasbyte);
						LLVMValueRef off1 = LLVMConstInt(type_i32, 1, 0);
						LLVMValueRef v_ch_ptr = LLVMBuildGEP2(b, type_i8, v_attdatap, &off1, 1, "bpchar_chp");
						LLVMValueRef v_ch_i8 = LLVMBuildLoad2(b, type_i8, v_ch_ptr, "bpchar_ch8");
						LLVMBuildStore(b, v_ch_i8, v_dest);
						LLVMBuildBr(b, bb_merge);

						LLVMPositionBuilderAtEnd(b, bb_empty);
						LLVMBuildStore(b, LLVMConstInt(type_i8, static_cast<uint8_t>(' '), 0), v_dest);
						LLVMBuildBr(b, bb_merge);

						LLVMPositionBuilderAtEnd(b, bb_slow);
						LLVMValueRef args[] = {v_attdatap, v_dest};
						l_call(b, bpchar1_fn_ty, v_bpchar1_fn, args, 2, "");
						LLVMBuildBr(b, bb_merge);

						LLVMPositionBuilderAtEnd(b, bb_merge);
					}
					else
					{
						LLVMValueRef args[] = {v_attdatap, v_dest};
						l_call(b, bpchar1_fn_ty, v_bpchar1_fn, args, 2, "");
					}
					break;
				}
				case YAAP_JIT_DECODE_NUMERIC:
				{
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_i64, LLVMBuildBitCast(b, v_data_array, l_ptr(type_i64), ""), &v_row_idx, 1, "dest_num");
					LLVMValueRef v_owner_chunk_i8 = LLVMBuildBitCast(b, v_owner_chunk, l_ptr(type_i8), "");
					LLVMValueRef v_chunk_slot = LLVMConstInt(type_i16, target.chunk_slot, 0);
					if (v_num_fast_s2_fn != nullptr &&
						target.numeric_scale == layout->fast_numeric_scale &&
						target.numeric_prec > 0 && target.numeric_prec <= 18)
					{
						LLVMValueRef args[] = {v_attdatap, v_dest, v_owner_chunk_i8, v_chunk_slot};
						LLVMValueRef v_call = l_call(b, num_fn_ty, v_num_fast_s2_fn, args, 4, "");
						if (numeric_fast_target_count <= 1)
						{
							l_func_alwaysinline(v_num_fast_s2_fn);
							l_callsite_alwaysinline(v_call);
						}
					}
					else
					{
						LLVMValueRef args[] = {
							v_attdatap, v_dest,
							LLVMConstInt(type_i32, static_cast<uint64_t>(target.numeric_prec), 1),
							LLVMConstInt(type_i32, static_cast<uint64_t>(target.numeric_scale), 1),
							v_owner_chunk_i8, v_chunk_slot
						};
						l_call(b, num64_scaled_fn_ty, v_num64_scaled_fn, args, 6, "");
					}
					break;
				}
				case YAAP_JIT_DECODE_NUMERIC128:
				{
					LLVMTypeRef type_arr16 = LLVMArrayType(type_i8, 16);
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_arr16, LLVMBuildBitCast(b, v_data_array, l_ptr(type_arr16), ""), &v_row_idx, 1, "dest_num128");
					LLVMValueRef v_dest_i8 = LLVMBuildBitCast(b, v_dest, l_ptr(type_i8), "");
					LLVMValueRef v_owner_chunk_i8 = LLVMBuildBitCast(b, v_owner_chunk, l_ptr(type_i8), "");
					LLVMValueRef v_chunk_slot = LLVMConstInt(type_i16, target.chunk_slot, 0);
					LLVMValueRef args[] = {
						v_attdatap, v_dest_i8,
						LLVMConstInt(type_i32, static_cast<uint64_t>(target.numeric_scale), 1),
						v_owner_chunk_i8, v_chunk_slot
					};
					l_call(b, num128_scaled_fn_ty, v_num128_scaled_fn, args, 5, "");
					break;
				}
				case YAAP_JIT_DECODE_STRING_REF:
				case YAAP_JIT_DECODE_VARLENA_RAW:
				case YAAP_JIT_DECODE_NAME:
				{
					LLVMTypeRef type_arr16 = LLVMArrayType(type_i8, 16);
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_arr16, LLVMBuildBitCast(b, v_data_array, l_ptr(type_arr16), ""), &v_row_idx, 1, "dest_str");
					LLVMValueRef v_dest_i8 = LLVMBuildBitCast(b, v_dest, l_ptr(type_i8), "");
					LLVMValueRef v_owner_chunk_i8 = LLVMBuildBitCast(b, v_owner_chunk, l_ptr(type_i8), "");
					LLVMValueRef args[] = {v_attdatap, v_dest_i8, v_owner_chunk_i8};
					if (target.decode_kind != YAAP_JIT_DECODE_NAME && v_str_inl12_fn != nullptr)
					{
						LLVMValueRef v_call = l_call(b, str_fn_ty, v_str_inl12_fn, args, 3, "");
						if (inline_str_target_count <= 2)
						{
							l_func_alwaysinline(v_str_inl12_fn);
							l_callsite_alwaysinline(v_call);
						}
					}
					else
					{
						l_call(b, str_fn_ty, target.decode_kind == YAAP_JIT_DECODE_NAME ? v_name_fn : v_str_fn, args, 3, "");
					}
					break;
				}
				case YAAP_JIT_DECODE_FIXED_BYTES:
				{
					const YaapJitAttMeta &att_meta = req->atts[target.att_index];
					uint32_t flen = target.fixed_byte_len > 0
						? static_cast<uint32_t>(target.fixed_byte_len)
						: (att_meta.attlen > 0 ? static_cast<uint32_t>(att_meta.attlen) : 0u);
					LLVMTypeRef type_arr16 = LLVMArrayType(type_i8, 16);
					LLVMValueRef v_dest = LLVMBuildGEP2(b, type_arr16, LLVMBuildBitCast(b, v_data_array, l_ptr(type_arr16), ""), &v_row_idx, 1, "dest_fixed");
					LLVMValueRef v_dest_i8 = LLVMBuildBitCast(b, v_dest, l_ptr(type_i8), "");
					LLVMValueRef v_owner_chunk_i8 = LLVMBuildBitCast(b, v_owner_chunk, l_ptr(type_i8), "");
					LLVMValueRef v_flen = LLVMConstInt(type_i32, flen, 0);
					LLVMValueRef args[] = {v_attdatap, v_dest_i8, v_owner_chunk_i8, v_flen};
					l_call(b, fixed_fn_ty, v_fixed_fn, args, 4, "");
					break;
				}
			}
		};

		LLVMBuildBr(b, attcheck[0]);

		int32_t target_idx = 0;
		for (int32_t att_index = 0; att_index <= req->last_att_index; att_index++)
		{
			const YaapJitAttMeta &att = req->atts[att_index];
			LLVMBasicBlockRef b_next = (att_index == req->last_att_index) ? b_out : attcheck[att_index + 1];
			int32_t current_target_idx = target_idx;
			int32_t target_end_idx = current_target_idx;
			while (target_end_idx < req->ntargets && req->targets[target_end_idx].att_index == att_index)
				target_end_idx++;

			LLVMPositionBuilderAtEnd(b, attcheck[att_index]);
			LLVMBuildCondBr(b,
							LLVMBuildICmp(b, LLVMIntULE, v_maxatt, LLVMConstInt(type_i16, att_index, 0), ""),
							attunavail[att_index], attstart[att_index]);

			LLVMPositionBuilderAtEnd(b, attstart[att_index]);
			if (att.nullable != 0)
			{
				LLVMValueRef v_nullbyteno = LLVMConstInt(type_i32, att_index >> 3, 0);
				LLVMValueRef v_nullbytemask = LLVMConstInt(type_i8, 1 << (att_index & 0x07), 0);
				LLVMValueRef v_nullbyte = l_load_gep1(b, type_i8, v_bits, v_nullbyteno, "attnullbyte");
				LLVMValueRef v_nullbit = LLVMBuildICmp(b, LLVMIntEQ,
													   LLVMBuildAnd(b, v_nullbyte, v_nullbytemask, ""),
													   LLVMConstInt(type_i8, 0, 0), "attisnull");
				LLVMValueRef v_attisnull = LLVMBuildAnd(b, v_hasnulls, v_nullbit, "");
				LLVMBuildCondBr(b, v_attisnull, attnull[att_index], attnonnull[att_index]);
			}
			else
			{
				LLVMBuildBr(b, attnonnull[att_index]);
			}

			LLVMPositionBuilderAtEnd(b, attnull[att_index]);
			for (int32_t i = current_target_idx; i < target_end_idx; i++)
				store_target_null(req->targets[i]);
			LLVMBuildBr(b, b_next);

			LLVMPositionBuilderAtEnd(b, attnonnull[att_index]);
			if (att.attalignby > 1)
			{
				if (att.attlen == -1)
				{
					LLVMValueRef v_off = LLVMBuildLoad2(b, type_sizet, v_offp, "off");
					LLVMValueRef v_possible_padbyte = l_load_gep1(b, type_i8, v_tupdata_base, v_off, "padbyte");
					LLVMValueRef v_ispad = LLVMBuildICmp(b, LLVMIntEQ, v_possible_padbyte, LLVMConstInt(type_i8, 0, 0), "ispadbyte");
					LLVMBuildCondBr(b, v_ispad, attalign[att_index], attstore[att_index]);
				}
				else
				{
					LLVMBuildBr(b, attalign[att_index]);
				}
			}
			else
			{
				LLVMBuildBr(b, attstore[att_index]);
			}

			LLVMPositionBuilderAtEnd(b, attalign[att_index]);
			{
				size_t align_bytes = att.attalignby;
				LLVMValueRef v_off = LLVMBuildLoad2(b, type_sizet, v_offp, "off");
				LLVMValueRef v_aligned_off = LLVMBuildAnd(b,
					LLVMBuildAdd(b, v_off, l_sizet_const(type_sizet, align_bytes - 1), ""),
					l_sizet_const(type_sizet, ~(align_bytes - 1)), "aligned_off");
				LLVMBuildStore(b, v_aligned_off, v_offp);
			}
			LLVMBuildBr(b, attstore[att_index]);

			LLVMPositionBuilderAtEnd(b, attstore[att_index]);
			{
				LLVMValueRef v_off = LLVMBuildLoad2(b, type_sizet, v_offp, "off");
				LLVMValueRef v_attdatap = LLVMBuildGEP2(b, type_i8, v_tupdata_base, &v_off, 1, "attdatap");

				for (int32_t i = current_target_idx; i < target_end_idx; i++)
					store_target_notnull(req->targets[i], v_attdatap);

				if (att_index < req->last_att_index)
				{
					LLVMValueRef v_new_off;
					if (att.attlen > 0)
					{
						v_new_off = LLVMBuildAdd(b, v_off, l_sizet_const(type_sizet, static_cast<size_t>(att.attlen)), "next_off");
						LLVMBuildStore(b, v_new_off, v_offp);
					}
					else if (!layout->big_endian)
					{
						LLVMBasicBlockRef bb_short = l_bb_append_v(v_func, "att.%d.varshort", att_index);
						LLVMBasicBlockRef bb_check4b = l_bb_append_v(v_func, "att.%d.var4bchk", att_index);
						LLVMBasicBlockRef bb_4b = l_bb_append_v(v_func, "att.%d.var4b", att_index);
						LLVMBasicBlockRef bb_long = l_bb_append_v(v_func, "att.%d.varlong", att_index);
						LLVMBasicBlockRef bb_merge = l_bb_append_v(v_func, "att.%d.varmerge", att_index);

						LLVMValueRef v_byte0 = LLVMBuildLoad2(b, type_i8, v_attdatap, "varhdr_byte0");
						LLVMValueRef v_low_bit1 = LLVMBuildICmp(
							b, LLVMIntEQ,
							LLVMBuildAnd(b, v_byte0, LLVMConstInt(type_i8, 0x01, 0), ""),
							LLVMConstInt(type_i8, 0x01, 0), "is_1b_tag");
						LLVMValueRef v_not_1b_e = LLVMBuildICmp(b, LLVMIntNE, v_byte0, LLVMConstInt(type_i8, 0x01, 0), "not_1b_e");
						LLVMBuildCondBr(b, LLVMBuildAnd(b, v_low_bit1, v_not_1b_e, ""), bb_short, bb_check4b);

						LLVMPositionBuilderAtEnd(b, bb_short);
						LLVMValueRef v_short_len = LLVMBuildAnd(
							b, LLVMBuildLShr(b, v_byte0, LLVMConstInt(type_i8, 1, 0), ""),
							LLVMConstInt(type_i8, 0x7F, 0), "short_len");
						LLVMValueRef v_short_incby = LLVMBuildZExt(b, v_short_len, type_sizet, "short_incby");
						LLVMBuildBr(b, bb_merge);

						LLVMPositionBuilderAtEnd(b, bb_check4b);
						LLVMBuildCondBr(b, v_low_bit1, bb_long, bb_4b);

						LLVMPositionBuilderAtEnd(b, bb_4b);
						LLVMValueRef v_hdr32 = LLVMBuildLoad2(b, type_i32, LLVMBuildBitCast(b, v_attdatap, l_ptr(type_i32), ""), "hdr32");
						LLVMSetAlignment(v_hdr32, 1);
						LLVMValueRef v_4b_incby = LLVMBuildZExt(
							b, LLVMBuildLShr(b, v_hdr32, LLVMConstInt(type_i32, 2, 0), ""), type_sizet, "incby_4b");
						LLVMBuildBr(b, bb_merge);

						LLVMPositionBuilderAtEnd(b, bb_long);
						LLVMValueRef v_long_incby = l_call(b, varsize_any_ty, v_varsize_any_fn, &v_attdatap, 1, "varsize_any");
						LLVMBuildBr(b, bb_merge);

						LLVMPositionBuilderAtEnd(b, bb_merge);
						LLVMValueRef v_incby_phi = LLVMBuildPhi(b, type_sizet, "incby_phi");
						LLVMValueRef incby_vals[3] = { v_short_incby, v_4b_incby, v_long_incby };
						LLVMBasicBlockRef incby_bbs[3] = { bb_short, bb_4b, bb_long };
						LLVMAddIncoming(v_incby_phi, incby_vals, incby_bbs, 3);
						v_new_off = LLVMBuildAdd(b, v_off, v_incby_phi, "next_off");
						LLVMBuildStore(b, v_new_off, v_offp);
					}
					else
					{
						LLVMBasicBlockRef bb_short = l_bb_append_v(v_func, "att.%d.varshort", att_index);
						LLVMBasicBlockRef bb_long = l_bb_append_v(v_func, "att.%d.varlong", att_index);
						LLVMBasicBlockRef bb_merge = l_bb_append_v(v_func, "att.%d.varmerge", att_index);

						LLVMValueRef v_byte0 = LLVMBuildLoad2(b, type_i8, v_attdatap, "varhdr_byte0");
						LLVMValueRef v_has_1b_tag = LLVMBuildICmp(b, LLVMIntEQ,
																  LLVMBuildAnd(b, v_byte0, LLVMConstInt(type_i8, 0x80, 0), ""),
																  LLVMConstInt(type_i8, 0x80, 0), "is_1b_hdr");
						LLVMValueRef v_not_1b_e = LLVMBuildICmp(b, LLVMIntNE, v_byte0, LLVMConstInt(type_i8, 0x80, 0), "not_1b_e");
						LLVMValueRef v_is_short = LLVMBuildAnd(b, v_has_1b_tag, v_not_1b_e, "is_short_1b");
						LLVMBuildCondBr(b, v_is_short, bb_short, bb_long);

						LLVMPositionBuilderAtEnd(b, bb_short);
						LLVMValueRef v_short_len = LLVMBuildAnd(b, v_byte0,
							LLVMConstInt(type_i8, 0x7F, 0), "short_len");
						LLVMValueRef v_short_incby = LLVMBuildZExt(b, v_short_len, type_sizet, "short_incby");
						LLVMBuildBr(b, bb_merge);

						LLVMPositionBuilderAtEnd(b, bb_long);
						LLVMValueRef v_long_incby = l_call(b, varsize_any_ty, v_varsize_any_fn, &v_attdatap, 1, "varsize_any");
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
			}
			LLVMBuildBr(b, b_next);

			LLVMPositionBuilderAtEnd(b, attunavail[att_index]);
			for (int32_t i = current_target_idx; i < req->ntargets; i++)
				store_target_null(req->targets[i]);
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
compile_deform_batch_wrapper(LLVMModuleRef mod,
							 LLVMTypeRef type_heap_tuple_header,
							 LLVMValueRef v_scalar_fn,
							 const char *batch_funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);
	LLVMTypeRef type_i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef type_i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef type_hdr_ptr = l_ptr(type_heap_tuple_header);

	LLVMTypeRef scalar_param_types[5] = {
		type_hdr_ptr,
		l_ptr(l_ptr(type_i8)),
		l_ptr(l_ptr(type_i8)),
		type_i32,
		l_ptr(type_i8)
	};
	LLVMTypeRef scalar_sig = LLVMFunctionType(LLVMVoidTypeInContext(lc), scalar_param_types, 5, 0);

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
	l_param_add_enum_attr(v_func, 0, "noalias", 7);
	l_param_add_enum_attr(v_func, 2, "noalias", 7);
	l_param_add_enum_attr(v_func, 3, "noalias", 7);
	LLVMValueRef v_tuphdrs = LLVMGetParam(v_func, 0);
	LLVMValueRef v_n = LLVMGetParam(v_func, 1);
	LLVMValueRef v_col_data = LLVMGetParam(v_func, 2);
	LLVMValueRef v_col_validity = LLVMGetParam(v_func, 3);
	LLVMValueRef v_base_row_idx = LLVMGetParam(v_func, 4);
	LLVMValueRef v_owner_chunk = LLVMGetParam(v_func, 5);

	LLVMTypeRef pf_pt[4] = {l_ptr(type_i8), type_i32, type_i32, type_i32};
	LLVMTypeRef pf_ty = LLVMFunctionType(LLVMVoidTypeInContext(lc), pf_pt, 4, 0);
	LLVMValueRef fn_prefetch = LLVMGetNamedFunction(mod, "llvm.prefetch.p0");
	if (fn_prefetch == nullptr)
		fn_prefetch = LLVMAddFunction(mod, "llvm.prefetch.p0", pf_ty);

	LLVMBasicBlockRef b_entry = LLVMAppendBasicBlockInContext(lc, v_func, "entry");
	LLVMBasicBlockRef b_cond = LLVMAppendBasicBlockInContext(lc, v_func, "loop.cond");
	LLVMBasicBlockRef b_body = LLVMAppendBasicBlockInContext(lc, v_func, "loop.body");
	LLVMBasicBlockRef b_pf = LLVMAppendBasicBlockInContext(lc, v_func, "loop.pf");
	LLVMBasicBlockRef b_call = LLVMAppendBasicBlockInContext(lc, v_func, "loop.call");
	LLVMBasicBlockRef b_out = LLVMAppendBasicBlockInContext(lc, v_func, "out");

	LLVMPositionBuilderAtEnd(b, b_entry);
	LLVMValueRef v_idx_p = LLVMBuildAlloca(b, type_i32, "idx_p");
	LLVMBuildStore(b, LLVMConstInt(type_i32, 0, 0), v_idx_p);
	LLVMBuildBr(b, b_cond);

	LLVMPositionBuilderAtEnd(b, b_cond);
	LLVMValueRef v_idx = LLVMBuildLoad2(b, type_i32, v_idx_p, "idx");
	LLVMValueRef v_more = LLVMBuildICmp(b, LLVMIntULT, v_idx, v_n, "more");
	LLVMBuildCondBr(b, v_more, b_body, b_out);

	LLVMPositionBuilderAtEnd(b, b_body);
	LLVMValueRef v_pf_idx = LLVMBuildAdd(b, v_idx, LLVMConstInt(type_i32, 4, 0), "pf_idx");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_pf_idx, v_n, ""), b_pf, b_call);

	LLVMPositionBuilderAtEnd(b, b_pf);
	{
		LLVMValueRef v_pf_hdr = LLVMBuildLoad2(b, type_hdr_ptr, LLVMBuildGEP2(b, type_hdr_ptr, v_tuphdrs, &v_pf_idx, 1, ""), "");
		LLVMValueRef pf_args[4] = {
			LLVMBuildBitCast(b, v_pf_hdr, l_ptr(type_i8), ""),
			LLVMConstInt(type_i32, 0, 0),
			LLVMConstInt(type_i32, 3, 0),
			LLVMConstInt(type_i32, 1, 0)
		};
		LLVMBuildCall2(b, pf_ty, fn_prefetch, pf_args, 4, "");
		LLVMBuildBr(b, b_call);
	}

	LLVMPositionBuilderAtEnd(b, b_call);
	LLVMValueRef v_hdr_ptr = LLVMBuildGEP2(b, type_hdr_ptr, v_tuphdrs, &v_idx, 1, "hdr_ptr");
	LLVMValueRef v_tuphdr = LLVMBuildLoad2(b, type_hdr_ptr, v_hdr_ptr, "tuphdr");
	l_mark_invariant_load(lc, v_tuphdr);
	LLVMValueRef v_row_idx = LLVMBuildAdd(b, v_base_row_idx, v_idx, "row_idx");
	LLVMValueRef args[5] = {v_tuphdr, v_col_data, v_col_validity, v_row_idx, v_owner_chunk};
	LLVMValueRef v_call = l_call(b, scalar_sig, v_scalar_fn, args, 5, "");
	l_callsite_alwaysinline(v_call);
	LLVMValueRef v_next_idx = LLVMBuildAdd(b, v_idx, LLVMConstInt(type_i32, 1, 0), "idx_next");
	LLVMBuildStore(b, v_next_idx, v_idx_p);
	LLVMBuildBr(b, b_cond);

	LLVMPositionBuilderAtEnd(b, b_out);
	LLVMBuildRetVoid(b);
	LLVMDisposeBuilder(b);
	return v_func;
}

static bool
yaap_llvmjit_probe_available(char *err_buf, size_t err_buf_len)
{
	std::lock_guard<std::mutex> lock(g_engine_mu);
	std::string llvm_err;
	if (!ensure_singleton_engine_locked(nullptr, &llvm_err))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}
	return true;
}

static void
yaap_llvmjit_release_context(void *raw_ctx)
{
	auto *handle = static_cast<YaapOrcModuleHandle *>(raw_ctx);
	if (handle == nullptr)
		return;
	SharedOrcModuleEntry *entry = handle->entry;
	handle->entry = nullptr;
	delete handle;
	if (entry == nullptr)
		return;

	std::lock_guard<std::mutex> lock(g_engine_mu);
	if (entry->refcount > 0)
		--entry->refcount;
	if (entry->refcount > 0)
		return;

	auto it = std::find(g_engine.active_modules.begin(),
						g_engine.active_modules.end(),
						entry);
	if (it != g_engine.active_modules.end())
		g_engine.active_modules.erase(it);

	if (entry->rt != nullptr)
	{
		if (g_engine.initialized &&
			g_engine.lljit != nullptr &&
			entry->generation == g_engine.generation)
		{
			LLVMErrorRef err = LLVMOrcResourceTrackerRemove(entry->rt);
			if (err != nullptr)
				LLVMConsumeError(err);
			if (g_engine.live_tracked_modules > 0)
				--g_engine.live_tracked_modules;
			++g_engine.evicted_modules;
		}
		LLVMOrcReleaseResourceTracker(entry->rt);
		entry->rt = nullptr;
	}
	delete entry;
}

static void
yaap_llvmjit_shutdown()
{
	std::lock_guard<std::mutex> lock(g_engine_mu);
	for (SharedOrcModuleEntry *entry : g_engine.active_modules)
	{
		if (entry != nullptr && entry->rt != nullptr)
		{
			LLVMOrcReleaseResourceTracker(entry->rt);
			entry->rt = nullptr;
		}
	}
	g_engine.active_modules.clear();
	if (g_engine.pass_tm_fast != nullptr)
	{
		LLVMDisposeTargetMachine(g_engine.pass_tm_fast);
		g_engine.pass_tm_fast = nullptr;
	}
	if (g_engine.pass_tm_o1 != nullptr)
	{
		LLVMDisposeTargetMachine(g_engine.pass_tm_o1);
		g_engine.pass_tm_o1 = nullptr;
	}
	if (g_engine.pass_tm_default != nullptr)
	{
		LLVMDisposeTargetMachine(g_engine.pass_tm_default);
		g_engine.pass_tm_default = nullptr;
	}
	if (g_engine.pass_tm_aggressive != nullptr)
	{
		LLVMDisposeTargetMachine(g_engine.pass_tm_aggressive);
		g_engine.pass_tm_aggressive = nullptr;
	}
	if (g_engine.lljit != nullptr)
	{
		LLVMErrorRef err = LLVMOrcDisposeLLJIT(g_engine.lljit);
		if (err != nullptr)
			LLVMConsumeError(err);
		g_engine.lljit = nullptr;
	}
	g_engine.target = nullptr;
	g_engine.initialized = false;
	g_engine.live_tracked_modules = 0;
	++g_engine.generation;
}

static void
yaap_llvmjit_get_engine_stats(YaapJitEngineStats *out_stats)
{
	if (out_stats == nullptr)
		return;
	std::lock_guard<std::mutex> lock(g_engine_mu);
	out_stats->lljit_init_count = g_engine.lljit_init_count;
	out_stats->total_modules_compiled = g_engine.total_modules_compiled;
	out_stats->live_tracked_modules = g_engine.live_tracked_modules;
	out_stats->evicted_modules = g_engine.evicted_modules;
	out_stats->object_cache_hits = g_engine.object_cache_hits;
	out_stats->object_cache_stores = g_engine.object_cache_stores;
}

static void
yaap_llvmjit_set_object_cache_callbacks(const YaapJitObjCacheCallbacks *cbs)
{
	std::lock_guard<std::mutex> lock(g_engine_mu);
	if (cbs == nullptr)
		std::memset(&g_obj_cache_cbs, 0, sizeof(g_obj_cache_cbs));
	else
		g_obj_cache_cbs = *cbs;
}

static std::vector<uint8_t>
build_canonical_deform_key_locked(const YaapJitCompileRequest *req, uint64_t *out_hash)
{
	const size_t req_bytes = yaap_jit_serialize_deform_request(req, nullptr, 0);
	const size_t env_bytes =
		g_engine.triple.size() + 1u + g_engine.cpu.size() + 1u + g_engine.features.size() + 1u;
	std::vector<uint8_t> key(req_bytes + env_bytes, 0);
	if (req_bytes > 0)
		(void) yaap_jit_serialize_deform_request(req, key.data(), req_bytes);
	size_t pos = req_bytes;
	if (!g_engine.triple.empty())
	{
		std::memcpy(key.data() + pos, g_engine.triple.data(), g_engine.triple.size());
		pos += g_engine.triple.size();
	}
	key[pos++] = 0;
	if (!g_engine.cpu.empty())
	{
		std::memcpy(key.data() + pos, g_engine.cpu.data(), g_engine.cpu.size());
		pos += g_engine.cpu.size();
	}
	key[pos++] = 0;
	if (!g_engine.features.empty())
	{
		std::memcpy(key.data() + pos, g_engine.features.data(), g_engine.features.size());
		pos += g_engine.features.size();
	}
	key[pos++] = 0;
	if (out_hash != nullptr)
		*out_hash = yaap_jit_hash_bytes_seeded(key.data(), key.size(), 0x594141504A495433ULL);
	return key;
}

static bool
validate_deform_request_and_helpers(const YaapJitCompileRequest *req, std::string *out_err)
{
	const YaapJitRuntimeHelpers *h = req->helpers;
	if (h->store_numeric64_fast == nullptr ||
		h->store_numeric64_scaled == nullptr ||
		h->store_numeric128_scaled == nullptr ||
		h->store_stringref_owned == nullptr ||
		h->store_nameref_owned == nullptr ||
		h->store_fixed_bytes == nullptr ||
		h->store_bpchar1_uint8 == nullptr ||
		h->varsize_any == nullptr)
	{
		if (out_err != nullptr)
			*out_err = "JIT runtime helper table contains null function pointer";
		return false;
	}
	if (req->ntargets <= 0 || req->targets == nullptr)
	{
		if (out_err != nullptr)
			*out_err = "deform request has no target columns";
		return false;
	}
	if (req->last_att_index < -1)
	{
		if (out_err != nullptr)
			*out_err = "deform request has invalid last_att_index";
		return false;
	}
	if (req->last_att_index >= 0)
	{
		if (req->atts == nullptr || req->natts <= req->last_att_index)
		{
			if (out_err != nullptr)
				*out_err = "deform request attribute metadata shorter than last_att_index";
			return false;
		}
		for (int32_t a = 0; a <= req->last_att_index; ++a)
		{
			const int16_t len = req->atts[a].attlen;
			if (len != -1 && len <= 0)
			{
				if (out_err != nullptr)
					*out_err = "cstring or invalid-length attributes are not supported by deform JIT";
				return false;
			}
		}
	}
	for (int32_t i = 0; i < req->ntargets; ++i)
	{
		const int16_t att_idx = req->targets[i].att_index;
		if (att_idx < 0 || att_idx > req->last_att_index)
		{
			if (out_err != nullptr)
				*out_err = "deform target att_index out of bounds";
			return false;
		}
		if (i > 0 && req->targets[i - 1].att_index > att_idx)
		{
			if (out_err != nullptr)
				*out_err = "deform targets must be sorted by att_index";
			return false;
		}
	}
	return true;
}

static bool
link_object_buffer_locked(LLVMMemoryBufferRef obj_buf,
						  const char *sym0_name,
						  uint64_t *out_sym0_addr,
						  const char *sym1_name,
						  uint64_t *out_sym1_addr,
						  uint64_t key_hash,
						  std::vector<uint8_t> &&key_bytes,
						  bool uses_hash_sym,
						  YaapOrcModuleHandle **out_handle,
						  std::string *out_err)
{
	LLVMOrcJITDylibRef main_jd = LLVMOrcLLJITGetMainJITDylib(g_engine.lljit);
	LLVMOrcResourceTrackerRef rt = LLVMOrcJITDylibCreateResourceTracker(main_jd);
	if (rt == nullptr)
	{
		LLVMDisposeMemoryBuffer(obj_buf);
		if (out_err != nullptr)
			*out_err = "failed to allocate ORC ResourceTracker";
		return false;
	}

	/* Ownership of obj_buf transfers unconditionally to LLJIT here */
	if (consume_llvm_error(LLVMOrcLLJITAddObjectFileWithRT(g_engine.lljit, rt, obj_buf), out_err))
	{
		LLVMOrcReleaseResourceTracker(rt);
		return false;
	}

	LLVMOrcExecutorAddress addr0 = 0;
	if (consume_llvm_error(LLVMOrcLLJITLookup(g_engine.lljit, &addr0, sym0_name), out_err) ||
		addr0 == 0)
	{
		LLVMErrorRef rm_err = LLVMOrcResourceTrackerRemove(rt);
		if (rm_err != nullptr)
			LLVMConsumeError(rm_err);
		LLVMOrcReleaseResourceTracker(rt);
		if (out_err != nullptr && out_err->empty())
			*out_err = "primary JIT symbol lookup failed";
		return false;
	}
	*out_sym0_addr = static_cast<uint64_t>(addr0);

	uint64_t resolved_sym1 = 0;
	if (sym1_name != nullptr && out_sym1_addr != nullptr)
	{
		LLVMOrcExecutorAddress addr1 = 0;
		if (consume_llvm_error(LLVMOrcLLJITLookup(g_engine.lljit, &addr1, sym1_name), out_err) ||
			addr1 == 0)
		{
			LLVMErrorRef rm_err = LLVMOrcResourceTrackerRemove(rt);
			if (rm_err != nullptr)
				LLVMConsumeError(rm_err);
			LLVMOrcReleaseResourceTracker(rt);
			if (out_err != nullptr && out_err->empty())
				*out_err = "secondary JIT symbol lookup failed";
			return false;
		}
		resolved_sym1 = static_cast<uint64_t>(addr1);
		*out_sym1_addr = resolved_sym1;
	}

	auto *entry = new SharedOrcModuleEntry();
	entry->rt = rt;
	entry->generation = g_engine.generation;
	entry->key_hash = key_hash;
	entry->key_bytes = std::move(key_bytes);
	entry->scalar_addr = static_cast<uint64_t>(addr0);
	entry->batch_addr = resolved_sym1;
	entry->refcount = 1;
	entry->uses_hash_sym = uses_hash_sym;
	g_engine.active_modules.push_back(entry);
	++g_engine.live_tracked_modules;

	auto *handle = new YaapOrcModuleHandle();
	handle->entry = entry;
	*out_handle = handle;
	return true;
}

/* Returns 1 on HIT, 0 on MISS, -1 on link failure. */
static int
try_load_from_obj_cache_locked(uint64_t key_hash,
							   uint32_t kind_tag,
							   const std::vector<uint8_t> &key_bytes,
							   const char *sym0_name,
							   uint64_t *out_sym0_addr,
							   const char *sym1_name,
							   uint64_t *out_sym1_addr,
							   YaapOrcModuleHandle **out_handle,
							   uint64_t *out_link_ns,
							   std::string *out_err)
{
	if (g_obj_cache_cbs.lookup == nullptr)
		return 0;
	const void *bytes = nullptr;
	size_t len = 0;
	void *lease = nullptr;
	if (!g_obj_cache_cbs.lookup(g_obj_cache_cbs.user_ctx,
								key_hash,
								kind_tag,
								key_bytes.data(),
								key_bytes.size(),
								&bytes,
								&len,
								&lease))
		return 0;

	const auto t_link_start = std::chrono::steady_clock::now();
	LLVMMemoryBufferRef obj_buf = LLVMCreateMemoryBufferWithMemoryRangeCopy(
		static_cast<const char *>(bytes), len, "yaap_pic_cached_obj");
	if (g_obj_cache_cbs.release != nullptr)
		g_obj_cache_cbs.release(g_obj_cache_cbs.user_ctx, lease);

	if (obj_buf == nullptr)
	{
		if (out_err != nullptr)
			*out_err = "failed to copy cached PIC object buffer";
		return -1;
	}
	std::vector<uint8_t> key_copy = key_bytes;
	if (!link_object_buffer_locked(obj_buf,
								   sym0_name,
								   out_sym0_addr,
								   sym1_name,
								   out_sym1_addr,
								   key_hash,
								   std::move(key_copy),
								   /*uses_hash_sym=*/true,
								   out_handle,
								   out_err))
		return -1;

	const auto t_link_end = std::chrono::steady_clock::now();
	*out_link_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_link_end - t_link_start).count());
	++g_engine.object_cache_hits;
	return 1;
}

static inline void
abort_obj_cache_compile_if_active(uint64_t key_hash,
								  uint32_t kind_tag,
								  const std::vector<uint8_t> &key_bytes)
{
	if (kind_tag != 0 && g_obj_cache_cbs.abort_compile != nullptr)
	{
		g_obj_cache_cbs.abort_compile(g_obj_cache_cbs.user_ctx,
									  key_hash,
									  kind_tag,
									  key_bytes.data(),
									  key_bytes.size());
	}
}

static bool
optimize_and_link_module_locked(LLVMModuleRef mod,
								LLVMOrcThreadSafeContextRef tsc,
								uint8_t opt_tier,
								const char *sym0_name,
								uint64_t *out_sym0_addr,
								const char *sym1_name,
								uint64_t *out_sym1_addr,
								YaapOrcModuleHandle **out_handle,
								uint64_t *out_opt_ns,
								uint64_t *out_codegen_ns,
								std::string *out_err,
								uint64_t cache_key_hash,
								uint32_t cache_kind_tag,
								std::vector<uint8_t> &&cache_key_bytes,
								bool uses_hash_sym)
{
	const uint8_t eff_tier = resolve_effective_opt_tier(opt_tier);
	const auto t_opt_start = std::chrono::steady_clock::now();

	LLVMTargetMachineRef pass_tm = pass_target_machine_for_tier_locked(eff_tier);
	if (pass_tm == nullptr)
	{
		LLVMDisposeModule(mod);
		LLVMOrcDisposeThreadSafeContext(tsc);
		abort_obj_cache_compile_if_active(cache_key_hash, cache_kind_tag, cache_key_bytes);
		if (out_err != nullptr)
			*out_err = "persistent PIC TargetMachine unavailable";
		return false;
	}

	{
		char *verify_err = nullptr;
		if (LLVMVerifyModule(mod, LLVMReturnStatusAction, &verify_err) != 0)
		{
			if (out_err != nullptr)
				*out_err = (verify_err != nullptr) ? verify_err : "LLVMVerifyModule failed on deform IR";
			if (verify_err != nullptr)
				LLVMDisposeMessage(verify_err);
			abort_obj_cache_compile_if_active(cache_key_hash, cache_kind_tag, cache_key_bytes);
			LLVMDisposeModule(mod);
			LLVMOrcDisposeThreadSafeContext(tsc);
			return false;
		}
		if (verify_err != nullptr)
			LLVMDisposeMessage(verify_err);
	}

	{
		LLVMPassBuilderOptionsRef opts = LLVMCreatePassBuilderOptions();
		LLVMErrorRef pass_err = LLVMRunPasses(mod, pass_pipeline_for_tier(eff_tier), pass_tm, opts);
		LLVMDisposePassBuilderOptions(opts);
		if (consume_llvm_error(pass_err, out_err))
		{
			abort_obj_cache_compile_if_active(cache_key_hash, cache_kind_tag, cache_key_bytes);
			LLVMDisposeModule(mod);
			LLVMOrcDisposeThreadSafeContext(tsc);
			return false;
		}
	}

	const auto t_opt_end = std::chrono::steady_clock::now();
	*out_opt_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_opt_end - t_opt_start).count());

	/*
	 * Emit relocatable PIC object code directly via our persistent singleton
	 * TargetMachine rather than LLVMOrcLLJITAddLLVMIRModuleWithRT (whose default
	 * ConcurrentIRCompiler re-creates TargetMachine on every module in ~10 ms),
	 * then immediately free LLVMModule + LLVMContext so cached kernels retain
	 * zero IR memory.
	 */
	LLVMMemoryBufferRef obj_buf = nullptr;
	char *emit_err = nullptr;
	if (LLVMTargetMachineEmitToMemoryBuffer(pass_tm, mod, LLVMObjectFile, &emit_err, &obj_buf) != 0 ||
		obj_buf == nullptr)
	{
		if (out_err != nullptr)
			*out_err = (emit_err != nullptr) ? emit_err : "LLVMTargetMachineEmitToMemoryBuffer failed";
		if (emit_err != nullptr)
			LLVMDisposeMessage(emit_err);
		abort_obj_cache_compile_if_active(cache_key_hash, cache_kind_tag, cache_key_bytes);
		LLVMDisposeModule(mod);
		LLVMOrcDisposeThreadSafeContext(tsc);
		return false;
	}
	if (emit_err != nullptr)
		LLVMDisposeMessage(emit_err);

	LLVMDisposeModule(mod);
	LLVMOrcDisposeThreadSafeContext(tsc);

	/* Publish relocatable PIC .o bytes to cross-process shared cache before LLJIT takes ownership */
	if (cache_kind_tag != 0)
	{
		const char *obj_bytes = LLVMGetBufferStart(obj_buf);
		const size_t obj_len = LLVMGetBufferSize(obj_buf);
		if (g_obj_cache_cbs.store != nullptr && obj_bytes != nullptr && obj_len > 0)
		{
			g_obj_cache_cbs.store(g_obj_cache_cbs.user_ctx,
								  cache_key_hash,
								  cache_kind_tag,
								  cache_key_bytes.data(),
								  cache_key_bytes.size(),
								  obj_bytes,
								  obj_len);
			++g_engine.object_cache_stores;
		}
		else
		{
			abort_obj_cache_compile_if_active(cache_key_hash, cache_kind_tag, cache_key_bytes);
		}
	}

	if (!link_object_buffer_locked(obj_buf,
								   sym0_name,
								   out_sym0_addr,
								   sym1_name,
								   out_sym1_addr,
								   cache_key_hash,
								   std::move(cache_key_bytes),
								   uses_hash_sym,
								   out_handle,
								   out_err))
		return false;

	const auto t_cg_end = std::chrono::steady_clock::now();
	*out_codegen_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_cg_end - t_opt_end).count());
	++g_engine.total_modules_compiled;
	return true;
}

static bool
yaap_llvmjit_compile_deform(const YaapJitCompileRequest *req,
							YaapJitCompileResult *out,
							char *err_buf,
							size_t err_buf_len)
{
	if (req == nullptr || out == nullptr || req->layout == nullptr || req->helpers == nullptr)
	{
		write_err(err_buf, err_buf_len, "invalid JIT compile request");
		return false;
	}
	if (req->abi_version != YAAP_JIT_PROVIDER_ABI_VERSION)
	{
		write_err(err_buf, err_buf_len, "yaap_llvmjit ABI version mismatch");
		return false;
	}
	std::string validation_err;
	if (!validate_deform_request_and_helpers(req, &validation_err))
	{
		write_err(err_buf, err_buf_len, validation_err.c_str());
		return false;
	}

	std::memset(out, 0, sizeof(*out));
	const auto t_start = std::chrono::steady_clock::now();

	std::lock_guard<std::mutex> lock(g_engine_mu);
	g_bound_deform_helpers = *req->helpers;
	std::string llvm_err;
	uint64_t init_ns = 0;
	if (!ensure_singleton_engine_locked(&init_ns, &llvm_err))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	YaapJitCompileRequest norm_req = *req;
	norm_req.opt_tier = resolve_effective_opt_tier(req->opt_tier);

	bool use_obj_cache = !norm_req.bypass_obj_cache && (g_obj_cache_cbs.lookup != nullptr);
	uint64_t key_hash = 0ULL;
	std::vector<uint8_t> key_bytes;
	if (use_obj_cache)
	{
		key_bytes = build_canonical_deform_key_locked(&norm_req, &key_hash);
		for (SharedOrcModuleEntry *entry : g_engine.active_modules)
		{
			if (entry == nullptr || !entry->uses_hash_sym || entry->key_hash != key_hash)
				continue;
			if (entry->key_bytes == key_bytes)
			{
				/* Identical deformer already linked in MainJITDylib: retain refcount. */
				++entry->refcount;
				++g_engine.object_cache_hits;
				auto *dup_handle = new YaapOrcModuleHandle();
				dup_handle->entry = entry;
				const auto t_end = std::chrono::steady_clock::now();
				out->context = dup_handle;
				out->scalar_fn = reinterpret_cast<void *>(static_cast<uintptr_t>(entry->scalar_addr));
				out->batch_fn = norm_req.want_batch
					? reinterpret_cast<void *>(static_cast<uintptr_t>(entry->batch_addr))
					: nullptr;
				out->compile_ns = static_cast<uint64_t>(
					std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
				out->engine_init_ns = init_ns;
				out->obj_cache_hit = true;
				return true;
			}
			/* Rare 64-bit hash collision with a distinct live module in MainJITDylib:
			 * fall back to unique serial symbol naming to prevent duplicate symbol error. */
			use_obj_cache = false;
			break;
		}
	}

	char funcname[128];
	char inner_funcname[144];
	char batch_funcname[128];
	if (use_obj_cache)
	{
		std::snprintf(funcname, sizeof(funcname), "yaap_df_%016llx_s",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(inner_funcname, sizeof(inner_funcname), "yaap_df_%016llx_i",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(batch_funcname, sizeof(batch_funcname), "yaap_df_%016llx_b",
					  static_cast<unsigned long long>(key_hash));
		uint64_t s_addr = 0, b_addr = 0, link_ns = 0;
		YaapOrcModuleHandle *hit_handle = nullptr;
		int hit = try_load_from_obj_cache_locked(
			key_hash,
			YAAP_JIT_OBJ_DEFORM,
			key_bytes,
			funcname,
			&s_addr,
			norm_req.want_batch ? batch_funcname : nullptr,
			norm_req.want_batch ? &b_addr : nullptr,
			&hit_handle,
			&link_ns,
			&llvm_err);
		if (hit == 1)
		{
			const auto t_end = std::chrono::steady_clock::now();
			out->context = hit_handle;
			out->scalar_fn = reinterpret_cast<void *>(static_cast<uintptr_t>(s_addr));
			out->batch_fn = norm_req.want_batch
				? reinterpret_cast<void *>(static_cast<uintptr_t>(b_addr))
				: nullptr;
			out->compile_ns = static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
			out->engine_init_ns = init_ns;
			out->codegen_link_ns = link_ns;
			out->obj_cache_hit = true;
			return true;
		}
		if (hit < 0)
		{
			write_err(err_buf, err_buf_len, llvm_err.c_str());
			return false;
		}
	}
	else
	{
		const uint64_t serial = g_jit_symbol_serial.fetch_add(1, std::memory_order_relaxed) + 1;
		std::snprintf(funcname, sizeof(funcname), "pg_yaap_deform_to_chunk_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(inner_funcname, sizeof(inner_funcname), "pg_yaap_deform_inner_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(batch_funcname, sizeof(batch_funcname), "pg_yaap_deform_batch_to_chunk_%llu",
					  static_cast<unsigned long long>(serial));
	}

	const auto t_ir_start = std::chrono::steady_clock::now();
	LLVMOrcThreadSafeContextRef tsc = nullptr;
	LLVMContextRef lc = nullptr;
	if (!allocate_thread_safe_llvm_context(&tsc, &lc))
	{
		abort_obj_cache_compile_if_active(key_hash,
										  use_obj_cache ? static_cast<uint32_t>(YAAP_JIT_OBJ_DEFORM) : 0u,
										  key_bytes);
		write_err(err_buf, err_buf_len, "failed to allocate Orc ThreadSafeContext");
		return false;
	}

	LLVMModuleRef mod = LLVMModuleCreateWithNameInContext("pg_yaap_deform", lc);
	LLVMSetTarget(mod, LLVMOrcLLJITGetTripleString(g_engine.lljit));
	LLVMSetDataLayout(mod, LLVMOrcLLJITGetDataLayoutStr(g_engine.lljit));

	LLVMTypeRef type_sizet = (norm_req.layout->pointer_size == 8)
		? LLVMInt64TypeInContext(lc)
		: LLVMInt32TypeInContext(lc);
	LLVMTypeRef type_heap_tuple_header = build_heap_tuple_header_llvm_type(lc, norm_req.layout);

	const char *body_name = norm_req.want_batch ? inner_funcname : funcname;
	LLVMValueRef v_body_fn =
		compile_deform_to_datachunk(mod, &norm_req, type_sizet, type_heap_tuple_header, body_name);
	if (v_body_fn == nullptr)
	{
		abort_obj_cache_compile_if_active(key_hash,
										  use_obj_cache ? static_cast<uint32_t>(YAAP_JIT_OBJ_DEFORM) : 0u,
										  key_bytes);
		LLVMDisposeModule(mod);
		LLVMOrcDisposeThreadSafeContext(tsc);
		write_err(err_buf, err_buf_len, "failed to build LLVM deform IR");
		return false;
	}

	if (norm_req.want_batch)
	{
		/* Give v_body_fn internal linkage so after always-inlining into batch_fn,
		 * LLVM drops the standalone body instead of running codegen on the multi-column
		 * CFG twice; export scalar_fn as a tiny 1-row wrapper stub. */
		LLVMSetLinkage(v_body_fn, LLVMInternalLinkage);
		LLVMValueRef v_batch_fn =
			compile_deform_batch_wrapper(mod, type_heap_tuple_header, v_body_fn, batch_funcname);
		if (v_batch_fn == nullptr)
		{
			abort_obj_cache_compile_if_active(key_hash,
											  use_obj_cache ? static_cast<uint32_t>(YAAP_JIT_OBJ_DEFORM) : 0u,
											  key_bytes);
			LLVMDisposeModule(mod);
			LLVMOrcDisposeThreadSafeContext(tsc);
			write_err(err_buf, err_buf_len, "failed to build LLVM deform batch wrapper IR");
			return false;
		}

		LLVMBuilderRef sb = LLVMCreateBuilderInContext(lc);
		LLVMTypeRef i8p = l_ptr(LLVMInt8TypeInContext(lc));
		LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
		LLVMTypeRef hdr_p = l_ptr(type_heap_tuple_header);
		LLVMTypeRef s_params[5] = {hdr_p, l_ptr(i8p), l_ptr(i8p), i32, i8p};
		LLVMTypeRef s_sig = LLVMFunctionType(LLVMVoidTypeInContext(lc), s_params, 5, 0);
		LLVMValueRef v_scalar_stub = LLVMAddFunction(mod, funcname, s_sig);
		LLVMBasicBlockRef bb = LLVMAppendBasicBlockInContext(lc, v_scalar_stub, "entry");
		LLVMPositionBuilderAtEnd(sb, bb);
		LLVMValueRef one_hdr = LLVMBuildAlloca(sb, hdr_p, "one_hdr");
		LLVMBuildStore(sb, LLVMGetParam(v_scalar_stub, 0), one_hdr);
		LLVMTypeRef b_params[6] = {l_ptr(hdr_p), i32, l_ptr(i8p), l_ptr(i8p), i32, i8p};
		LLVMTypeRef b_sig = LLVMFunctionType(LLVMVoidTypeInContext(lc), b_params, 6, 0);
		LLVMValueRef b_args[6] = {
			one_hdr,
			LLVMConstInt(i32, 1, 0),
			LLVMGetParam(v_scalar_stub, 1),
			LLVMGetParam(v_scalar_stub, 2),
			LLVMGetParam(v_scalar_stub, 3),
			LLVMGetParam(v_scalar_stub, 4)
		};
		l_call(sb, b_sig, v_batch_fn, b_args, 6, "");
		LLVMBuildRetVoid(sb);
		LLVMDisposeBuilder(sb);
	}

	const auto t_ir_end = std::chrono::steady_clock::now();
	const uint64_t ir_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_ir_end - t_ir_start).count());

	uint64_t scalar_addr = 0;
	uint64_t batch_addr = 0;
	uint64_t opt_ns = 0;
	uint64_t codegen_ns = 0;
	YaapOrcModuleHandle *handle = nullptr;

	if (!optimize_and_link_module_locked(mod,
										 tsc,
										 norm_req.opt_tier,
										 funcname,
										 &scalar_addr,
										 norm_req.want_batch ? batch_funcname : nullptr,
										 norm_req.want_batch ? &batch_addr : nullptr,
										 &handle,
										 &opt_ns,
										 &codegen_ns,
										 &llvm_err,
										 key_hash,
										 use_obj_cache ? static_cast<uint32_t>(YAAP_JIT_OBJ_DEFORM) : 0u,
										 std::move(key_bytes),
										 use_obj_cache))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const auto t_end = std::chrono::steady_clock::now();
	out->context = handle;
	out->scalar_fn = reinterpret_cast<void *>(static_cast<uintptr_t>(scalar_addr));
	out->batch_fn = reinterpret_cast<void *>(static_cast<uintptr_t>(batch_addr));
	out->compile_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
	out->engine_init_ns = init_ns;
	out->ir_build_ns = ir_ns;
	out->opt_pass_ns = opt_ns;
	out->codegen_link_ns = codegen_ns;
	out->obj_cache_hit = false;
	return true;
}

}  // namespace

extern "C" bool
YaapJitProviderInit(YaapJitProviderVTable *out_vtable, char *err_buf, size_t err_buf_len)
{
	if (out_vtable == nullptr)
	{
		write_err(err_buf, err_buf_len, "null vtable passed to YaapJitProviderInit");
		return false;
	}
	if (!yaap_llvmjit_probe_available(err_buf, err_buf_len))
		return false;

	out_vtable->abi_version = YAAP_JIT_PROVIDER_ABI_VERSION;
	out_vtable->backend_name = YAAP_JIT_DEFAULT_PROVIDER;
	out_vtable->probe_available = yaap_llvmjit_probe_available;
	out_vtable->compile_deform = yaap_llvmjit_compile_deform;
	out_vtable->release_context = yaap_llvmjit_release_context;
	out_vtable->shutdown = yaap_llvmjit_shutdown;
	out_vtable->get_engine_stats = yaap_llvmjit_get_engine_stats;
	out_vtable->set_object_cache_callbacks = yaap_llvmjit_set_object_cache_callbacks;
	return true;
}
