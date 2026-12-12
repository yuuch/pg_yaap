/*
 * yaap_llvmjit_kernels.inc
 *
 * Included inside the anonymous namespace of src/executor/vector/yaap_llvmjit.cpp.
 * Provides position-independent LLVM IR generators and provider entry points for:
 *   - Phase 1: Full-type scalar expression & Filter+Projection micro-fusion
 *   - Phase 2: TupleDataLayout-specialized unrolled aggregation (Swiss16 AHT)
 *   - Phase 3: Composite-key & residual-predicate Hash Join Probe
 */

static LLVMValueRef
get_or_declare_i32_ovf_intrinsic(LLVMModuleRef mod,
								 LLVMContextRef lc,
								 const char *name,
								 LLVMTypeRef *out_fn_ty)
{
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef ret_elems[2] = {i32, i1};
	LLVMTypeRef ret_ty = LLVMStructTypeInContext(lc, ret_elems, 2, 0);
	LLVMTypeRef param_tys[2] = {i32, i32};
	LLVMTypeRef fn_ty = LLVMFunctionType(ret_ty, param_tys, 2, 0);
	if (out_fn_ty != nullptr)
		*out_fn_ty = fn_ty;
	LLVMValueRef fn = LLVMGetNamedFunction(mod, name);
	if (fn == nullptr)
		fn = LLVMAddFunction(mod, name, fn_ty);
	return fn;
}

static LLVMValueRef
get_or_declare_i16_ovf_intrinsic(LLVMModuleRef mod,
								 LLVMContextRef lc,
								 const char *name,
								 LLVMTypeRef *out_fn_ty)
{
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef ret_elems[2] = {i16, i1};
	LLVMTypeRef ret_ty = LLVMStructTypeInContext(lc, ret_elems, 2, 0);
	LLVMTypeRef param_tys[2] = {i16, i16};
	LLVMTypeRef fn_ty = LLVMFunctionType(ret_ty, param_tys, 2, 0);
	if (out_fn_ty != nullptr)
		*out_fn_ty = fn_ty;
	LLVMValueRef fn = LLVMGetNamedFunction(mod, name);
	if (fn == nullptr)
		fn = LLVMAddFunction(mod, name, fn_ty);
	return fn;
}

static LLVMIntPredicate
micro_cmp_to_llvm_int_pred(uint8_t cmp_kind, bool is_unsigned)
{
	switch (static_cast<YaapMicroCmpKind>(cmp_kind))
	{
		case YAAP_MICRO_CMP_EQ: return LLVMIntEQ;
		case YAAP_MICRO_CMP_NE: return LLVMIntNE;
		case YAAP_MICRO_CMP_LT: return is_unsigned ? LLVMIntULT : LLVMIntSLT;
		case YAAP_MICRO_CMP_LE: return is_unsigned ? LLVMIntULE : LLVMIntSLE;
		case YAAP_MICRO_CMP_GT: return is_unsigned ? LLVMIntUGT : LLVMIntSGT;
		case YAAP_MICRO_CMP_GE: return is_unsigned ? LLVMIntUGE : LLVMIntSGE;
		default:                return LLVMIntEQ;
	}
}

static LLVMRealPredicate
micro_cmp_to_llvm_real_pred(uint8_t cmp_kind)
{
	switch (static_cast<YaapMicroCmpKind>(cmp_kind))
	{
		case YAAP_MICRO_CMP_EQ: return LLVMRealOEQ;
		case YAAP_MICRO_CMP_NE: return LLVMRealONE;
		case YAAP_MICRO_CMP_LT: return LLVMRealOLT;
		case YAAP_MICRO_CMP_LE: return LLVMRealOLE;
		case YAAP_MICRO_CMP_GT: return LLVMRealOGT;
		case YAAP_MICRO_CMP_GE: return LLVMRealOGE;
		default:                return LLVMRealOEQ;
	}
}

/*
 * Helper: load a typed scalar from a YaapColumnSliceABI at `v_row` (i32),
 * handling CONSTANT / DICTIONARY / ALL_VALID / validity_words when `!dense_nonnull`.
 * Returns value normalized to i64 (sign-extended i32, zero-extended u8, bitcast f64)
 * plus validity bit (i1).
 */
static void
emit_slice_load_i64(LLVMBuilderRef b,
					LLVMContextRef lc,
					LLVMValueRef fn,
					uint32_t tag_id,
					bool dense_nonnull,
					LLVMValueRef data_i8p,
					LLVMValueRef validity_i64p,
					LLVMValueRef dict_i16p,
					LLVMValueRef flags_i16,
					LLVMValueRef v_row,
					uint8_t elem_kind, /* 0=i64, 1=i32, 2=f64, 3=u8, 4=i16, 5=u32 */
					LLVMValueRef *out_val_i64,
					LLVMValueRef *out_valid_i1)
{
	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);

	auto load_typed = [&](LLVMValueRef idx32) -> LLVMValueRef {
		switch (elem_kind)
		{
			case 0: /* i64 */
			case 2: /* f64 bit-pattern */
			{
				LLVMValueRef bp = LLVMBuildBitCast(b, data_i8p, ptr_i64, "");
				LLVMValueRef ep = LLVMBuildGEP2(b, i64, bp, &idx32, 1, "");
				return LLVMBuildLoad2(b, i64, ep, "v64");
			}
			case 1: /* i32 -> sext i64 */
			{
				LLVMValueRef bp = LLVMBuildBitCast(b, data_i8p, ptr_i32, "");
				LLVMValueRef ep = LLVMBuildGEP2(b, i32, bp, &idx32, 1, "");
				LLVMValueRef v32 = LLVMBuildLoad2(b, i32, ep, "v32");
				return LLVMBuildSExt(b, v32, i64, "v32s");
			}
			case 3: /* u8 -> zext i64 */
			{
				LLVMValueRef ep = LLVMBuildGEP2(b, i8, data_i8p, &idx32, 1, "");
				LLVMValueRef v8 = LLVMBuildLoad2(b, i8, ep, "v8");
				return LLVMBuildZExt(b, v8, i64, "v8z");
			}
			case 4: /* i16 -> sext i64 */
			{
				LLVMValueRef bp = LLVMBuildBitCast(b, data_i8p, ptr_i16, "");
				LLVMValueRef ep = LLVMBuildGEP2(b, i16, bp, &idx32, 1, "");
				LLVMValueRef v16 = LLVMBuildLoad2(b, i16, ep, "v16");
				return LLVMBuildSExt(b, v16, i64, "v16s");
			}
			case 5: /* u32 -> zext i64 */
			{
				LLVMValueRef bp = LLVMBuildBitCast(b, data_i8p, ptr_i32, "");
				LLVMValueRef ep = LLVMBuildGEP2(b, i32, bp, &idx32, 1, "");
				LLVMValueRef v32 = LLVMBuildLoad2(b, i32, ep, "vu32");
				return LLVMBuildZExt(b, v32, i64, "vu32z");
			}
			default:
				return LLVMConstInt(i64, 0, 0);
		}
	};

	if (dense_nonnull)
	{
		*out_val_i64 = load_typed(v_row);
		*out_valid_i1 = LLVMConstInt(i1, 1, 0);
		return;
	}

	LLVMValueRef is_const = LLVMBuildICmp(
		b, LLVMIntNE,
		LLVMBuildAnd(b, flags_i16, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_CONSTANT, 0), ""),
		LLVMConstInt(i16, 0, 0), "is_const");
	LLVMValueRef is_dict = LLVMBuildICmp(
		b, LLVMIntNE,
		LLVMBuildAnd(b, flags_i16, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_DICTIONARY, 0), ""),
		LLVMConstInt(i16, 0, 0), "is_dict");

	LLVMBasicBlockRef cur_bb = LLVMGetInsertBlock(b);
	LLVMBasicBlockRef bb_dict = l_bb_append_v(fn, "sl.%u.dict", tag_id);
	LLVMBasicBlockRef bb_idx_done = l_bb_append_v(fn, "sl.%u.idx", tag_id);
	LLVMBuildCondBr(b, is_dict, bb_dict, bb_idx_done);

	LLVMPositionBuilderAtEnd(b, bb_dict);
	LLVMValueRef dp = LLVMBuildGEP2(b, i16, dict_i16p, &v_row, 1, "");
	LLVMValueRef d_idx = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, dp, ""), i32, "");
	LLVMBuildBr(b, bb_idx_done);

	LLVMPositionBuilderAtEnd(b, bb_idx_done);
	LLVMValueRef eff_idx = LLVMBuildPhi(b, i32, "eff_idx");
	LLVMValueRef idx_vals[2] = {v_row, d_idx};
	LLVMBasicBlockRef idx_bbs[2] = {cur_bb, bb_dict};
	LLVMAddIncoming(eff_idx, idx_vals, idx_bbs, 2);

	LLVMValueRef final_idx =
		LLVMBuildSelect(b, is_const, LLVMConstInt(i32, 0, 0), eff_idx, "load_idx");
	*out_val_i64 = load_typed(final_idx);

	LLVMValueRef all_valid_flag = LLVMBuildICmp(
		b, LLVMIntNE,
		LLVMBuildAnd(b, flags_i16, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), ""),
		LLVMConstInt(i16, 0, 0), "all_valid_flag");
	LLVMValueRef vm_null = LLVMBuildICmp(
		b, LLVMIntEQ, validity_i64p, LLVMConstPointerNull(ptr_i64), "vm_null");
	LLVMValueRef skip_vm = LLVMBuildOr(b, is_const, vm_null, "");

	LLVMBasicBlockRef bb_check_vm = l_bb_append_v(fn, "sl.%u.vm", tag_id);
	LLVMBasicBlockRef bb_val_done = l_bb_append_v(fn, "sl.%u.done", tag_id);
	LLVMBuildCondBr(b, skip_vm, bb_val_done, bb_check_vm);

	LLVMPositionBuilderAtEnd(b, bb_check_vm);
	LLVMValueRef w_idx = LLVMBuildLShr(b, final_idx, LLVMConstInt(i32, 6, 0), "");
	LLVMValueRef b_idx = LLVMBuildZExt(
		b, LLVMBuildAnd(b, final_idx, LLVMConstInt(i32, 63, 0), ""), i64, "");
	LLVMValueRef w_ptr = LLVMBuildGEP2(b, i64, validity_i64p, &w_idx, 1, "");
	LLVMValueRef word = LLVMBuildLoad2(b, i64, w_ptr, "");
	LLVMValueRef bit_ok = LLVMBuildICmp(
		b, LLVMIntNE,
		LLVMBuildAnd(b, LLVMBuildLShr(b, word, b_idx, ""), LLVMConstInt(i64, 1, 0), ""),
		LLVMConstInt(i64, 0, 0), "bit_ok");
	LLVMBuildBr(b, bb_val_done);

	LLVMPositionBuilderAtEnd(b, bb_val_done);
	LLVMValueRef valid_phi = LLVMBuildPhi(b, i1, "col_valid");
	LLVMValueRef v_vals[2] = {all_valid_flag, bit_ok};
	LLVMBasicBlockRef v_bbs[2] = {bb_idx_done, bb_check_vm};
	LLVMAddIncoming(valid_phi, v_vals, v_bbs, 2);
	*out_valid_i1 = valid_phi;
}

/* ============================================================================
 * Phase 1: Full-type PIC Expression & Filter+Projection Micro-Kernel Builder
 * ============================================================================ */

static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, tdc_rows_base) == 0, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, perfect_table) == 8, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, l1_table) == 16, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, miss_sel_out) == 24, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, miss_tag_hashes_out) == 32, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, perfect_capacity) == 40, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, l1_mask) == 44, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, start_idx) == 48, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, out_resume_or_misses) == 50, "ABI offset");
static_assert(offsetof(YaapFusedPreAggRuntimeArgsABI, out_matched_rows) == 52, "ABI offset");

static LLVMValueRef
build_pic_micro_kernel_v2_fn(LLVMModuleRef mod,
							 const YaapPicMicroProgramRequest *orig_req,
							 const char *funcname,
							 bool dense_nonnull,
							 const YaapFusedPreAggJitRequest *preagg = nullptr)
{
	YaapPicMicroProgramRequest synth_req{};
	const YaapPicMicroProgramRequest *req = orig_req;
	if (preagg != nullptr)
	{
		synth_req.abi_version = preagg->abi_version;
		synth_req.opt_tier = preagg->opt_tier;
		synth_req.compact_output = false;
		synth_req.num_regs = preagg->num_regs;
		synth_req.num_in_cols = preagg->num_in_cols;
		synth_req.num_out_cols = preagg->num_out_cols;
		synth_req.insts = preagg->insts;
		synth_req.num_insts = preagg->num_insts;
		req = &synth_req;
	}

	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef i128 = LLVMIntTypeInContext(lc, 128);
	LLVMTypeRef i192 = LLVMIntTypeInContext(lc, 192);
	LLVMTypeRef f64 = LLVMDoubleTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_i192 = LLVMPointerType(i192, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	constexpr uint32_t kCtxOffRuntimeParams = 8u;
	constexpr uint32_t kCtxOffErrorSlot = 72u;
	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kColSliceOffDict = 16u;
	constexpr uint32_t kColSliceOffFlags = 24u;
	constexpr uint32_t kParamEntryBytes = 32u;
	constexpr uint32_t kParamOffIsNull = 1u;
	constexpr uint32_t kParamOffVal = 16u;
	constexpr uint32_t kErrOffStatus = 0u;
	constexpr uint32_t kErrOffRow = 8u;
	constexpr uint32_t kErrOffStep = 12u;

	LLVMValueRef fn = nullptr;
	LLVMValueRef v_ctx = nullptr;
	LLVMValueRef v_in_cols = nullptr;
	LLVMValueRef v_out_cols = nullptr;
	LLVMValueRef v_sel_in = nullptr;
	LLVMValueRef v_sel_out = nullptr;
	LLVMValueRef v_count16 = nullptr;
	LLVMValueRef v_out_count_ptr = nullptr;
	LLVMValueRef v_agg_args = nullptr;
	if (preagg == nullptr)
	{
		LLVMTypeRef param_types[7] = {
			ptr_i8, ptr_i8, ptr_i8, ptr_i16, ptr_i16, i16, ptr_i16
		};
		LLVMTypeRef fn_sig = LLVMFunctionType(i32, param_types, 7, 0);
		fn = LLVMAddFunction(mod, funcname, fn_sig);
		v_ctx = LLVMGetParam(fn, 0);
		v_in_cols = LLVMGetParam(fn, 1);
		v_out_cols = LLVMGetParam(fn, 2);
		v_sel_in = LLVMGetParam(fn, 3);
		v_sel_out = LLVMGetParam(fn, 4);
		v_count16 = LLVMGetParam(fn, 5);
		v_out_count_ptr = LLVMGetParam(fn, 6);
	}
	else
	{
		LLVMTypeRef param_types[6] = {
			ptr_i8, ptr_i8, ptr_i8, ptr_i16, i16, ptr_i8
		};
		LLVMTypeRef fn_sig = LLVMFunctionType(i32, param_types, 6, 0);
		fn = LLVMAddFunction(mod, funcname, fn_sig);
		v_ctx = LLVMGetParam(fn, 0);
		v_in_cols = LLVMGetParam(fn, 1);
		v_out_cols = LLVMGetParam(fn, 2);
		v_sel_in = LLVMGetParam(fn, 3);
		v_count16 = LLVMGetParam(fn, 4);
		v_agg_args = LLVMGetParam(fn, 5);
	}

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off, const char *name) {
		LLVMValueRef idx = LLVMConstInt(i32, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, name);
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty, const char *name) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off, ""), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, name);
	};

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMBasicBlockRef bb_cond = LLVMAppendBasicBlockInContext(lc, fn, "loop.cond");
	LLVMBasicBlockRef bb_body = LLVMAppendBasicBlockInContext(lc, fn, "loop.body");
	LLVMBasicBlockRef bb_latch = LLVMAppendBasicBlockInContext(lc, fn, "loop.latch");
	LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(lc, fn, "loop.exit");
	LLVMBasicBlockRef bb_err_trap = LLVMAppendBasicBlockInContext(lc, fn, "err.trap");

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMValueRef idx_p = LLVMBuildAlloca(b, i32, "idx_p");
	LLVMValueRef out_idx_p = LLVMBuildAlloca(b, i32, "out_idx_p");
	LLVMValueRef miss_cnt_p = (preagg != nullptr && preagg->mode == YAAP_PREAGG_L1_HASH_TABLE)
		? LLVMBuildAlloca(b, i32, "miss_cnt_p") : nullptr;
	LLVMValueRef err_code_p = LLVMBuildAlloca(b, i32, "err_code_p");
	LLVMValueRef err_row_p = LLVMBuildAlloca(b, i32, "err_row_p");
	LLVMValueRef err_step_p = LLVMBuildAlloca(b, i32, "err_step_p");

	LLVMValueRef v_tdc_base = nullptr;
	LLVMValueRef v_perfect_tbl = nullptr;
	LLVMValueRef v_l1_tbl = nullptr;
	LLVMValueRef v_miss_sel = nullptr;
	LLVMValueRef v_miss_tags = nullptr;
	LLVMValueRef v_l1_mask64 = nullptr;
	std::vector<LLVMValueRef> sng_val64_p;
	std::vector<LLVMValueRef> sng_val192_p;
	std::vector<LLVMValueRef> sng_cnt64_p;
	std::vector<LLVMValueRef> sng_has1_p;

	if (preagg == nullptr)
	{
		LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), idx_p);
	}
	else
	{
		LLVMValueRef start_p = LLVMBuildBitCast(
			b, gep_byte_const(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, start_idx), ""), ptr_i16, "");
		LLVMBuildStore(b, LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, start_p, ""), i32, "start32"), idx_p);
		v_tdc_base = load_ptr_at(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, tdc_rows_base), ptr_i8, "tdc_base");
		if (preagg->mode == YAAP_PREAGG_PERFECT_HASH)
		{
			v_perfect_tbl = load_ptr_at(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, perfect_table), ptr_i32, "pf_tbl");
		}
		else if (preagg->mode == YAAP_PREAGG_L1_HASH_TABLE)
		{
			v_l1_tbl = load_ptr_at(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, l1_table), ptr_i8, "l1_tbl");
			v_miss_sel = load_ptr_at(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, miss_sel_out), ptr_i16, "miss_sel");
			v_miss_tags = load_ptr_at(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, miss_tag_hashes_out), ptr_i64, "miss_tags");
			LLVMValueRef mp = LLVMBuildBitCast(
				b, gep_byte_const(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, l1_mask), ""), ptr_i32, "");
			v_l1_mask64 = LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, mp, ""), i64, "l1_mask64");
			LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), miss_cnt_p);
		}
		else if (preagg->mode == YAAP_PREAGG_SINGLE_STATE)
		{
			sng_val64_p.resize(preagg->num_aggs, nullptr);
			sng_val192_p.resize(preagg->num_aggs, nullptr);
			sng_cnt64_p.resize(preagg->num_aggs, nullptr);
			sng_has1_p.resize(preagg->num_aggs, nullptr);
			for (uint16_t a = 0; a < preagg->num_aggs; ++a)
			{
				const uint8_t ak = preagg->aggs[a].kind;
				if (ak == YAAP_AGG_JIT_SUM_NUMERIC || ak == YAAP_AGG_JIT_AVG_NUMERIC)
				{
					sng_val192_p[a] = LLVMBuildAlloca(b, i192, "sng192");
					LLVMBuildStore(b, LLVMConstIntOfString(i192, "0", 10), sng_val192_p[a]);
					sng_cnt64_p[a] = LLVMBuildAlloca(b, i64, "sngcnt");
					LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), sng_cnt64_p[a]);
				}
				else if (ak == YAAP_AGG_JIT_COUNT_STAR || ak == YAAP_AGG_JIT_COUNT_NONNULL)
				{
					sng_cnt64_p[a] = LLVMBuildAlloca(b, i64, "sngcnt");
					LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), sng_cnt64_p[a]);
				}
				else if (ak == YAAP_AGG_JIT_SUM_INT64)
				{
					sng_val64_p[a] = LLVMBuildAlloca(b, i64, "sngsum");
					sng_cnt64_p[a] = LLVMBuildAlloca(b, i64, "sngcnt");
					LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), sng_val64_p[a]);
					LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), sng_cnt64_p[a]);
				}
				else
				{
					/* MIN / MAX INT64 or NUMERIC */
					sng_val64_p[a] = LLVMBuildAlloca(b, i64, "sngmm");
					sng_has1_p[a] = LLVMBuildAlloca(b, i1, "snghas");
					LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), sng_val64_p[a]);
					LLVMBuildStore(b, LLVMConstInt(i1, 0, 0), sng_has1_p[a]);
				}
			}
		}
	}
	LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), out_idx_p);
	LLVMBuildStore(b, LLVMConstInt(i32, YAAP_JIT_STATUS_OK, 0), err_code_p);
	LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), err_row_p);
	LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), err_step_p);

	LLVMValueRef v_count32 = LLVMBuildZExt(b, v_count16, i32, "count32");
	LLVMValueRef v_runtime_params = load_ptr_at(v_ctx, kCtxOffRuntimeParams, ptr_i8, "runtime_params");
	LLVMValueRef v_err_slot = load_ptr_at(v_ctx, kCtxOffErrorSlot, ptr_i8, "error_slot");

	/* Pre-hoist all input and output column slice descriptors */
	std::vector<LLVMValueRef> in_data(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_validity(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_dict(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_flags(req->num_in_cols, nullptr);
	for (uint16_t c = 0; c < req->num_in_cols; ++c)
	{
		const uint32_t base = static_cast<uint32_t>(c) * kColSliceBytes;
		in_data[c] = load_ptr_at(v_in_cols, base + kColSliceOffData, ptr_i8, "in_col_data");
		if (!dense_nonnull)
		{
			in_validity[c] = load_ptr_at(v_in_cols, base + kColSliceOffValidity, ptr_i64, "in_col_val");
			in_dict[c] = load_ptr_at(v_in_cols, base + kColSliceOffDict, ptr_i16, "in_col_dict");
			LLVMValueRef fp = LLVMBuildBitCast(
				b, gep_byte_const(v_in_cols, base + kColSliceOffFlags, ""), ptr_i16, "");
			in_flags[c] = LLVMBuildLoad2(b, i16, fp, "in_col_flags");
		}
	}

	std::vector<LLVMValueRef> out_data(req->num_out_cols, nullptr);
	std::vector<LLVMValueRef> out_validity(req->num_out_cols, nullptr);
	for (uint16_t c = 0; c < req->num_out_cols; ++c)
	{
		const uint32_t base = static_cast<uint32_t>(c) * kColSliceBytes;
		out_data[c] = load_ptr_at(v_out_cols, base + kColSliceOffData, ptr_i8, "out_col_data");
		if (!dense_nonnull)
			out_validity[c] = load_ptr_at(v_out_cols, base + kColSliceOffValidity, ptr_i64, "out_col_val");
	}

	/* Pre-hoist runtime parameters & detect structured forward jumps */
	std::vector<LLVMValueRef> hoisted_param_val(req->num_insts, nullptr);
	std::vector<LLVMValueRef> hoisted_param_valid(req->num_insts, nullptr);
	std::vector<uint8_t> is_jump_target(req->num_insts + 1u, 0);
	bool has_filter_inst = false;
	bool has_jumps = false;
	for (uint32_t pc = 0; pc < req->num_insts; ++pc)
	{
		const YaapMicroInstABI &inst = req->insts[pc];
		if (inst.op == YAAP_MICRO_FILTER_KEEP_IF)
			has_filter_inst = true;
		if (inst.op == YAAP_MICRO_JUMP ||
			inst.op == YAAP_MICRO_JUMP_IF_NOT_TRUE ||
			inst.op == YAAP_MICRO_JUMP_IF_VALID ||
			inst.op == YAAP_MICRO_JUMP_IF_BOOL_DONE)
		{
			has_jumps = true;
			if (inst.imm_u32 <= req->num_insts)
				is_jump_target[inst.imm_u32] = 1;
		}
		if (inst.op == YAAP_MICRO_LOAD_PARAM_I64 ||
			inst.op == YAAP_MICRO_LOAD_PARAM_I32 ||
			inst.op == YAAP_MICRO_LOAD_PARAM_I16 ||
			inst.op == YAAP_MICRO_LOAD_PARAM_F64 ||
			inst.op == YAAP_MICRO_LOAD_PARAM_U8)
		{
			const uint32_t p_off = inst.imm_u32 * kParamEntryBytes;
			LLVMValueRef raw_p = gep_byte_const(v_runtime_params, p_off + kParamOffVal, "");
			if (inst.op == YAAP_MICRO_LOAD_PARAM_I32)
			{
				LLVMValueRef v32 = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, raw_p, ptr_i32, ""), "param_i32");
				hoisted_param_val[pc] = LLVMBuildSExt(b, v32, i64, "");
			}
			else if (inst.op == YAAP_MICRO_LOAD_PARAM_I16)
			{
				LLVMValueRef v16 = LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, raw_p, ptr_i16, ""), "param_i16");
				hoisted_param_val[pc] = LLVMBuildSExt(b, v16, i64, "");
			}
			else if (inst.op == YAAP_MICRO_LOAD_PARAM_U8)
			{
				LLVMValueRef v8 = LLVMBuildLoad2(b, i8, raw_p, "param_u8");
				hoisted_param_val[pc] = LLVMBuildZExt(b, v8, i64, "");
			}
			else
			{
				hoisted_param_val[pc] =
					LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, raw_p, ptr_i64, ""), "param_i64");
			}
			if (dense_nonnull)
			{
				hoisted_param_valid[pc] = LLVMConstInt(i1, 1, 0);
			}
			else
			{
				LLVMValueRef p_null_ptr = gep_byte_const(v_runtime_params, p_off + kParamOffIsNull, "");
				LLVMValueRef p_null = LLVMBuildLoad2(b, i8, p_null_ptr, "param_isnull");
				hoisted_param_valid[pc] =
					LLVMBuildICmp(b, LLVMIntEQ, p_null, LLVMConstInt(i8, 0, 0), "param_valid");
			}
		}
	}

	/* When control-flow jumps exist (CASE WHEN / COALESCE / short-circuit AND-OR),
	 * back virtual registers with entry-block allocas so LLVM's SROA (mem2reg)
	 * promotes multi-predecessor updates into pure SSA phi/csel registers. */
	std::vector<LLVMValueRef> reg_val_alloca;
	std::vector<LLVMValueRef> reg_valid_alloca;
	if (has_jumps)
	{
		reg_val_alloca.resize(req->num_regs, nullptr);
		reg_valid_alloca.resize(req->num_regs, nullptr);
		for (uint16_t r = 0; r < req->num_regs; ++r)
		{
			reg_val_alloca[r] = LLVMBuildAlloca(b, i64, "rv");
			reg_valid_alloca[r] = LLVMBuildAlloca(b, i1, "rk");
		}
	}

	LLVMValueRef v_has_sel_in = dense_nonnull
		? LLVMConstInt(i1, 0, 0)
		: LLVMBuildICmp(b, LLVMIntNE, v_sel_in, LLVMConstPointerNull(ptr_i16), "has_sel_in");
	LLVMValueRef v_has_sel_out = (preagg == nullptr)
		? LLVMBuildICmp(b, LLVMIntNE, v_sel_out, LLVMConstPointerNull(ptr_i16), "has_sel_out")
		: LLVMConstInt(i1, 0, 0);

	LLVMBuildBr(b, bb_cond);

	/* Loop condition */
	LLVMPositionBuilderAtEnd(b, bb_cond);
	LLVMValueRef v_i = LLVMBuildLoad2(b, i32, idx_p, "i");
	LLVMValueRef v_more = LLVMBuildICmp(b, LLVMIntULT, v_i, v_count32, "more");
	LLVMBuildCondBr(b, v_more, bb_body, bb_exit);

	/* Loop body */
	LLVMPositionBuilderAtEnd(b, bb_body);
	LLVMValueRef v_row = v_i;
	if (!dense_nonnull)
	{
		LLVMBasicBlockRef bb_sel_load = l_bb_append_v(fn, "row.sel");
		LLVMBasicBlockRef bb_row_ready = l_bb_append_v(fn, "row.ready");
		LLVMBuildCondBr(b, v_has_sel_in, bb_sel_load, bb_row_ready);

		LLVMPositionBuilderAtEnd(b, bb_sel_load);
		LLVMValueRef sel_p = LLVMBuildGEP2(b, i16, v_sel_in, &v_i, 1, "");
		LLVMValueRef sel_r16 = LLVMBuildLoad2(b, i16, sel_p, "");
		LLVMValueRef sel_r32 = LLVMBuildZExt(b, sel_r16, i32, "sel_row32");
		LLVMBuildBr(b, bb_row_ready);

		LLVMPositionBuilderAtEnd(b, bb_row_ready);
		LLVMValueRef row_phi = LLVMBuildPhi(b, i32, "row");
		LLVMValueRef in_vals[2] = {v_i, sel_r32};
		LLVMBasicBlockRef in_bbs[2] = {bb_body, bb_sel_load};
		LLVMAddIncoming(row_phi, in_vals, in_bbs, 2);
		v_row = row_phi;
	}

	std::vector<LLVMValueRef> reg_val(req->num_regs, LLVMConstInt(i64, 0, 0));
	std::vector<LLVMValueRef> reg_valid(req->num_regs, LLVMConstInt(i1, 1, 0));
	if (has_jumps)
	{
		for (uint16_t r = 0; r < req->num_regs; ++r)
		{
			LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), reg_val_alloca[r]);
			LLVMBuildStore(b, LLVMConstInt(i1, 1, 0), reg_valid_alloca[r]);
		}
	}
	auto get_val = [&](uint16_t r) -> LLVMValueRef {
		return has_jumps ? LLVMBuildLoad2(b, i64, reg_val_alloca[r], "") : reg_val[r];
	};
	auto get_valid = [&](uint16_t r) -> LLVMValueRef {
		return has_jumps ? LLVMBuildLoad2(b, i1, reg_valid_alloca[r], "") : reg_valid[r];
	};
	auto set_reg = [&](uint16_t r, LLVMValueRef v, LLVMValueRef k) {
		if (has_jumps)
		{
			LLVMBuildStore(b, v, reg_val_alloca[r]);
			LLVMBuildStore(b, k, reg_valid_alloca[r]);
		}
		else
		{
			reg_val[r] = v;
			reg_valid[r] = k;
		}
	};

	std::vector<LLVMBasicBlockRef> jump_target_bb(req->num_insts + 1u, nullptr);
	if (has_jumps)
	{
		for (uint32_t t = 0; t <= req->num_insts; ++t)
		{
			if (is_jump_target[t])
				jump_target_bb[t] = l_bb_append_v(fn, "j.%u", t);
		}
	}

	struct DeferredStore {
		uint8_t op;
		uint32_t out_col;
		uint16_t src_reg;
	};
	std::vector<DeferredStore> deferred_stores;

	auto emit_trap_if = [&](LLVMValueRef cond, int32_t status_code, uint32_t pc) {
		LLVMBasicBlockRef bb_fail = l_bb_append_v(fn, "trap.%u.fail", pc);
		LLVMBasicBlockRef bb_ok = l_bb_append_v(fn, "trap.%u.ok", pc);
		LLVMBuildCondBr(b, cond, bb_fail, bb_ok);
		LLVMPositionBuilderAtEnd(b, bb_fail);
		LLVMBuildStore(b, LLVMConstInt(i32, status_code, 0), err_code_p);
		LLVMBuildStore(b, v_row, err_row_p);
		LLVMBuildStore(b, LLVMConstInt(i32, pc, 0), err_step_p);
		LLVMBuildBr(b, bb_err_trap);
		LLVMPositionBuilderAtEnd(b, bb_ok);
	};

	/* 100% PIC inline German-String (16B YaapStringView) constant predicate emitter */
	auto emit_str_const12_pred = [&](const YaapMicroInstABI &inst, uint32_t pc) {
		const uint32_t c = inst.imm_u32;
		const uint32_t clen = static_cast<uint32_t>(inst.flags & 0x7Fu);
		const bool is_ne = (inst.op != YAAP_MICRO_STR_PREFIX_CONST12) && ((inst.flags & 0x80u) != 0);
		const uint32_t pat_pref32 =
			static_cast<uint32_t>(inst.src0_reg) | (static_cast<uint32_t>(inst.src1_reg) << 16);
		const uint64_t pat_tail64 = static_cast<uint64_t>(inst.imm_i64);

		/* 1. Resolve effective row index & validity for column c */
		LLVMValueRef eff_idx32 = v_row;
		LLVMValueRef col_valid = LLVMConstInt(i1, 1, 0);
		if (!dense_nonnull)
		{
			LLVMValueRef fl = in_flags[c];
			LLVMValueRef is_const = LLVMBuildICmp(
				b, LLVMIntNE,
				LLVMBuildAnd(b, fl, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_CONSTANT, 0), ""),
				LLVMConstInt(i16, 0, 0), "");
			LLVMValueRef is_dict = LLVMBuildICmp(
				b, LLVMIntNE,
				LLVMBuildAnd(b, fl, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_DICTIONARY, 0), ""),
				LLVMConstInt(i16, 0, 0), "");

			LLVMBasicBlockRef cur0 = LLVMGetInsertBlock(b);
			LLVMBasicBlockRef bb_d = l_bb_append_v(fn, "str.%u.d", pc);
			LLVMBasicBlockRef bb_id = l_bb_append_v(fn, "str.%u.id", pc);
			LLVMBuildCondBr(b, is_dict, bb_d, bb_id);

			LLVMPositionBuilderAtEnd(b, bb_d);
			LLVMValueRef dp = LLVMBuildGEP2(b, i16, in_dict[c], &v_row, 1, "");
			LLVMValueRef d_i = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, dp, ""), i32, "");
			LLVMBuildBr(b, bb_id);

			LLVMPositionBuilderAtEnd(b, bb_id);
			LLVMValueRef p_idx = LLVMBuildPhi(b, i32, "");
			LLVMValueRef ivs[2] = {v_row, d_i};
			LLVMBasicBlockRef ibs[2] = {cur0, bb_d};
			LLVMAddIncoming(p_idx, ivs, ibs, 2);
			eff_idx32 = LLVMBuildSelect(b, is_const, LLVMConstInt(i32, 0, 0), p_idx, "");

			LLVMValueRef all_v = LLVMBuildICmp(
				b, LLVMIntNE,
				LLVMBuildAnd(b, fl, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), ""),
				LLVMConstInt(i16, 0, 0), "");
			LLVMValueRef vm_null = LLVMBuildICmp(b, LLVMIntEQ, in_validity[c], LLVMConstPointerNull(ptr_i64), "");
			LLVMBasicBlockRef bb_vm = l_bb_append_v(fn, "str.%u.vm", pc);
			LLVMBasicBlockRef bb_vd = l_bb_append_v(fn, "str.%u.vd", pc);
			LLVMBuildCondBr(b, LLVMBuildOr(b, is_const, vm_null, ""), bb_vd, bb_vm);

			LLVMPositionBuilderAtEnd(b, bb_vm);
			LLVMValueRef wi = LLVMBuildLShr(b, eff_idx32, LLVMConstInt(i32, 6, 0), "");
			LLVMValueRef bi = LLVMBuildZExt(b, LLVMBuildAnd(b, eff_idx32, LLVMConstInt(i32, 63, 0), ""), i64, "");
			LLVMValueRef wd = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, in_validity[c], &wi, 1, ""), "");
			LLVMValueRef bok = LLVMBuildICmp(
				b, LLVMIntNE,
				LLVMBuildAnd(b, LLVMBuildLShr(b, wd, bi, ""), LLVMConstInt(i64, 1, 0), ""),
				LLVMConstInt(i64, 0, 0), "");
			LLVMBuildBr(b, bb_vd);

			LLVMPositionBuilderAtEnd(b, bb_vd);
			LLVMValueRef vphi = LLVMBuildPhi(b, i1, "");
			LLVMValueRef vvs[2] = {all_v, bok};
			LLVMBasicBlockRef vbs[2] = {bb_id, bb_vm};
			LLVMAddIncoming(vphi, vvs, vbs, 2);
			col_valid = vphi;
		}

		LLVMBasicBlockRef bb_eval = l_bb_append_v(fn, "str.%u.ev", pc);
		LLVMBasicBlockRef bb_done = l_bb_append_v(fn, "str.%u.dn", pc);
		LLVMBasicBlockRef bb_pre_eval = LLVMGetInsertBlock(b);
		if (dense_nonnull)
			LLVMBuildBr(b, bb_eval);
		else
			LLVMBuildCondBr(b, col_valid, bb_eval, bb_done);

		LLVMPositionBuilderAtEnd(b, bb_eval);
		LLVMValueRef idx64 = LLVMBuildZExt(b, eff_idx32, i64, "");
		LLVMValueRef byte_off = LLVMBuildShl(b, idx64, LLVMConstInt(i64, 4, 0), "");
		LLVMValueRef sv_ptr = LLVMBuildGEP2(b, i8, in_data[c], &byte_off, 1, "");
		LLVMValueRef w0 = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, sv_ptr, ptr_i64, ""), "sv_w0");

		auto check_tail_exact = [&](LLVMValueRef base_char_ptr) -> LLVMValueRef {
			/* Compare bytes [4 .. clen) with exact-width unaligned loads (zero OOB reads!) */
			uint8_t tbytes[8]{};
			std::memcpy(tbytes, &pat_tail64, 8);
			uint32_t off = 0;
			uint32_t rem = (clen > 4u) ? (clen - 4u) : 0u;
			LLVMValueRef ok = LLVMConstInt(i1, 1, 0);
			if (rem >= 4u)
			{
				uint32_t want32 = 0;
				std::memcpy(&want32, tbytes + off, 4);
				LLVMValueRef idx_c = LLVMConstInt(i64, 4u + off, 0);
				LLVMValueRef p = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, base_char_ptr, &idx_c, 1, ""), ptr_i32, "");
				LLVMValueRef ld = LLVMBuildLoad2(b, i32, p, "");
				LLVMSetAlignment(ld, 1);
				ok = LLVMBuildAnd(b, ok, LLVMBuildICmp(b, LLVMIntEQ, ld, LLVMConstInt(i32, want32, 0), ""), "");
				off += 4u;
				rem -= 4u;
			}
			if (rem >= 2u)
			{
				uint16_t want16 = 0;
				std::memcpy(&want16, tbytes + off, 2);
				LLVMValueRef idx_c = LLVMConstInt(i64, 4u + off, 0);
				LLVMValueRef p = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, base_char_ptr, &idx_c, 1, ""), ptr_i16, "");
				LLVMValueRef ld = LLVMBuildLoad2(b, i16, p, "");
				LLVMSetAlignment(ld, 1);
				ok = LLVMBuildAnd(b, ok, LLVMBuildICmp(b, LLVMIntEQ, ld, LLVMConstInt(i16, want16, 0), ""), "");
				off += 2u;
				rem -= 2u;
			}
			if (rem >= 1u)
			{
				LLVMValueRef idx_c = LLVMConstInt(i64, 4u + off, 0);
				LLVMValueRef p = LLVMBuildGEP2(b, i8, base_char_ptr, &idx_c, 1, "");
				LLVMValueRef ld = LLVMBuildLoad2(b, i8, p, "");
				ok = LLVMBuildAnd(b, ok, LLVMBuildICmp(b, LLVMIntEQ, ld, LLVMConstInt(i8, tbytes[off], 0), ""), "");
			}
			return ok;
		};

		auto resolve_char_data_ptr = [&](LLVMValueRef sr_len32) -> LLVMValueRef {
			LLVMValueRef off4 = LLVMConstInt(i64, 4, 0);
			LLVMValueRef inl_p = LLVMBuildGEP2(b, i8, sv_ptr, &off4, 1, "");
			LLVMValueRef off8 = LLVMConstInt(i64, 8, 0);
			LLVMValueRef ext_p = LLVMBuildLoad2(
				b, ptr_i8, LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, sv_ptr, &off8, 1, ""), ptr_ptr_i8, ""), "");
			LLVMValueRef is_inl = LLVMBuildICmp(b, LLVMIntULE, sr_len32, LLVMConstInt(i32, 12, 0), "");
			return LLVMBuildSelect(b, is_inl, inl_p, ext_p, "sv_data");
		};

		LLVMValueRef match_i1 = nullptr;
		if (inst.op == YAAP_MICRO_STR_EQ_CONST12)
		{
			const uint64_t target_w0 =
				static_cast<uint64_t>(clen) | (static_cast<uint64_t>(pat_pref32) << 32);
			LLVMValueRef eq0 = LLVMBuildICmp(b, LLVMIntEQ, w0, LLVMConstInt(i64, target_w0, 0), "");
			if (clen <= 4u)
			{
				match_i1 = eq0;
			}
			else
			{
				LLVMValueRef off8 = LLVMConstInt(i64, 8, 0);
				LLVMValueRef w1 = LLVMBuildLoad2(
					b, i64, LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, sv_ptr, &off8, 1, ""), ptr_i64, ""), "sv_w1");
				LLVMValueRef eq1 = LLVMBuildICmp(b, LLVMIntEQ, w1, LLVMConstInt(i64, pat_tail64, 0), "");
				match_i1 = LLVMBuildAnd(b, eq0, eq1, "");
			}
		}
		else if (inst.op == YAAP_MICRO_STR_PREFIX_CONST12)
		{
			if (clen == 0u)
			{
				match_i1 = LLVMConstInt(i1, 1, 0);
			}
			else
			{
				LLVMValueRef sr_len = LLVMBuildTrunc(b, w0, i32, "");
				LLVMValueRef sr_pref = LLVMBuildTrunc(b, LLVMBuildLShr(b, w0, LLVMConstInt(i64, 32, 0), ""), i32, "");
				const uint32_t pmask = (clen >= 4u) ? 0xFFFFFFFFu : ((1u << (clen * 8u)) - 1u);
				LLVMValueRef head_ok = LLVMBuildAnd(
					b,
					LLVMBuildICmp(b, LLVMIntUGE, sr_len, LLVMConstInt(i32, clen, 0), ""),
					LLVMBuildICmp(b, LLVMIntEQ,
								  LLVMBuildAnd(b, sr_pref, LLVMConstInt(i32, pmask, 0), ""),
								  LLVMConstInt(i32, pat_pref32 & pmask, 0), ""),
					"");
				if (clen <= 4u)
				{
					match_i1 = head_ok;
				}
				else
				{
					LLVMBasicBlockRef bb_h_from = LLVMGetInsertBlock(b);
					LLVMBasicBlockRef bb_tail = l_bb_append_v(fn, "str.%u.ptl", pc);
					LLVMBasicBlockRef bb_pmrg = l_bb_append_v(fn, "str.%u.pm", pc);
					LLVMBuildCondBr(b, head_ok, bb_tail, bb_pmrg);

					LLVMPositionBuilderAtEnd(b, bb_tail);
					LLVMValueRef dptr = resolve_char_data_ptr(sr_len);
					LLVMValueRef tok = check_tail_exact(dptr);
					LLVMBuildBr(b, bb_pmrg);

					LLVMPositionBuilderAtEnd(b, bb_pmrg);
					LLVMValueRef mp = LLVMBuildPhi(b, i1, "");
					LLVMValueRef mvs[2] = {LLVMConstInt(i1, 0, 0), tok};
					LLVMBasicBlockRef mbs[2] = {bb_h_from, bb_tail};
					LLVMAddIncoming(mp, mvs, mbs, 2);
					match_i1 = mp;
				}
			}
		}
		else /* YAAP_MICRO_STR_EQ_TRIM_CONST12 */
		{
			LLVMValueRef sr_len = LLVMBuildTrunc(b, w0, i32, "");
			LLVMValueRef sr_pref = LLVMBuildTrunc(b, LLVMBuildLShr(b, w0, LLVMConstInt(i64, 32, 0), ""), i32, "");
			const uint32_t pmask = (clen >= 4u) ? 0xFFFFFFFFu : (clen == 0u ? 0u : ((1u << (clen * 8u)) - 1u));
			LLVMValueRef head_ok = LLVMBuildICmp(b, LLVMIntUGE, sr_len, LLVMConstInt(i32, clen, 0), "");
			if (clen > 0u)
			{
				head_ok = LLVMBuildAnd(
					b, head_ok,
					LLVMBuildICmp(b, LLVMIntEQ,
								  LLVMBuildAnd(b, sr_pref, LLVMConstInt(i32, pmask, 0), ""),
								  LLVMConstInt(i32, pat_pref32 & pmask, 0), ""),
					"");
			}
			LLVMBasicBlockRef bb_h_from = LLVMGetInsertBlock(b);
			LLVMBasicBlockRef bb_chk = l_bb_append_v(fn, "str.%u.tc", pc);
			LLVMBasicBlockRef bb_sp_cond = l_bb_append_v(fn, "str.%u.sc", pc);
			LLVMBasicBlockRef bb_sp_body = l_bb_append_v(fn, "str.%u.sb", pc);
			LLVMBasicBlockRef bb_tmrg = l_bb_append_v(fn, "str.%u.tm", pc);
			LLVMBuildCondBr(b, head_ok, bb_chk, bb_tmrg);

			LLVMPositionBuilderAtEnd(b, bb_chk);
			LLVMValueRef dptr = resolve_char_data_ptr(sr_len);
			LLVMValueRef tok = (clen > 4u) ? check_tail_exact(dptr) : LLVMConstInt(i1, 1, 0);
			LLVMBasicBlockRef bb_chk_end = LLVMGetInsertBlock(b);
			LLVMBuildCondBr(b, tok, bb_sp_cond, bb_tmrg);

			LLVMPositionBuilderAtEnd(b, bb_sp_cond);
			LLVMValueRef sp_i = LLVMBuildPhi(b, i32, "sp_i");
			LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, sp_i, sr_len, ""), bb_sp_body, bb_tmrg);

			LLVMPositionBuilderAtEnd(b, bb_sp_body);
			LLVMValueRef sp_i64 = LLVMBuildZExt(b, sp_i, i64, "");
			LLVMValueRef ch = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, dptr, &sp_i64, 1, ""), "");
			LLVMValueRef is_sp = LLVMBuildICmp(b, LLVMIntEQ, ch, LLVMConstInt(i8, 0x20, 0), "");
			LLVMValueRef sp_next = LLVMBuildAdd(b, sp_i, LLVMConstInt(i32, 1, 0), "");
			LLVMBuildCondBr(b, is_sp, bb_sp_cond, bb_tmrg);
			{
				LLVMValueRef svs[2] = {LLVMConstInt(i32, clen, 0), sp_next};
				LLVMBasicBlockRef sbs[2] = {bb_chk_end, bb_sp_body};
				LLVMAddIncoming(sp_i, svs, sbs, 2);
			}

			LLVMPositionBuilderAtEnd(b, bb_tmrg);
			LLVMValueRef mp = LLVMBuildPhi(b, i1, "");
			LLVMValueRef mvs[4] = {
				LLVMConstInt(i1, 0, 0),
				LLVMConstInt(i1, 0, 0),
				LLVMConstInt(i1, 1, 0),
				LLVMConstInt(i1, 0, 0)
			};
			LLVMBasicBlockRef mbs[4] = {bb_h_from, bb_chk_end, bb_sp_cond, bb_sp_body};
			LLVMAddIncoming(mp, mvs, mbs, 4);
			match_i1 = mp;
		}

		if (is_ne)
			match_i1 = LLVMBuildNot(b, match_i1, "");
		LLVMValueRef res64 = LLVMBuildZExt(b, match_i1, i64, "");
		LLVMBasicBlockRef bb_eval_end = LLVMGetInsertBlock(b);
		LLVMBuildBr(b, bb_done);

		LLVMPositionBuilderAtEnd(b, bb_done);
		if (dense_nonnull)
		{
			set_reg(inst.dst_reg, res64, LLVMConstInt(i1, 1, 0));
		}
		else
		{
			LLVMValueRef rphi = LLVMBuildPhi(b, i64, "");
			LLVMValueRef rvs[2] = {LLVMConstInt(i64, 0, 0), res64};
			LLVMBasicBlockRef rbs[2] = {bb_pre_eval, bb_eval_end};
			LLVMAddIncoming(rphi, rvs, rbs, 2);
			set_reg(inst.dst_reg, rphi, col_valid);
		}
	};

	for (uint32_t pc = 0; pc < req->num_insts; ++pc)
	{
		if (has_jumps && jump_target_bb[pc] != nullptr)
		{
			if (LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(b)) == nullptr)
				LLVMBuildBr(b, jump_target_bb[pc]);
			LLVMPositionBuilderAtEnd(b, jump_target_bb[pc]);
		}

		const YaapMicroInstABI &inst = req->insts[pc];
		switch (static_cast<YaapMicroOpKind>(inst.op))
		{
			case YAAP_MICRO_CONST_I64:
			case YAAP_MICRO_CONST_F64:
				set_reg(inst.dst_reg,
						LLVMConstInt(i64, static_cast<uint64_t>(inst.imm_i64), 1),
						LLVMConstInt(i1, 1, 0));
				break;
			case YAAP_MICRO_CONST_I32:
				set_reg(inst.dst_reg,
						LLVMConstInt(i64, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(inst.imm_i64))), 1),
						LLVMConstInt(i1, 1, 0));
				break;
			case YAAP_MICRO_CONST_I16:
				set_reg(inst.dst_reg,
						LLVMConstInt(i64, static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(inst.imm_i64))), 1),
						LLVMConstInt(i1, 1, 0));
				break;
			case YAAP_MICRO_CONST_U8:
				set_reg(inst.dst_reg,
						LLVMConstInt(i64, static_cast<uint64_t>(inst.imm_i64 & 0xFF), 0),
						LLVMConstInt(i1, 1, 0));
				break;
			case YAAP_MICRO_CONST_NULL:
				set_reg(inst.dst_reg, LLVMConstInt(i64, 0, 0), LLVMConstInt(i1, 0, 0));
				break;
			case YAAP_MICRO_COPY_REG:
				set_reg(inst.dst_reg, get_val(inst.src0_reg), get_valid(inst.src0_reg));
				break;
			case YAAP_MICRO_LOAD_PARAM_I64:
			case YAAP_MICRO_LOAD_PARAM_I32:
			case YAAP_MICRO_LOAD_PARAM_I16:
			case YAAP_MICRO_LOAD_PARAM_F64:
			case YAAP_MICRO_LOAD_PARAM_U8:
				set_reg(inst.dst_reg, hoisted_param_val[pc], hoisted_param_valid[pc]);
				break;
			case YAAP_MICRO_LOAD_COL_I64:
			case YAAP_MICRO_LOAD_COL_I32:
			case YAAP_MICRO_LOAD_COL_I16:
			case YAAP_MICRO_LOAD_COL_F64:
			case YAAP_MICRO_LOAD_COL_U8:
			{
				const uint32_t c = inst.imm_u32;
				const uint8_t ek =
					(inst.op == YAAP_MICRO_LOAD_COL_I32) ? 1 :
					(inst.op == YAAP_MICRO_LOAD_COL_F64) ? 2 :
					(inst.op == YAAP_MICRO_LOAD_COL_U8)  ? 3 :
					(inst.op == YAAP_MICRO_LOAD_COL_I16) ? 4 : 0;
				LLVMValueRef lv = nullptr, lk = nullptr;
				emit_slice_load_i64(b, lc, fn, pc, dense_nonnull,
									in_data[c], in_validity[c], in_dict[c], in_flags[c],
									v_row, ek, &lv, &lk);
				set_reg(inst.dst_reg, lv, lk);
				break;
			}
			case YAAP_MICRO_STR_PREFIX_CONST12:
			case YAAP_MICRO_STR_EQ_CONST12:
			case YAAP_MICRO_STR_EQ_TRIM_CONST12:
				emit_str_const12_pred(inst, pc);
				break;
			case YAAP_MICRO_ADD_CHECKED_I64:
			case YAAP_MICRO_SUB_CHECKED_I64:
			case YAAP_MICRO_MUL_CHECKED_I64:
			{
				const char *intr_name =
					(inst.op == YAAP_MICRO_ADD_CHECKED_I64) ? "llvm.sadd.with.overflow.i64" :
					(inst.op == YAAP_MICRO_SUB_CHECKED_I64) ? "llvm.ssub.with.overflow.i64" :
															  "llvm.smul.with.overflow.i64";
				LLVMTypeRef intr_ty = nullptr;
				LLVMValueRef intr_fn = get_or_declare_i64_ovf_intrinsic(mod, lc, intr_name, &intr_ty);
				LLVMValueRef args[2] = {get_val(inst.src0_reg), get_val(inst.src1_reg)};
				LLVMValueRef res = l_call(b, intr_ty, intr_fn, args, 2, "ovf64");
				LLVMValueRef val = LLVMBuildExtractValue(b, res, 0, "");
				LLVMValueRef ovf = LLVMBuildExtractValue(b, res, 1, "");
				LLVMValueRef both_valid = LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), "");
				set_reg(inst.dst_reg, val, both_valid);
				emit_trap_if(LLVMBuildAnd(b, both_valid, ovf, ""), YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, pc);
				break;
			}
			case YAAP_MICRO_ADD_CHECKED_I32:
			case YAAP_MICRO_SUB_CHECKED_I32:
			case YAAP_MICRO_MUL_CHECKED_I32:
			{
				const char *intr_name =
					(inst.op == YAAP_MICRO_ADD_CHECKED_I32) ? "llvm.sadd.with.overflow.i32" :
					(inst.op == YAAP_MICRO_SUB_CHECKED_I32) ? "llvm.ssub.with.overflow.i32" :
															  "llvm.smul.with.overflow.i32";
				LLVMTypeRef intr_ty = nullptr;
				LLVMValueRef intr_fn = get_or_declare_i32_ovf_intrinsic(mod, lc, intr_name, &intr_ty);
				LLVMValueRef a32 = LLVMBuildTrunc(b, get_val(inst.src0_reg), i32, "");
				LLVMValueRef b32 = LLVMBuildTrunc(b, get_val(inst.src1_reg), i32, "");
				LLVMValueRef args[2] = {a32, b32};
				LLVMValueRef res = l_call(b, intr_ty, intr_fn, args, 2, "ovf32");
				LLVMValueRef val32 = LLVMBuildExtractValue(b, res, 0, "");
				LLVMValueRef ovf = LLVMBuildExtractValue(b, res, 1, "");
				LLVMValueRef both_valid = LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), "");
				set_reg(inst.dst_reg, LLVMBuildSExt(b, val32, i64, ""), both_valid);
				emit_trap_if(LLVMBuildAnd(b, both_valid, ovf, ""), YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, pc);
				break;
			}
			case YAAP_MICRO_ADD_CHECKED_I16:
			case YAAP_MICRO_SUB_CHECKED_I16:
			case YAAP_MICRO_MUL_CHECKED_I16:
			{
				const char *intr_name =
					(inst.op == YAAP_MICRO_ADD_CHECKED_I16) ? "llvm.sadd.with.overflow.i16" :
					(inst.op == YAAP_MICRO_SUB_CHECKED_I16) ? "llvm.ssub.with.overflow.i16" :
															  "llvm.smul.with.overflow.i16";
				LLVMTypeRef intr_ty = nullptr;
				LLVMValueRef intr_fn = get_or_declare_i16_ovf_intrinsic(mod, lc, intr_name, &intr_ty);
				LLVMValueRef a16 = LLVMBuildTrunc(b, get_val(inst.src0_reg), i16, "");
				LLVMValueRef b16 = LLVMBuildTrunc(b, get_val(inst.src1_reg), i16, "");
				LLVMValueRef args[2] = {a16, b16};
				LLVMValueRef res = l_call(b, intr_ty, intr_fn, args, 2, "ovf16");
				LLVMValueRef val16 = LLVMBuildExtractValue(b, res, 0, "");
				LLVMValueRef ovf = LLVMBuildExtractValue(b, res, 1, "");
				LLVMValueRef both_valid = LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), "");
				set_reg(inst.dst_reg, LLVMBuildSExt(b, val16, i64, ""), both_valid);
				emit_trap_if(LLVMBuildAnd(b, both_valid, ovf, ""), YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, pc);
				break;
			}
			case YAAP_MICRO_NEG_CHECKED_I64:
			case YAAP_MICRO_NEG_CHECKED_I32:
			{
				const bool is32 = (inst.op == YAAP_MICRO_NEG_CHECKED_I32);
				LLVMValueRef v0 = get_val(inst.src0_reg);
				LLVMValueRef k0 = get_valid(inst.src0_reg);
				if (is32)
				{
					LLVMTypeRef intr_ty = nullptr;
					LLVMValueRef intr_fn = get_or_declare_i32_ovf_intrinsic(mod, lc, "llvm.ssub.with.overflow.i32", &intr_ty);
					LLVMValueRef args[2] = {LLVMConstInt(i32, 0, 0), LLVMBuildTrunc(b, v0, i32, "")};
					LLVMValueRef res = l_call(b, intr_ty, intr_fn, args, 2, "neg32");
					set_reg(inst.dst_reg, LLVMBuildSExt(b, LLVMBuildExtractValue(b, res, 0, ""), i64, ""), k0);
					emit_trap_if(LLVMBuildAnd(b, k0, LLVMBuildExtractValue(b, res, 1, ""), ""),
								 YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, pc);
				}
				else
				{
					LLVMTypeRef intr_ty = nullptr;
					LLVMValueRef intr_fn = get_or_declare_i64_ovf_intrinsic(mod, lc, "llvm.ssub.with.overflow.i64", &intr_ty);
					LLVMValueRef args[2] = {LLVMConstInt(i64, 0, 0), v0};
					LLVMValueRef res = l_call(b, intr_ty, intr_fn, args, 2, "neg64");
					set_reg(inst.dst_reg, LLVMBuildExtractValue(b, res, 0, ""), k0);
					emit_trap_if(LLVMBuildAnd(b, k0, LLVMBuildExtractValue(b, res, 1, ""), ""),
								 YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, pc);
				}
				break;
			}
			case YAAP_MICRO_NEG_F64:
			{
				LLVMValueRef fv = LLVMBuildBitCast(b, get_val(inst.src0_reg), f64, "");
				set_reg(inst.dst_reg, LLVMBuildBitCast(b, LLVMBuildFNeg(b, fv, ""), i64, ""), get_valid(inst.src0_reg));
				break;
			}
			case YAAP_MICRO_DIV_CHECKED_I64:
			case YAAP_MICRO_DIV_CHECKED_I32:
			case YAAP_MICRO_DIV_CHECKED_I16:
			{
				const bool is16 = (inst.op == YAAP_MICRO_DIV_CHECKED_I16);
				const bool is32 = (inst.op == YAAP_MICRO_DIV_CHECKED_I32);
				LLVMTypeRef it = is16 ? i16 : (is32 ? i32 : i64);
				LLVMValueRef raw_l = get_val(inst.src0_reg);
				LLVMValueRef raw_r = get_val(inst.src1_reg);
				LLVMValueRef lhs = (is16 || is32) ? LLVMBuildTrunc(b, raw_l, it, "") : raw_l;
				LLVMValueRef rhs = (is16 || is32) ? LLVMBuildTrunc(b, raw_r, it, "") : raw_r;
				LLVMValueRef both_valid = LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), "");

				LLVMBasicBlockRef cur_bb = LLVMGetInsertBlock(b);
				LLVMBasicBlockRef bb_chk0 = l_bb_append_v(fn, "div.%u.chk0", pc);
				LLVMBasicBlockRef bb_zero = l_bb_append_v(fn, "div.%u.zero", pc);
				LLVMBasicBlockRef bb_chkmin = l_bb_append_v(fn, "div.%u.chkmin", pc);
				LLVMBasicBlockRef bb_ovf = l_bb_append_v(fn, "div.%u.ovf", pc);
				LLVMBasicBlockRef bb_exec = l_bb_append_v(fn, "div.%u.exec", pc);
				LLVMBasicBlockRef bb_done = l_bb_append_v(fn, "div.%u.done", pc);

				LLVMBuildCondBr(b, both_valid, bb_chk0, bb_done);
				LLVMPositionBuilderAtEnd(b, bb_chk0);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, rhs, LLVMConstInt(it, 0, 0), ""), bb_zero, bb_chkmin);

				LLVMPositionBuilderAtEnd(b, bb_zero);
				LLVMBuildStore(b, LLVMConstInt(i32, YAAP_JIT_STATUS_DIVISION_BY_ZERO, 0), err_code_p);
				LLVMBuildStore(b, v_row, err_row_p);
				LLVMBuildStore(b, LLVMConstInt(i32, pc, 0), err_step_p);
				LLVMBuildBr(b, bb_err_trap);

				LLVMPositionBuilderAtEnd(b, bb_chkmin);
				LLVMValueRef min_c = is16
					? LLVMConstInt(i16, static_cast<uint64_t>(static_cast<uint16_t>(INT16_MIN)), 1)
					: (is32
						? LLVMConstInt(i32, static_cast<uint64_t>(static_cast<uint32_t>(INT32_MIN)), 1)
						: LLVMConstInt(i64, static_cast<uint64_t>(INT64_MIN), 1));
				LLVMValueRef neg1 = LLVMConstInt(it, static_cast<uint64_t>(-1), 1);
				LLVMBuildCondBr(b,
					LLVMBuildAnd(b, LLVMBuildICmp(b, LLVMIntEQ, lhs, min_c, ""),
									LLVMBuildICmp(b, LLVMIntEQ, rhs, neg1, ""), ""),
					bb_ovf, bb_exec);

				LLVMPositionBuilderAtEnd(b, bb_ovf);
				LLVMBuildStore(b, LLVMConstInt(i32, YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, 0), err_code_p);
				LLVMBuildStore(b, v_row, err_row_p);
				LLVMBuildStore(b, LLVMConstInt(i32, pc, 0), err_step_p);
				LLVMBuildBr(b, bb_err_trap);

				LLVMPositionBuilderAtEnd(b, bb_exec);
				LLVMValueRef q = LLVMBuildSDiv(b, lhs, rhs, "quot");
				LLVMValueRef q64 = (is16 || is32) ? LLVMBuildSExt(b, q, i64, "") : q;
				LLVMBuildBr(b, bb_done);

				LLVMPositionBuilderAtEnd(b, bb_done);
				LLVMValueRef q_phi = LLVMBuildPhi(b, i64, "div_val");
				LLVMValueRef q_vals[2] = {LLVMConstInt(i64, 0, 0), q64};
				LLVMBasicBlockRef q_bbs[2] = {cur_bb, bb_exec};
				LLVMAddIncoming(q_phi, q_vals, q_bbs, 2);
				set_reg(inst.dst_reg, q_phi, both_valid);
				break;
			}
			case YAAP_MICRO_ADD_F64:
			case YAAP_MICRO_SUB_F64:
			case YAAP_MICRO_MUL_F64:
			case YAAP_MICRO_DIV_F64:
			{
				LLVMValueRef a = LLVMBuildBitCast(b, get_val(inst.src0_reg), f64, "");
				LLVMValueRef c = LLVMBuildBitCast(b, get_val(inst.src1_reg), f64, "");
				LLVMValueRef both_valid = LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), "");
				LLVMValueRef r = nullptr;
				if (inst.op == YAAP_MICRO_ADD_F64)      r = LLVMBuildFAdd(b, a, c, "fadd");
				else if (inst.op == YAAP_MICRO_SUB_F64) r = LLVMBuildFSub(b, a, c, "fsub");
				else if (inst.op == YAAP_MICRO_MUL_F64) r = LLVMBuildFMul(b, a, c, "fmul");
				else
				{
					/* Check division by zero on active valid rows */
					LLVMValueRef is_z = LLVMBuildFCmp(b, LLVMRealOEQ, c, LLVMConstReal(f64, 0.0), "");
					emit_trap_if(LLVMBuildAnd(b, both_valid, is_z, ""), YAAP_JIT_STATUS_DIVISION_BY_ZERO, pc);
					r = LLVMBuildFDiv(b, a, c, "fdiv");
				}
				set_reg(inst.dst_reg, LLVMBuildBitCast(b, r, i64, ""), both_valid);
				break;
			}
			case YAAP_MICRO_DEC_MUL_RESCALE_I64:
			{
				/* i128 product with optional divisor rescale (imm_i64 >= 1) and i64 range check */
				LLVMValueRef a128 = LLVMBuildSExt(b, get_val(inst.src0_reg), i128, "");
				LLVMValueRef b128 = LLVMBuildSExt(b, get_val(inst.src1_reg), i128, "");
				LLVMValueRef prod = LLVMBuildMul(b, a128, b128, "dec_prod");
				if (inst.imm_i64 > 1)
				{
					LLVMValueRef div128 = LLVMConstInt(i128, static_cast<uint64_t>(inst.imm_i64), 0);
					prod = LLVMBuildSDiv(b, prod, div128, "dec_rescaled");
				}
				LLVMValueRef trunc64 = LLVMBuildTrunc(b, prod, i64, "dec64");
				LLVMValueRef back128 = LLVMBuildSExt(b, trunc64, i128, "");
				LLVMValueRef ovf = LLVMBuildICmp(b, LLVMIntNE, prod, back128, "dec_ovf");
				LLVMValueRef both_valid = LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), "");
				set_reg(inst.dst_reg, trunc64, both_valid);
				emit_trap_if(LLVMBuildAnd(b, both_valid, ovf, ""), YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, pc);
				break;
			}
			case YAAP_MICRO_CMP_GE_I64:
			case YAAP_MICRO_CMP_LE_I64:
			{
				LLVMIntPredicate pred = (inst.op == YAAP_MICRO_CMP_GE_I64) ? LLVMIntSGE : LLVMIntSLE;
				LLVMValueRef cmp = LLVMBuildICmp(b, pred, get_val(inst.src0_reg), get_val(inst.src1_reg), "cmp");
				set_reg(inst.dst_reg,
						LLVMBuildZExt(b, cmp, i64, ""),
						LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), ""));
				break;
			}
			case YAAP_MICRO_CMP_I64:
			case YAAP_MICRO_CMP_I32:
			case YAAP_MICRO_CMP_I16:
			case YAAP_MICRO_CMP_U8:
			{
				const bool is_u = (inst.op == YAAP_MICRO_CMP_U8);
				LLVMIntPredicate pred = micro_cmp_to_llvm_int_pred(inst.flags, is_u);
				LLVMValueRef cmp = LLVMBuildICmp(b, pred, get_val(inst.src0_reg), get_val(inst.src1_reg), "cmp");
				set_reg(inst.dst_reg,
						LLVMBuildZExt(b, cmp, i64, ""),
						LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), ""));
				break;
			}
			case YAAP_MICRO_CMP_F64:
			{
				LLVMValueRef a = LLVMBuildBitCast(b, get_val(inst.src0_reg), f64, "");
				LLVMValueRef c = LLVMBuildBitCast(b, get_val(inst.src1_reg), f64, "");
				LLVMValueRef cmp = LLVMBuildFCmp(b, micro_cmp_to_llvm_real_pred(inst.flags), a, c, "fcmp");
				set_reg(inst.dst_reg,
						LLVMBuildZExt(b, cmp, i64, ""),
						LLVMBuildAnd(b, get_valid(inst.src0_reg), get_valid(inst.src1_reg), ""));
				break;
			}
			case YAAP_MICRO_BOOL_AND:
			{
				/* SQL 3-valued AND: FALSE AND NULL => FALSE; TRUE AND TRUE => TRUE; else NULL */
				LLVMValueRef v0 = LLVMBuildICmp(b, LLVMIntNE, get_val(inst.src0_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef v1 = LLVMBuildICmp(b, LLVMIntNE, get_val(inst.src1_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef k0 = get_valid(inst.src0_reg);
				LLVMValueRef k1 = get_valid(inst.src1_reg);
				LLVMValueRef f0 = LLVMBuildAnd(b, k0, LLVMBuildNot(b, v0, ""), "");
				LLVMValueRef f1 = LLVMBuildAnd(b, k1, LLVMBuildNot(b, v1, ""), "");
				LLVMValueRef any_false = LLVMBuildOr(b, f0, f1, "");
				LLVMValueRef both_true = LLVMBuildAnd(b, LLVMBuildAnd(b, k0, v0, ""), LLVMBuildAnd(b, k1, v1, ""), "");
				set_reg(inst.dst_reg,
						LLVMBuildZExt(b, both_true, i64, ""),
						LLVMBuildOr(b, any_false, both_true, ""));
				break;
			}
			case YAAP_MICRO_BOOL_OR:
			{
				/* SQL 3-valued OR: TRUE OR NULL => TRUE; FALSE OR FALSE => FALSE; else NULL */
				LLVMValueRef v0 = LLVMBuildICmp(b, LLVMIntNE, get_val(inst.src0_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef v1 = LLVMBuildICmp(b, LLVMIntNE, get_val(inst.src1_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef k0 = get_valid(inst.src0_reg);
				LLVMValueRef k1 = get_valid(inst.src1_reg);
				LLVMValueRef t0 = LLVMBuildAnd(b, k0, v0, "");
				LLVMValueRef t1 = LLVMBuildAnd(b, k1, v1, "");
				LLVMValueRef any_true = LLVMBuildOr(b, t0, t1, "");
				LLVMValueRef both_false = LLVMBuildAnd(
					b, LLVMBuildAnd(b, k0, LLVMBuildNot(b, v0, ""), ""),
					LLVMBuildAnd(b, k1, LLVMBuildNot(b, v1, ""), ""), "");
				set_reg(inst.dst_reg,
						LLVMBuildZExt(b, any_true, i64, ""),
						LLVMBuildOr(b, any_true, both_false, ""));
				break;
			}
			case YAAP_MICRO_BOOL_NOT:
			{
				LLVMValueRef is_z = LLVMBuildICmp(b, LLVMIntEQ, get_val(inst.src0_reg), LLVMConstInt(i64, 0, 0), "");
				set_reg(inst.dst_reg, LLVMBuildZExt(b, is_z, i64, ""), get_valid(inst.src0_reg));
				break;
			}
			case YAAP_MICRO_IS_NULL:
				set_reg(inst.dst_reg,
						LLVMBuildZExt(b, LLVMBuildNot(b, get_valid(inst.src0_reg), ""), i64, ""),
						LLVMConstInt(i1, 1, 0));
				break;
			case YAAP_MICRO_IS_NOT_NULL:
				set_reg(inst.dst_reg,
						LLVMBuildZExt(b, get_valid(inst.src0_reg), i64, ""),
						LLVMConstInt(i1, 1, 0));
				break;
			case YAAP_MICRO_IS_FALSE:
			{
				LLVMValueRef is_z = LLVMBuildICmp(b, LLVMIntEQ, get_val(inst.src0_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef is_f = LLVMBuildAnd(b, get_valid(inst.src0_reg), is_z, "");
				set_reg(inst.dst_reg, LLVMBuildZExt(b, is_f, i64, ""), LLVMConstInt(i1, 1, 0));
				break;
			}
			case YAAP_MICRO_IS_NOT_FALSE:
			{
				LLVMValueRef is_z = LLVMBuildICmp(b, LLVMIntEQ, get_val(inst.src0_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef is_f = LLVMBuildAnd(b, get_valid(inst.src0_reg), is_z, "");
				set_reg(inst.dst_reg, LLVMBuildZExt(b, LLVMBuildNot(b, is_f, ""), i64, ""), LLVMConstInt(i1, 1, 0));
				break;
			}
			case YAAP_MICRO_CAST_I32_TO_I64:
				/* Already sign-extended in reg_val */
				set_reg(inst.dst_reg, get_val(inst.src0_reg), get_valid(inst.src0_reg));
				break;
			case YAAP_MICRO_CAST_I64_TO_I32:
			{
				LLVMValueRef v = get_val(inst.src0_reg);
				LLVMValueRef k = get_valid(inst.src0_reg);
				LLVMValueRef lo = LLVMBuildICmp(b, LLVMIntSLT, v, LLVMConstInt(i64, static_cast<uint64_t>(INT32_MIN), 1), "");
				LLVMValueRef hi = LLVMBuildICmp(b, LLVMIntSGT, v, LLVMConstInt(i64, static_cast<uint64_t>(INT32_MAX), 1), "");
				emit_trap_if(LLVMBuildAnd(b, k, LLVMBuildOr(b, lo, hi, ""), ""),
							 YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, pc);
				set_reg(inst.dst_reg, v, k);
				break;
			}
			case YAAP_MICRO_CAST_I32_TO_F64:
			case YAAP_MICRO_CAST_I64_TO_F64:
			{
				LLVMValueRef fv = LLVMBuildSIToFP(b, get_val(inst.src0_reg), f64, "");
				set_reg(inst.dst_reg, LLVMBuildBitCast(b, fv, i64, ""), get_valid(inst.src0_reg));
				break;
			}
			case YAAP_MICRO_CAST_I64_SCALE:
			{
				LLVMValueRef v = get_val(inst.src0_reg);
				LLVMValueRef k = get_valid(inst.src0_reg);
				if (inst.imm_i64 > 1)
				{
					LLVMTypeRef intr_ty = nullptr;
					LLVMValueRef intr_fn = get_or_declare_i64_ovf_intrinsic(mod, lc, "llvm.smul.with.overflow.i64", &intr_ty);
					LLVMValueRef args[2] = {v, LLVMConstInt(i64, static_cast<uint64_t>(inst.imm_i64), 1)};
					LLVMValueRef res = l_call(b, intr_ty, intr_fn, args, 2, "scale_ovf");
					set_reg(inst.dst_reg, LLVMBuildExtractValue(b, res, 0, ""), k);
					emit_trap_if(LLVMBuildAnd(b, k, LLVMBuildExtractValue(b, res, 1, ""), ""),
								 YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE, pc);
				}
				else if (inst.imm_i64 < -1)
				{
					set_reg(inst.dst_reg,
							LLVMBuildSDiv(b, v, LLVMConstInt(i64, static_cast<uint64_t>(-inst.imm_i64), 1), ""),
							k);
				}
				else
				{
					set_reg(inst.dst_reg, v, k);
				}
				break;
			}
			case YAAP_MICRO_JUMP:
			{
				LLVMBuildBr(b, jump_target_bb[inst.imm_u32]);
				if (pc + 1u < req->num_insts && jump_target_bb[pc + 1u] == nullptr)
					LLVMPositionBuilderAtEnd(b, l_bb_append_v(fn, "unreach.%u", pc));
				break;
			}
			case YAAP_MICRO_JUMP_IF_NOT_TRUE:
			{
				LLVMValueRef nz = LLVMBuildICmp(b, LLVMIntNE, get_val(inst.src0_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef is_true = LLVMBuildAnd(b, get_valid(inst.src0_reg), nz, "");
				LLVMBasicBlockRef bb_fall = l_bb_append_v(fn, "jnt.%u.f", pc);
				LLVMBuildCondBr(b, is_true, bb_fall, jump_target_bb[inst.imm_u32]);
				LLVMPositionBuilderAtEnd(b, bb_fall);
				break;
			}
			case YAAP_MICRO_JUMP_IF_VALID:
			{
				LLVMBasicBlockRef bb_fall = l_bb_append_v(fn, "jv.%u.f", pc);
				LLVMBuildCondBr(b, get_valid(inst.src0_reg), jump_target_bb[inst.imm_u32], bb_fall);
				LLVMPositionBuilderAtEnd(b, bb_fall);
				break;
			}
			case YAAP_MICRO_JUMP_IF_BOOL_DONE:
			{
				const bool is_or = (inst.flags != 0);
				LLVMValueRef v0 = LLVMBuildICmp(b, LLVMIntNE, get_val(inst.dst_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef v1 = LLVMBuildICmp(b, LLVMIntNE, get_val(inst.src0_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef k0 = get_valid(inst.dst_reg);
				LLVMValueRef k1 = get_valid(inst.src0_reg);
				LLVMValueRef new_val = nullptr;
				LLVMValueRef new_valid = nullptr;
				LLVMValueRef done_cond = nullptr;
				if (is_or)
				{
					LLVMValueRef t0 = LLVMBuildAnd(b, k0, v0, "");
					LLVMValueRef t1 = LLVMBuildAnd(b, k1, v1, "");
					LLVMValueRef any_t = LLVMBuildOr(b, t0, t1, "");
					LLVMValueRef both_f = LLVMBuildAnd(
						b, LLVMBuildAnd(b, k0, LLVMBuildNot(b, v0, ""), ""),
						LLVMBuildAnd(b, k1, LLVMBuildNot(b, v1, ""), ""), "");
					new_val = LLVMBuildZExt(b, any_t, i64, "");
					new_valid = LLVMBuildOr(b, any_t, both_f, "");
					done_cond = any_t;
				}
				else
				{
					LLVMValueRef f0 = LLVMBuildAnd(b, k0, LLVMBuildNot(b, v0, ""), "");
					LLVMValueRef f1 = LLVMBuildAnd(b, k1, LLVMBuildNot(b, v1, ""), "");
					LLVMValueRef any_f = LLVMBuildOr(b, f0, f1, "");
					LLVMValueRef both_t = LLVMBuildAnd(
						b, LLVMBuildAnd(b, k0, v0, ""), LLVMBuildAnd(b, k1, v1, ""), "");
					new_val = LLVMBuildZExt(b, both_t, i64, "");
					new_valid = LLVMBuildOr(b, any_f, both_t, "");
					done_cond = any_f;
				}
				set_reg(inst.dst_reg, new_val, new_valid);
				LLVMBasicBlockRef bb_fall = l_bb_append_v(fn, "jbd.%u.f", pc);
				LLVMBuildCondBr(b, done_cond, jump_target_bb[inst.imm_u32], bb_fall);
				LLVMPositionBuilderAtEnd(b, bb_fall);
				break;
			}
			case YAAP_MICRO_FILTER_KEEP_IF:
			{
				/* Early short-circuit: rejected rows immediately jump to loop.latch,
				 * skipping any subsequent filter predicates or projection arithmetic! */
				LLVMValueRef nz = LLVMBuildICmp(b, LLVMIntNE, get_val(inst.src0_reg), LLVMConstInt(i64, 0, 0), "");
				LLVMValueRef pass = LLVMBuildAnd(b, get_valid(inst.src0_reg), nz, "pred_pass");
				LLVMBasicBlockRef bb_keep = l_bb_append_v(fn, "flt.%u.keep", pc);
				LLVMBuildCondBr(b, pass, bb_keep, bb_latch);
				LLVMPositionBuilderAtEnd(b, bb_keep);
				break;
			}
			case YAAP_MICRO_STORE_COL_I64:
			case YAAP_MICRO_STORE_COL_I32:
			case YAAP_MICRO_STORE_COL_I16:
			case YAAP_MICRO_STORE_COL_F64:
			case YAAP_MICRO_STORE_COL_U8:
				deferred_stores.push_back(DeferredStore{inst.op, inst.imm_u32, inst.src0_reg});
				break;
		}
	}

	if (has_jumps && jump_target_bb[req->num_insts] != nullptr)
	{
		if (LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(b)) == nullptr)
			LLVMBuildBr(b, jump_target_bb[req->num_insts]);
		LLVMPositionBuilderAtEnd(b, jump_target_bb[req->num_insts]);
	}

	/* Row survived all filters: emit outputs & selection index (or fused Pre-Agg) */
	auto emit_deferred_stores_at = [&](LLVMValueRef write_pos, uint32_t tag_base) {
		for (const DeferredStore &ds : deferred_stores)
		{
			LLVMValueRef src_v = get_val(ds.src_reg);
			LLVMValueRef src_k = get_valid(ds.src_reg);
			if (ds.op == YAAP_MICRO_STORE_COL_I32)
			{
				LLVMValueRef bp = LLVMBuildBitCast(b, out_data[ds.out_col], ptr_i32, "");
				LLVMValueRef dp = LLVMBuildGEP2(b, i32, bp, &write_pos, 1, "");
				LLVMBuildStore(b, LLVMBuildTrunc(b, src_v, i32, ""), dp);
			}
			else if (ds.op == YAAP_MICRO_STORE_COL_I16)
			{
				LLVMValueRef bp = LLVMBuildBitCast(b, out_data[ds.out_col], ptr_i16, "");
				LLVMValueRef dp = LLVMBuildGEP2(b, i16, bp, &write_pos, 1, "");
				LLVMBuildStore(b, LLVMBuildTrunc(b, src_v, i16, ""), dp);
			}
			else if (ds.op == YAAP_MICRO_STORE_COL_U8)
			{
				LLVMValueRef dp = LLVMBuildGEP2(b, i8, out_data[ds.out_col], &write_pos, 1, "");
				LLVMBuildStore(b, LLVMBuildTrunc(b, src_v, i8, ""), dp);
			}
			else
			{
				LLVMValueRef bp = LLVMBuildBitCast(b, out_data[ds.out_col], ptr_i64, "");
				LLVMValueRef dp = LLVMBuildGEP2(b, i64, bp, &write_pos, 1, "");
				LLVMBuildStore(b, src_v, dp);
			}

			if (!dense_nonnull)
			{
				LLVMValueRef has_out_vm =
					LLVMBuildICmp(b, LLVMIntNE, out_validity[ds.out_col], LLVMConstPointerNull(ptr_i64), "");
				LLVMValueRef need_null_clear = LLVMBuildAnd(
					b, LLVMBuildNot(b, src_k, ""), has_out_vm, "need_null_clear");
				LLVMBasicBlockRef bb_set_null = l_bb_append_v(fn, "out.%u.%u.null", tag_base, ds.out_col);
				LLVMBasicBlockRef bb_after_null = l_bb_append_v(fn, "out.%u.%u.next", tag_base, ds.out_col);
				LLVMBuildCondBr(b, need_null_clear, bb_set_null, bb_after_null);

				LLVMPositionBuilderAtEnd(b, bb_set_null);
				LLVMValueRef w_idx = LLVMBuildLShr(b, write_pos, LLVMConstInt(i32, 6, 0), "");
				LLVMValueRef b_idx = LLVMBuildZExt(
					b, LLVMBuildAnd(b, write_pos, LLVMConstInt(i32, 63, 0), ""), i64, "");
				LLVMValueRef clear_mask =
					LLVMBuildNot(b, LLVMBuildShl(b, LLVMConstInt(i64, 1, 0), b_idx, ""), "");
				LLVMValueRef wp = LLVMBuildGEP2(b, i64, out_validity[ds.out_col], &w_idx, 1, "");
				LLVMValueRef old_w = LLVMBuildLoad2(b, i64, wp, "");
				LLVMBuildStore(b, LLVMBuildAnd(b, old_w, clear_mask, ""), wp);
				LLVMBuildBr(b, bb_after_null);

				LLVMPositionBuilderAtEnd(b, bb_after_null);
			}
		}
	};

	if (preagg == nullptr)
	{
		LLVMValueRef cur_out = LLVMBuildLoad2(b, i32, out_idx_p, "out_idx");
		LLVMValueRef write_pos = req->compact_output ? cur_out : v_row;
		emit_deferred_stores_at(write_pos, 0u);

		if (has_filter_inst)
		{
			LLVMBasicBlockRef bb_write_sel = l_bb_append_v(fn, "out.sel");
			LLVMBasicBlockRef bb_inc_out = l_bb_append_v(fn, "out.inc");
			LLVMBuildCondBr(b, v_has_sel_out, bb_write_sel, bb_inc_out);

			LLVMPositionBuilderAtEnd(b, bb_write_sel);
			LLVMValueRef sp = LLVMBuildGEP2(b, i16, v_sel_out, &cur_out, 1, "");
			LLVMBuildStore(b, LLVMBuildTrunc(b, v_row, i16, ""), sp);
			LLVMBuildBr(b, bb_inc_out);

			LLVMPositionBuilderAtEnd(b, bb_inc_out);
		}

		LLVMBuildStore(b, LLVMBuildAdd(b, cur_out, LLVMConstInt(i32, 1, 0), ""), out_idx_p);
		LLVMBuildBr(b, bb_latch);
	}
	else
	{
		/* Step 2 Fused Pre-Agg tail: read projected SSA registers directly without
		 * materializing intermediate columns into DataChunk on the fast path. */
		auto resolve_scalar_input = [&](uint8_t src_is_reg, uint16_t src_idx, uint8_t elem_kind,
										uint32_t tag_id, LLVMValueRef *out_v, LLVMValueRef *out_k) {
			if (src_is_reg != 0)
			{
				LLVMValueRef raw = get_val(src_idx);
				switch (elem_kind)
				{
					case 3: /* u8 */  *out_v = LLVMBuildAnd(b, raw, LLVMConstInt(i64, 0xFFULL, 0), ""); break;
					case 4: /* i16 */ *out_v = LLVMBuildSExt(b, LLVMBuildTrunc(b, raw, i16, ""), i64, ""); break;
					case 1: /* i32 */ *out_v = LLVMBuildSExt(b, LLVMBuildTrunc(b, raw, i32, ""), i64, ""); break;
					case 5: /* u32 */ *out_v = LLVMBuildAnd(b, raw, LLVMConstInt(i64, 0xFFFFFFFFULL, 0), ""); break;
					default:          *out_v = raw; break;
				}
				*out_k = get_valid(src_idx);
				return;
			}
			emit_slice_load_i64(b, lc, fn, tag_id, dense_nonnull,
								in_data[src_idx], in_validity[src_idx], in_dict[src_idx], in_flags[src_idx],
								v_row, elem_kind, out_v, out_k);
		};

		auto agg_phys_to_elem_kind = [](uint8_t input_phys) -> uint8_t {
			switch (static_cast<YaapAggJitInputPhys>(input_phys))
			{
				case YAAP_AGG_IN_UINT8:  return 3;
				case YAAP_AGG_IN_INT16:  return 4;
				case YAAP_AGG_IN_INT32:  return 1;
				case YAAP_AGG_IN_UINT32: return 5;
				default:                 return 0;
			}
		};

		auto emit_row_ptr_agg_updates = [&](LLVMValueRef v_rp, uint32_t tag_base) {
			for (uint16_t a = 0; a < preagg->num_aggs; ++a)
			{
				const YaapFusedAggSlotABI &agg = preagg->aggs[a];
				LLVMValueRef st_i8 = gep_byte_const(v_rp, agg.state_offset, "");
				if (agg.kind == YAAP_AGG_JIT_COUNT_STAR)
				{
					LLVMValueRef p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
					LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, p, ""), LLVMConstInt(i64, 1, 0), ""), p);
					continue;
				}

				LLVMValueRef val_i64 = nullptr;
				LLVMValueRef val_ok = nullptr;
				resolve_scalar_input(agg.src_is_reg, agg.src_idx, agg_phys_to_elem_kind(agg.input_phys),
									 tag_base + a, &val_i64, &val_ok);

				const bool need_null_guard = (!dense_nonnull || agg.src_is_reg != 0);
				LLVMBasicBlockRef bb_next = nullptr;
				if (need_null_guard)
				{
					LLVMBasicBlockRef bb_upd = l_bb_append_v(fn, "fpa.%u.a%u.u", tag_base, a);
					bb_next = l_bb_append_v(fn, "fpa.%u.a%u.n", tag_base, a);
					LLVMBuildCondBr(b, val_ok, bb_upd, bb_next);
					LLVMPositionBuilderAtEnd(b, bb_upd);
				}

				switch (static_cast<YaapAggJitKind>(agg.kind))
				{
					case YAAP_AGG_JIT_COUNT_NONNULL:
					{
						LLVMValueRef p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, p, ""), LLVMConstInt(i64, 1, 0), ""), p);
						break;
					}
					case YAAP_AGG_JIT_SUM_INT64:
					{
						LLVMValueRef sum_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
						LLVMValueRef cnt_p = LLVMBuildBitCast(b, gep_byte_const(v_rp, agg.state_offset + 8u, ""), ptr_i64, "");
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, sum_p, ""), val_i64, ""), sum_p);
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, cnt_p, ""), LLVMConstInt(i64, 1, 0), ""), cnt_p);
						break;
					}
					case YAAP_AGG_JIT_SUM_NUMERIC:
					case YAAP_AGG_JIT_AVG_NUMERIC:
					{
						LLVMValueRef acc_p = LLVMBuildBitCast(b, st_i8, ptr_i192, "");
						LLVMValueRef cur192 = LLVMBuildLoad2(b, i192, acc_p, "");
						LLVMSetAlignment(cur192, 8);
						LLVMValueRef next192 = LLVMBuildAdd(b, cur192, LLVMBuildSExt(b, val_i64, i192, ""), "");
						LLVMValueRef st_inst = LLVMBuildStore(b, next192, acc_p);
						LLVMSetAlignment(st_inst, 8);
						LLVMValueRef cnt_p = LLVMBuildBitCast(b, gep_byte_const(v_rp, agg.state_offset + 24u, ""), ptr_i64, "");
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, cnt_p, ""), LLVMConstInt(i64, 1, 0), ""), cnt_p);
						break;
					}
					case YAAP_AGG_JIT_MIN_INT64:
					case YAAP_AGG_JIT_MAX_INT64:
					{
						const bool is_max = (agg.kind == YAAP_AGG_JIT_MAX_INT64);
						LLVMValueRef val_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
						LLVMValueRef has_p = LLVMBuildBitCast(b, gep_byte_const(v_rp, agg.state_offset + 8u, ""), ptr_i64, "");
						LLVMValueRef cur = LLVMBuildLoad2(b, i64, val_p, "");
						LLVMValueRef has = LLVMBuildLoad2(b, i64, has_p, "");
						LLVMValueRef better = LLVMBuildICmp(b, is_max ? LLVMIntSGT : LLVMIntSLT, val_i64, cur, "");
						LLVMValueRef take = LLVMBuildOr(b, LLVMBuildICmp(b, LLVMIntEQ, has, LLVMConstInt(i64, 0, 0), ""), better, "");
						LLVMBuildStore(b, LLVMBuildSelect(b, take, val_i64, cur, ""), val_p);
						LLVMBuildStore(b, LLVMConstInt(i64, 1, 0), has_p);
						break;
					}
					case YAAP_AGG_JIT_MIN_NUMERIC:
					case YAAP_AGG_JIT_MAX_NUMERIC:
					{
						const bool is_max = (agg.kind == YAAP_AGG_JIT_MAX_NUMERIC);
						LLVMValueRef val_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
						LLVMValueRef cur = LLVMBuildLoad2(b, i64, val_p, "");
						LLVMValueRef sentinel = LLVMConstInt(i64, static_cast<uint64_t>(is_max ? INT64_MIN : INT64_MAX), 1);
						LLVMValueRef better = LLVMBuildICmp(b, is_max ? LLVMIntSGT : LLVMIntSLT, val_i64, cur, "");
						LLVMValueRef take = LLVMBuildOr(b, LLVMBuildICmp(b, LLVMIntEQ, cur, sentinel, ""), better, "");
						LLVMBuildStore(b, LLVMBuildSelect(b, take, val_i64, cur, ""), val_p);
						break;
					}
					default:
						break;
				}
				if (need_null_guard)
				{
					LLVMBuildBr(b, bb_next);
					LLVMPositionBuilderAtEnd(b, bb_next);
				}
			}
		};

		auto emit_add_matched_to_args = [&]() {
			LLVMValueRef mp = LLVMBuildBitCast(
				b, gep_byte_const(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, out_matched_rows), ""), ptr_i32, "");
			LLVMValueRef prev_m = LLVMBuildLoad2(b, i32, mp, "");
			LLVMValueRef cur_m = LLVMBuildLoad2(b, i32, out_idx_p, "");
			LLVMBuildStore(b, LLVMBuildAdd(b, prev_m, cur_m, ""), mp);
		};

		if (preagg->mode == YAAP_PREAGG_SINGLE_STATE)
		{
			for (uint16_t a = 0; a < preagg->num_aggs; ++a)
			{
				const YaapFusedAggSlotABI &agg = preagg->aggs[a];
				if (agg.kind == YAAP_AGG_JIT_COUNT_STAR)
				{
					LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, sng_cnt64_p[a], ""), LLVMConstInt(i64, 1, 0), ""), sng_cnt64_p[a]);
					continue;
				}
				LLVMValueRef val_i64 = nullptr, val_ok = nullptr;
				resolve_scalar_input(agg.src_is_reg, agg.src_idx, agg_phys_to_elem_kind(agg.input_phys),
									 3000u + a, &val_i64, &val_ok);
				const bool need_guard = (!dense_nonnull || agg.src_is_reg != 0);
				LLVMBasicBlockRef bb_next = nullptr;
				if (need_guard)
				{
					LLVMBasicBlockRef bb_u = l_bb_append_v(fn, "sng.a%u.u", a);
					bb_next = l_bb_append_v(fn, "sng.a%u.n", a);
					LLVMBuildCondBr(b, val_ok, bb_u, bb_next);
					LLVMPositionBuilderAtEnd(b, bb_u);
				}
				switch (static_cast<YaapAggJitKind>(agg.kind))
				{
					case YAAP_AGG_JIT_COUNT_NONNULL:
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, sng_cnt64_p[a], ""), LLVMConstInt(i64, 1, 0), ""), sng_cnt64_p[a]);
						break;
					case YAAP_AGG_JIT_SUM_INT64:
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, sng_val64_p[a], ""), val_i64, ""), sng_val64_p[a]);
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, sng_cnt64_p[a], ""), LLVMConstInt(i64, 1, 0), ""), sng_cnt64_p[a]);
						break;
					case YAAP_AGG_JIT_SUM_NUMERIC:
					case YAAP_AGG_JIT_AVG_NUMERIC:
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i192, sng_val192_p[a], ""), LLVMBuildSExt(b, val_i64, i192, ""), ""), sng_val192_p[a]);
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, sng_cnt64_p[a], ""), LLVMConstInt(i64, 1, 0), ""), sng_cnt64_p[a]);
						break;
					case YAAP_AGG_JIT_MIN_INT64:
					case YAAP_AGG_JIT_MIN_NUMERIC:
					case YAAP_AGG_JIT_MAX_INT64:
					case YAAP_AGG_JIT_MAX_NUMERIC:
					{
						const bool is_max = (agg.kind == YAAP_AGG_JIT_MAX_INT64 || agg.kind == YAAP_AGG_JIT_MAX_NUMERIC);
						LLVMValueRef cur = LLVMBuildLoad2(b, i64, sng_val64_p[a], "");
						LLVMValueRef has = LLVMBuildLoad2(b, i1, sng_has1_p[a], "");
						LLVMValueRef better = LLVMBuildICmp(b, is_max ? LLVMIntSGT : LLVMIntSLT, val_i64, cur, "");
						LLVMValueRef take = LLVMBuildOr(b, LLVMBuildNot(b, has, ""), better, "");
						LLVMBuildStore(b, LLVMBuildSelect(b, take, val_i64, cur, ""), sng_val64_p[a]);
						LLVMBuildStore(b, LLVMConstInt(i1, 1, 0), sng_has1_p[a]);
						break;
					}
					default: break;
				}
				if (need_guard)
				{
					LLVMBuildBr(b, bb_next);
					LLVMPositionBuilderAtEnd(b, bb_next);
				}
			}
			LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i32, out_idx_p, ""), LLVMConstInt(i32, 1, 0), ""), out_idx_p);
			LLVMBuildBr(b, bb_latch);
		}
		else if (preagg->mode == YAAP_PREAGG_PERFECT_HASH)
		{
			LLVMValueRef v_pf_key = LLVMConstInt(i32, 0, 0);
			for (uint16_t k = 0; k < preagg->num_group_keys; ++k)
			{
				const YaapFusedGroupKeyABI &gk = preagg->group_keys[k];
				LLVMValueRef kv = nullptr, kk = nullptr;
				resolve_scalar_input(gk.src_is_reg, gk.src_idx, 3 /* u8 */, 3500u + k, &kv, &kk);
				LLVMValueRef code32 = LLVMBuildTrunc(b, LLVMBuildAnd(b, kv, LLVMConstInt(i64, 0xFFULL, 0), ""), i32, "");
				if (preagg->check_perfect_key_nulls != 0 && (!dense_nonnull || gk.src_is_reg != 0))
					code32 = LLVMBuildSelect(b, kk, code32, LLVMConstInt(i32, 256u, 0), "");
				if (k == 0)
					v_pf_key = code32;
				else
					v_pf_key = LLVMBuildAdd(b, LLVMBuildMul(b, v_pf_key, LLVMConstInt(i32, 257u, 0), ""), code32, "");
			}
			LLVMValueRef cp = LLVMBuildGEP2(b, i32, v_perfect_tbl, &v_pf_key, 1, "");
			LLVMValueRef canon = LLVMBuildLoad2(b, i32, cp, "pf_canon");
			LLVMValueRef is_miss = LLVMBuildICmp(b, LLVMIntEQ, canon, LLVMConstInt(i32, 0xFFFFFFFFULL, 0), "pf_miss");

			LLVMBasicBlockRef bb_pf_miss = l_bb_append_v(fn, "pf.miss");
			LLVMBasicBlockRef bb_pf_hit = l_bb_append_v(fn, "pf.hit");
			LLVMBuildCondBr(b, is_miss, bb_pf_miss, bb_pf_hit);

			LLVMPositionBuilderAtEnd(b, bb_pf_miss);
			emit_deferred_stores_at(v_row, 900u);
			LLVMValueRef res_p = LLVMBuildBitCast(
				b, gep_byte_const(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, out_resume_or_misses), ""), ptr_i16, "");
			LLVMBuildStore(b, LLVMBuildTrunc(b, v_i, i16, ""), res_p);
			emit_add_matched_to_args();
			LLVMBuildRet(b, LLVMConstInt(i32, YAAP_JIT_STATUS_PREAGG_GROUP_MISS, 0));

			LLVMPositionBuilderAtEnd(b, bb_pf_hit);
			LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i32, out_idx_p, ""), LLVMConstInt(i32, 1, 0), ""), out_idx_p);
			LLVMValueRef byte_off = LLVMBuildMul(
				b, LLVMBuildZExt(b, canon, i64, ""), LLVMConstInt(i64, preagg->row_width, 0), "");
			LLVMValueRef v_rp = LLVMBuildGEP2(b, i8, v_tdc_base, &byte_off, 1, "pf_rp");
			emit_row_ptr_agg_updates(v_rp, 4000u);
			LLVMBuildBr(b, bb_latch);
		}
		else /* YAAP_PREAGG_L1_HASH_TABLE */
		{
			LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i32, out_idx_p, ""), LLVMConstInt(i32, 1, 0), ""), out_idx_p);

			auto emit_mix64_inline = [&](LLVMValueRef x) -> LLVMValueRef {
				x = LLVMBuildXor(b, x, LLVMBuildLShr(b, x, LLVMConstInt(i64, 30, 0), ""), "");
				x = LLVMBuildMul(b, x, LLVMConstInt(i64, 0xbf58476d1ce4e5b9ULL, 0), "");
				x = LLVMBuildXor(b, x, LLVMBuildLShr(b, x, LLVMConstInt(i64, 27, 0), ""), "");
				x = LLVMBuildMul(b, x, LLVMConstInt(i64, 0x94d049bb133111ebULL, 0), "");
				x = LLVMBuildXor(b, x, LLVMBuildLShr(b, x, LLVMConstInt(i64, 31, 0), ""), "");
				return x;
			};

			struct L1KeyLoaded {
				LLVMValueRef v0 = nullptr;
				LLVMValueRef v1 = nullptr;
				LLVMValueRef valid = nullptr;
			};
			std::vector<L1KeyLoaded> kloaded(preagg->num_group_keys);
			LLVMValueRef h64 = LLVMConstInt(i64, 0x9ae16a3b2f90404fULL, 0);
			LLVMValueRef cacheable = LLVMConstInt(i1, 1, 0);

			for (uint16_t k = 0; k < preagg->num_group_keys; ++k)
			{
				const YaapFusedGroupKeyABI &gk = preagg->group_keys[k];
				const uint64_t salt = 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1u);
				if (gk.key_kind == YAAP_PREAGG_KEY_STRING_INLINE12)
				{
					/* 16B YaapStringView on input column gk.src_idx */
					const uint16_t c = gk.src_idx;
					LLVMValueRef eff_idx32 = v_row;
					LLVMValueRef col_valid = LLVMConstInt(i1, 1, 0);
					if (!dense_nonnull)
					{
						LLVMValueRef fl = in_flags[c];
						LLVMValueRef is_const = LLVMBuildICmp(
							b, LLVMIntNE,
							LLVMBuildAnd(b, fl, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_CONSTANT, 0), ""),
							LLVMConstInt(i16, 0, 0), "");
						LLVMValueRef is_dict = LLVMBuildICmp(
							b, LLVMIntNE,
							LLVMBuildAnd(b, fl, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_DICTIONARY, 0), ""),
							LLVMConstInt(i16, 0, 0), "");
						LLVMBasicBlockRef c0 = LLVMGetInsertBlock(b);
						LLVMBasicBlockRef bd = l_bb_append_v(fn, "l1s.%u.d", k);
						LLVMBasicBlockRef bi = l_bb_append_v(fn, "l1s.%u.i", k);
						LLVMBuildCondBr(b, is_dict, bd, bi);
						LLVMPositionBuilderAtEnd(b, bd);
						LLVMValueRef di = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, in_dict[c], &v_row, 1, ""), ""), i32, "");
						LLVMBuildBr(b, bi);
						LLVMPositionBuilderAtEnd(b, bi);
						LLVMValueRef pidx = LLVMBuildPhi(b, i32, "");
						LLVMValueRef ivs[2] = {v_row, di}; LLVMBasicBlockRef ibs[2] = {c0, bd};
						LLVMAddIncoming(pidx, ivs, ibs, 2);
						eff_idx32 = LLVMBuildSelect(b, is_const, LLVMConstInt(i32, 0, 0), pidx, "");

						LLVMValueRef all_v = LLVMBuildICmp(
							b, LLVMIntNE,
							LLVMBuildAnd(b, fl, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), ""),
							LLVMConstInt(i16, 0, 0), "");
						LLVMValueRef vm_null = LLVMBuildICmp(b, LLVMIntEQ, in_validity[c], LLVMConstPointerNull(ptr_i64), "");
						LLVMBasicBlockRef bvm = l_bb_append_v(fn, "l1s.%u.vm", k);
						LLVMBasicBlockRef bvd = l_bb_append_v(fn, "l1s.%u.vd", k);
						LLVMBuildCondBr(b, LLVMBuildOr(b, is_const, vm_null, ""), bvd, bvm);
						LLVMPositionBuilderAtEnd(b, bvm);
						LLVMValueRef wi = LLVMBuildLShr(b, eff_idx32, LLVMConstInt(i32, 6, 0), "");
						LLVMValueRef bi64 = LLVMBuildZExt(b, LLVMBuildAnd(b, eff_idx32, LLVMConstInt(i32, 63, 0), ""), i64, "");
						LLVMValueRef wd = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, in_validity[c], &wi, 1, ""), "");
						LLVMValueRef bok = LLVMBuildICmp(
							b, LLVMIntNE,
							LLVMBuildAnd(b, LLVMBuildLShr(b, wd, bi64, ""), LLVMConstInt(i64, 1, 0), ""),
							LLVMConstInt(i64, 0, 0), "");
						LLVMBuildBr(b, bvd);
						LLVMPositionBuilderAtEnd(b, bvd);
						LLVMValueRef vphi = LLVMBuildPhi(b, i1, "");
						LLVMValueRef vvs[2] = {all_v, bok}; LLVMBasicBlockRef vbs[2] = {bi, bvm};
						LLVMAddIncoming(vphi, vvs, vbs, 2);
						col_valid = vphi;
					}
					LLVMBasicBlockRef b_pre = LLVMGetInsertBlock(b);
					LLVMBasicBlockRef b_ld = l_bb_append_v(fn, "l1s.%u.ld", k);
					LLVMBasicBlockRef b_dn = l_bb_append_v(fn, "l1s.%u.dn", k);
					if (dense_nonnull) LLVMBuildBr(b, b_ld);
					else LLVMBuildCondBr(b, col_valid, b_ld, b_dn);

					LLVMPositionBuilderAtEnd(b, b_ld);
					LLVMValueRef boff = LLVMBuildShl(b, LLVMBuildZExt(b, eff_idx32, i64, ""), LLVMConstInt(i64, 4, 0), "");
					LLVMValueRef svp = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, in_data[c], &boff, 1, ""), ptr_i64, "");
					LLVMValueRef w0 = LLVMBuildLoad2(b, i64, svp, "");
					LLVMValueRef idx1 = LLVMConstInt(i32, 1, 0);
					LLVMValueRef w1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, svp, &idx1, 1, ""), "");
					LLVMValueRef is_inl = LLVMBuildICmp(
						b, LLVMIntULE,
						LLVMBuildAnd(b, w0, LLVMConstInt(i64, 0xFFFFFFFFULL, 0), ""),
						LLVMConstInt(i64, 12ULL, 0), "");
					LLVMBuildBr(b, b_dn);

					LLVMPositionBuilderAtEnd(b, b_dn);
					LLVMValueRef pw0 = w0, pw1 = w1, pinl = is_inl;
					if (!dense_nonnull)
					{
						pw0 = LLVMBuildPhi(b, i64, ""); pw1 = LLVMBuildPhi(b, i64, ""); pinl = LLVMBuildPhi(b, i1, "");
						LLVMValueRef z0[2] = {LLVMConstInt(i64, 0x9e3779b97f4a7c15ULL, 0), w0};
						LLVMValueRef z1[2] = {LLVMConstInt(i64, 0, 0), w1};
						LLVMValueRef zi[2] = {LLVMConstInt(i1, 1, 0), is_inl};
						LLVMBasicBlockRef zb[2] = {b_pre, b_ld};
						LLVMAddIncoming(pw0, z0, zb, 2);
						LLVMAddIncoming(pw1, z1, zb, 2);
						LLVMAddIncoming(pinl, zi, zb, 2);
					}
					kloaded[k] = {pw0, pw1, col_valid};
					cacheable = LLVMBuildAnd(b, cacheable, pinl, "");
					h64 = emit_mix64_inline(LLVMBuildXor(b, h64, emit_mix64_inline(LLVMBuildAdd(b, pw0, LLVMConstInt(i64, salt, 0), "")), ""));
					h64 = emit_mix64_inline(LLVMBuildXor(b, h64, pw1, ""));
					continue;
				}

				uint8_t ek = 0;
				switch (static_cast<YaapPreAggKeyKind>(gk.key_kind))
				{
					case YAAP_PREAGG_KEY_UINT8:   ek = 3; break;
					case YAAP_PREAGG_KEY_INT16:   ek = 4; break;
					case YAAP_PREAGG_KEY_INT32:   ek = 1; break;
					case YAAP_PREAGG_KEY_UINT32:  ek = 5; break;
					case YAAP_PREAGG_KEY_FLOAT64: ek = 2; break;
					default:                      ek = 0; break;
				}
				LLVMValueRef kv = nullptr, kk = nullptr;
				resolve_scalar_input(gk.src_is_reg, gk.src_idx, ek, 4500u + k, &kv, &kk);
				if (gk.key_kind == YAAP_PREAGG_KEY_FLOAT64)
				{
					LLVMValueRef abs_bits = LLVMBuildAnd(b, kv, LLVMConstInt(i64, 0x7FFFFFFFFFFFFFFFULL, 0), "");
					LLVMValueRef is_zero = LLVMBuildICmp(b, LLVMIntEQ, abs_bits, LLVMConstInt(i64, 0, 0), "");
					kv = LLVMBuildSelect(b, is_zero, LLVMConstInt(i64, 0, 0), kv, "");
					LLVMValueRef is_nan = LLVMBuildICmp(b, LLVMIntUGT, abs_bits, LLVMConstInt(i64, 0x7FF0000000000000ULL, 0), "");
					cacheable = LLVMBuildAnd(
						b, cacheable,
						LLVMBuildOr(b, LLVMBuildNot(b, kk, ""), LLVMBuildNot(b, is_nan, ""), ""), "");
				}
				kloaded[k] = {kv, nullptr, kk};
				LLVMValueRef lane = LLVMBuildSelect(b, kk, kv, LLVMConstInt(i64, 0x9e3779b97f4a7c15ULL, 0), "");
				h64 = emit_mix64_inline(LLVMBuildXor(b, h64, emit_mix64_inline(LLVMBuildAdd(b, lane, LLVMConstInt(i64, salt, 0), "")), ""));
			}

			LLVMValueRef tag_hash = LLVMBuildOr(b, emit_mix64_inline(h64), LLVMConstInt(i64, 1ULL, 0), "l1_tag");
			LLVMValueRef slot_byte_off = LLVMBuildShl(b, LLVMBuildAnd(b, tag_hash, v_l1_mask64, ""), LLVMConstInt(i64, 4, 0), "");
			LLVMValueRef slot_p = LLVMBuildGEP2(b, i8, v_l1_tbl, &slot_byte_off, 1, "l1_slot");
			LLVMValueRef slot_tag = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, slot_p, ptr_i64, ""), "slot_tag");
			LLVMValueRef slot_rp = load_ptr_at(slot_p, 8u, ptr_i8, "slot_rp");

			LLVMBasicBlockRef bb_l1_verify = l_bb_append_v(fn, "l1.verify");
			LLVMBasicBlockRef bb_l1_hit = l_bb_append_v(fn, "l1.hit");
			LLVMBasicBlockRef bb_l1_miss = l_bb_append_v(fn, "l1.miss");
			LLVMValueRef tag_eq = LLVMBuildAnd(b, cacheable, LLVMBuildICmp(b, LLVMIntEQ, slot_tag, tag_hash, ""), "");
			LLVMBuildCondBr(b, tag_eq, bb_l1_verify, bb_l1_miss);

			LLVMPositionBuilderAtEnd(b, bb_l1_verify);
			for (uint16_t k = 0; k < preagg->num_group_keys; ++k)
			{
				const YaapFusedGroupKeyABI &gk = preagg->group_keys[k];
				LLVMValueRef kk = kloaded[k].valid;
				if (preagg->row_has_validity != 0)
				{
					const uint32_t vbyte_off = preagg->row_validity_offset + (gk.null_bit_idx >> 3);
					const uint8_t vbit_mask = static_cast<uint8_t>(1u << (gk.null_bit_idx & 7u));
					LLVMValueRef vb = LLVMBuildLoad2(b, i8, gep_byte_const(slot_rp, vbyte_off, ""), "");
					LLVMValueRef row_is_valid = LLVMBuildICmp(
						b, LLVMIntEQ,
						LLVMBuildAnd(b, vb, LLVMConstInt(i8, vbit_mask, 0), ""),
						LLVMConstInt(i8, 0, 0), "");
					LLVMBasicBlockRef bb_v_ok = l_bb_append_v(fn, "l1.k%u.vok", k);
					LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, kk, row_is_valid, ""), bb_v_ok, bb_l1_miss);
					LLVMPositionBuilderAtEnd(b, bb_v_ok);
				}
				LLVMBasicBlockRef bb_cmp_v = l_bb_append_v(fn, "l1.k%u.cmp", k);
				LLVMBasicBlockRef bb_k_ok = l_bb_append_v(fn, "l1.k%u.ok", k);
				if (dense_nonnull && gk.src_is_reg == 0)
					LLVMBuildBr(b, bb_cmp_v);
				else
					LLVMBuildCondBr(b, kk, bb_cmp_v, bb_k_ok);

				LLVMPositionBuilderAtEnd(b, bb_cmp_v);
				LLVMValueRef kp = gep_byte_const(slot_rp, gk.row_offset, "");
				LLVMValueRef eq = nullptr;
				switch (static_cast<YaapPreAggKeyKind>(gk.key_kind))
				{
					case YAAP_PREAGG_KEY_UINT8:
						eq = LLVMBuildICmp(b, LLVMIntEQ, LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, kp, ""), i64, ""), kloaded[k].v0, "");
						break;
					case YAAP_PREAGG_KEY_INT16:
						eq = LLVMBuildICmp(b, LLVMIntEQ, LLVMBuildSExt(b, LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, kp, ptr_i16, ""), ""), i64, ""), kloaded[k].v0, "");
						break;
					case YAAP_PREAGG_KEY_INT32:
						eq = LLVMBuildICmp(b, LLVMIntEQ, LLVMBuildSExt(b, LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, kp, ptr_i32, ""), ""), i64, ""), kloaded[k].v0, "");
						break;
					case YAAP_PREAGG_KEY_UINT32:
						eq = LLVMBuildICmp(b, LLVMIntEQ, LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, kp, ptr_i32, ""), ""), i64, ""), kloaded[k].v0, "");
						break;
					case YAAP_PREAGG_KEY_STRING_INLINE12:
					{
						LLVMValueRef p64 = LLVMBuildBitCast(b, kp, ptr_i64, "");
						LLVMValueRef rw0 = LLVMBuildLoad2(b, i64, p64, "");
						LLVMValueRef idx1 = LLVMConstInt(i32, 1, 0);
						LLVMValueRef rw1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, p64, &idx1, 1, ""), "");
						eq = LLVMBuildAnd(
							b,
							LLVMBuildICmp(b, LLVMIntEQ, rw0, kloaded[k].v0, ""),
							LLVMBuildICmp(b, LLVMIntEQ, rw1, kloaded[k].v1, ""), "");
						break;
					}
					default: /* INT64 / FLOAT64 canonical bits */
					{
						LLVMValueRef rv = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, kp, ptr_i64, ""), "");
						if (gk.key_kind == YAAP_PREAGG_KEY_FLOAT64)
						{
							LLVMValueRef rabs = LLVMBuildAnd(b, rv, LLVMConstInt(i64, 0x7FFFFFFFFFFFFFFFULL, 0), "");
							rv = LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntEQ, rabs, LLVMConstInt(i64, 0, 0), ""),
												 LLVMConstInt(i64, 0, 0), rv, "");
						}
						eq = LLVMBuildICmp(b, LLVMIntEQ, rv, kloaded[k].v0, "");
						break;
					}
				}
				LLVMBuildCondBr(b, eq, bb_k_ok, bb_l1_miss);
				LLVMPositionBuilderAtEnd(b, bb_k_ok);
			}
			LLVMBuildBr(b, bb_l1_hit);

			LLVMPositionBuilderAtEnd(b, bb_l1_hit);
			emit_row_ptr_agg_updates(slot_rp, 5000u);
			LLVMBuildBr(b, bb_latch);

			LLVMPositionBuilderAtEnd(b, bb_l1_miss);
			emit_deferred_stores_at(v_row, 950u);
			LLVMValueRef cur_m = LLVMBuildLoad2(b, i32, miss_cnt_p, "cur_miss");
			LLVMBuildStore(b, LLVMBuildTrunc(b, v_row, i16, ""), LLVMBuildGEP2(b, i16, v_miss_sel, &cur_m, 1, ""));
			LLVMBuildStore(b, LLVMBuildSelect(b, cacheable, tag_hash, LLVMConstInt(i64, 0, 0), ""),
						   LLVMBuildGEP2(b, i64, v_miss_tags, &v_row, 1, ""));
			LLVMBuildStore(b, LLVMBuildAdd(b, cur_m, LLVMConstInt(i32, 1, 0), ""), miss_cnt_p);
			LLVMBuildBr(b, bb_latch);
		}
	}

	LLVMPositionBuilderAtEnd(b, bb_latch);
	LLVMBuildStore(b, LLVMBuildAdd(b, v_i, LLVMConstInt(i32, 1, 0), "i_next"), idx_p);
	LLVMBuildBr(b, bb_cond);

	/* Clean exit */
	LLVMPositionBuilderAtEnd(b, bb_exit);
	if (preagg == nullptr)
	{
		LLVMValueRef has_out_cnt =
			LLVMBuildICmp(b, LLVMIntNE, v_out_count_ptr, LLVMConstPointerNull(ptr_i16), "");
		LLVMBasicBlockRef bb_store_cnt = l_bb_append_v(fn, "exit.store_cnt");
		LLVMBasicBlockRef bb_ret_ok = l_bb_append_v(fn, "exit.ret");
		LLVMBuildCondBr(b, has_out_cnt, bb_store_cnt, bb_ret_ok);

		LLVMPositionBuilderAtEnd(b, bb_store_cnt);
		LLVMValueRef final_out = LLVMBuildLoad2(b, i32, out_idx_p, "");
		LLVMBuildStore(b, LLVMBuildTrunc(b, final_out, i16, ""), v_out_count_ptr);
		LLVMBuildBr(b, bb_ret_ok);

		LLVMPositionBuilderAtEnd(b, bb_ret_ok);
		LLVMBuildRet(b, LLVMConstInt(i32, YAAP_JIT_STATUS_OK, 0));
	}
	else
	{
		LLVMValueRef final_matched = LLVMBuildLoad2(b, i32, out_idx_p, "final_matched");
		LLVMValueRef mp = LLVMBuildBitCast(
			b, gep_byte_const(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, out_matched_rows), ""), ptr_i32, "");
		LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i32, mp, ""), final_matched, ""), mp);

		if (preagg->mode == YAAP_PREAGG_L1_HASH_TABLE)
		{
			LLVMValueRef mcp = LLVMBuildBitCast(
				b, gep_byte_const(v_agg_args, offsetof(YaapFusedPreAggRuntimeArgsABI, out_resume_or_misses), ""), ptr_i16, "");
			LLVMBuildStore(b, LLVMBuildTrunc(b, LLVMBuildLoad2(b, i32, miss_cnt_p, ""), i16, ""), mcp);
		}
		else if (preagg->mode == YAAP_PREAGG_SINGLE_STATE)
		{
			LLVMBasicBlockRef bb_flush = l_bb_append_v(fn, "exit.sng_flush");
			LLVMBasicBlockRef bb_sng_done = l_bb_append_v(fn, "exit.sng_done");
			LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntUGT, final_matched, LLVMConstInt(i32, 0, 0), ""),
							bb_flush, bb_sng_done);

			LLVMPositionBuilderAtEnd(b, bb_flush);
			for (uint16_t a = 0; a < preagg->num_aggs; ++a)
			{
				const YaapFusedAggSlotABI &agg = preagg->aggs[a];
				LLVMValueRef st_i8 = gep_byte_const(v_tdc_base, agg.state_offset, "");
				switch (static_cast<YaapAggJitKind>(agg.kind))
				{
					case YAAP_AGG_JIT_COUNT_STAR:
					case YAAP_AGG_JIT_COUNT_NONNULL:
					{
						LLVMValueRef p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
						LLVMValueRef dc = LLVMBuildLoad2(b, i64, sng_cnt64_p[a], "");
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, p, ""), dc, ""), p);
						break;
					}
					case YAAP_AGG_JIT_SUM_INT64:
					{
						LLVMValueRef sum_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
						LLVMValueRef cnt_p = LLVMBuildBitCast(b, gep_byte_const(v_tdc_base, agg.state_offset + 8u, ""), ptr_i64, "");
						LLVMValueRef ds = LLVMBuildLoad2(b, i64, sng_val64_p[a], "");
						LLVMValueRef dc = LLVMBuildLoad2(b, i64, sng_cnt64_p[a], "");
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, sum_p, ""), ds, ""), sum_p);
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, cnt_p, ""), dc, ""), cnt_p);
						break;
					}
					case YAAP_AGG_JIT_SUM_NUMERIC:
					case YAAP_AGG_JIT_AVG_NUMERIC:
					{
						LLVMValueRef acc_p = LLVMBuildBitCast(b, st_i8, ptr_i192, "");
						LLVMValueRef cur192 = LLVMBuildLoad2(b, i192, acc_p, "");
						LLVMSetAlignment(cur192, 8);
						LLVMValueRef ds192 = LLVMBuildLoad2(b, i192, sng_val192_p[a], "");
						LLVMValueRef st_inst = LLVMBuildStore(b, LLVMBuildAdd(b, cur192, ds192, ""), acc_p);
						LLVMSetAlignment(st_inst, 8);
						LLVMValueRef cnt_p = LLVMBuildBitCast(b, gep_byte_const(v_tdc_base, agg.state_offset + 24u, ""), ptr_i64, "");
						LLVMValueRef dc = LLVMBuildLoad2(b, i64, sng_cnt64_p[a], "");
						LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, cnt_p, ""), dc, ""), cnt_p);
						break;
					}
					case YAAP_AGG_JIT_MIN_INT64:
					case YAAP_AGG_JIT_MAX_INT64:
					{
						LLVMBasicBlockRef bb_m = l_bb_append_v(fn, "sng.f%u.m", a);
						LLVMBasicBlockRef bb_n = l_bb_append_v(fn, "sng.f%u.n", a);
						LLVMBuildCondBr(b, LLVMBuildLoad2(b, i1, sng_has1_p[a], ""), bb_m, bb_n);
						LLVMPositionBuilderAtEnd(b, bb_m);
						const bool is_max = (agg.kind == YAAP_AGG_JIT_MAX_INT64);
						LLVMValueRef val_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
						LLVMValueRef has_p = LLVMBuildBitCast(b, gep_byte_const(v_tdc_base, agg.state_offset + 8u, ""), ptr_i64, "");
						LLVMValueRef cur = LLVMBuildLoad2(b, i64, val_p, "");
						LLVMValueRef has = LLVMBuildLoad2(b, i64, has_p, "");
						LLVMValueRef cand = LLVMBuildLoad2(b, i64, sng_val64_p[a], "");
						LLVMValueRef better = LLVMBuildICmp(b, is_max ? LLVMIntSGT : LLVMIntSLT, cand, cur, "");
						LLVMValueRef take = LLVMBuildOr(b, LLVMBuildICmp(b, LLVMIntEQ, has, LLVMConstInt(i64, 0, 0), ""), better, "");
						LLVMBuildStore(b, LLVMBuildSelect(b, take, cand, cur, ""), val_p);
						LLVMBuildStore(b, LLVMConstInt(i64, 1, 0), has_p);
						LLVMBuildBr(b, bb_n);
						LLVMPositionBuilderAtEnd(b, bb_n);
						break;
					}
					case YAAP_AGG_JIT_MIN_NUMERIC:
					case YAAP_AGG_JIT_MAX_NUMERIC:
					{
						LLVMBasicBlockRef bb_m = l_bb_append_v(fn, "sng.f%u.m", a);
						LLVMBasicBlockRef bb_n = l_bb_append_v(fn, "sng.f%u.n", a);
						LLVMBuildCondBr(b, LLVMBuildLoad2(b, i1, sng_has1_p[a], ""), bb_m, bb_n);
						LLVMPositionBuilderAtEnd(b, bb_m);
						const bool is_max = (agg.kind == YAAP_AGG_JIT_MAX_NUMERIC);
						LLVMValueRef val_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
						LLVMValueRef cur = LLVMBuildLoad2(b, i64, val_p, "");
						LLVMValueRef cand = LLVMBuildLoad2(b, i64, sng_val64_p[a], "");
						LLVMValueRef sentinel = LLVMConstInt(i64, static_cast<uint64_t>(is_max ? INT64_MIN : INT64_MAX), 1);
						LLVMValueRef better = LLVMBuildICmp(b, is_max ? LLVMIntSGT : LLVMIntSLT, cand, cur, "");
						LLVMValueRef take = LLVMBuildOr(b, LLVMBuildICmp(b, LLVMIntEQ, cur, sentinel, ""), better, "");
						LLVMBuildStore(b, LLVMBuildSelect(b, take, cand, cur, ""), val_p);
						LLVMBuildBr(b, bb_n);
						LLVMPositionBuilderAtEnd(b, bb_n);
						break;
					}
					default: break;
				}
			}
			LLVMBuildBr(b, bb_sng_done);
			LLVMPositionBuilderAtEnd(b, bb_sng_done);
		}
		LLVMBuildRet(b, LLVMConstInt(i32, YAAP_JIT_STATUS_OK, 0));
	}

	/* Error trap */
	LLVMPositionBuilderAtEnd(b, bb_err_trap);
	{
		LLVMValueRef code = LLVMBuildLoad2(b, i32, err_code_p, "err_code");
		LLVMValueRef has_slot =
			LLVMBuildICmp(b, LLVMIntNE, v_err_slot, LLVMConstPointerNull(ptr_i8), "");
		LLVMBasicBlockRef bb_fill_err = l_bb_append_v(fn, "err.fill");
		LLVMBasicBlockRef bb_ret_err = l_bb_append_v(fn, "err.ret");
		LLVMBuildCondBr(b, has_slot, bb_fill_err, bb_ret_err);

		LLVMPositionBuilderAtEnd(b, bb_fill_err);
		LLVMBuildStore(b, code,
					   LLVMBuildBitCast(b, gep_byte_const(v_err_slot, kErrOffStatus, ""), ptr_i32, ""));
		LLVMBuildStore(b, LLVMBuildLoad2(b, i32, err_row_p, ""),
					   LLVMBuildBitCast(b, gep_byte_const(v_err_slot, kErrOffRow, ""), ptr_i32, ""));
		LLVMBuildStore(b, LLVMBuildLoad2(b, i32, err_step_p, ""),
					   LLVMBuildBitCast(b, gep_byte_const(v_err_slot, kErrOffStep, ""), ptr_i32, ""));
		LLVMBuildBr(b, bb_ret_err);

		LLVMPositionBuilderAtEnd(b, bb_ret_err);
		LLVMBuildRet(b, code);
	}

	LLVMDisposeBuilder(b);
	return fn;
}

/* ============================================================================
 * Phase 2: TupleDataLayout-Specialized Compiled Aggregation Builder
 * ============================================================================ */

static LLVMValueRef
build_agg_kernel_fn(LLVMModuleRef mod,
					const YaapAggJitRequest *req,
					const char *funcname,
					bool is_gather)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef i192 = LLVMIntTypeInContext(lc, 192);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_i192 = LLVMPointerType(i192, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kColSliceOffDict = 16u;
	constexpr uint32_t kColSliceOffFlags = 24u;

	LLVMTypeRef fn_sig = nullptr;
	if (is_gather)
	{
		LLVMTypeRef pt[6] = {ptr_i8, ptr_i8, ptr_i32, ptr_i8, ptr_i16, i16};
		fn_sig = LLVMFunctionType(i32, pt, 6, 0);
	}
	else
	{
		LLVMTypeRef pt[5] = {ptr_i8, ptr_ptr_i8, ptr_i8, ptr_i16, i16};
		fn_sig = LLVMFunctionType(i32, pt, 5, 0);
	}
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);

	LLVMValueRef v_base_or_ptrs = LLVMGetParam(fn, 1);
	LLVMValueRef v_canon_idx = is_gather ? LLVMGetParam(fn, 2) : nullptr;
	LLVMValueRef v_in_cols = LLVMGetParam(fn, is_gather ? 3 : 2);
	LLVMValueRef v_row_indices = LLVMGetParam(fn, is_gather ? 4 : 3);
	LLVMValueRef v_count16 = LLVMGetParam(fn, is_gather ? 5 : 4);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(lc, fn, "loop.exit");

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMValueRef v_count32 = LLVMBuildZExt(b, v_count16, i32, "count32");

	/* Hoist input column slice descriptors and compute all_flat_nonnull once */
	std::vector<LLVMValueRef> in_data(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_validity(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_dict(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_flags(req->num_in_cols, nullptr);
	LLVMValueRef v_all_fast = LLVMConstInt(i1, 1, 0);
	for (uint16_t c = 0; c < req->num_in_cols; ++c)
	{
		const uint32_t base = static_cast<uint32_t>(c) * kColSliceBytes;
		in_data[c] = load_ptr_at(v_in_cols, base + kColSliceOffData, ptr_i8);
		in_validity[c] = load_ptr_at(v_in_cols, base + kColSliceOffValidity, ptr_i64);
		in_dict[c] = load_ptr_at(v_in_cols, base + kColSliceOffDict, ptr_i16);
		LLVMValueRef fp = LLVMBuildBitCast(b, gep_byte_const(v_in_cols, base + kColSliceOffFlags), ptr_i16, "");
		in_flags[c] = LLVMBuildLoad2(b, i16, fp, "");
		const uint16_t want_mask = YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY | YAAP_COL_SLICE_FLAG_ALL_VALID;
		LLVMValueRef is_fast_c = LLVMBuildICmp(
			b, LLVMIntEQ,
			LLVMBuildAnd(b, in_flags[c], LLVMConstInt(i16, want_mask, 0), ""),
			LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), "");
		v_all_fast = LLVMBuildAnd(b, v_all_fast, is_fast_c, "");
	}

	auto emit_loop = [&](bool fast_dense, const char *prefix, uint32_t tag_base) -> LLVMBasicBlockRef {
		LLVMBasicBlockRef bb_pre = l_bb_append_v(fn, "%s.pre", prefix);
		LLVMBasicBlockRef bb_cond = l_bb_append_v(fn, "%s.cond", prefix);
		LLVMBasicBlockRef bb_body = l_bb_append_v(fn, "%s.body", prefix);

		LLVMPositionBuilderAtEnd(b, bb_pre);
		LLVMBuildBr(b, bb_cond);

		LLVMPositionBuilderAtEnd(b, bb_cond);
		LLVMValueRef v_i = LLVMBuildPhi(b, i32, "i");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i, v_count32, ""), bb_body, bb_exit);

		LLVMPositionBuilderAtEnd(b, bb_body);
		LLVMValueRef v_row_ptr = nullptr;
		if (is_gather)
		{
			LLVMValueRef cp = LLVMBuildGEP2(b, i32, v_canon_idx, &v_i, 1, "");
			LLVMValueRef c_idx = LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, cp, ""), i64, "");
			LLVMValueRef byte_off = LLVMBuildMul(b, c_idx, LLVMConstInt(i64, req->row_width, 0), "");
			v_row_ptr = LLVMBuildGEP2(b, i8, v_base_or_ptrs, &byte_off, 1, "");
		}
		else
		{
			LLVMValueRef pp = LLVMBuildGEP2(b, ptr_i8, v_base_or_ptrs, &v_i, 1, "");
			v_row_ptr = LLVMBuildLoad2(b, ptr_i8, pp, "");
		}

		LLVMValueRef rp = LLVMBuildGEP2(b, i16, v_row_indices, &v_i, 1, "");
		LLVMValueRef v_row = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, rp, ""), i32, "");

		/* Deduplicate per-row column loads across aggregates sharing the same input column */
		std::vector<LLVMValueRef> col_val(req->num_in_cols, nullptr);
		std::vector<LLVMValueRef> col_valid(req->num_in_cols, nullptr);

		for (uint16_t a = 0; a < req->agg_count; ++a)
		{
			const YaapAggJitDescABI &agg = req->aggs[a];
			const uint32_t off = agg.state_offset;
			LLVMValueRef st_i8 = gep_byte_const(v_row_ptr, off);

			if (agg.kind == YAAP_AGG_JIT_COUNT_STAR)
			{
				LLVMValueRef p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
				LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, p, ""), LLVMConstInt(i64, 1, 0), ""), p);
				continue;
			}

			const uint16_t c = agg.src_col_idx;
			if (col_val[c] == nullptr)
			{
				uint8_t ek = 0;
				switch (static_cast<YaapAggJitInputPhys>(agg.input_phys))
				{
					case YAAP_AGG_IN_UINT8:  ek = 3; break;
					case YAAP_AGG_IN_INT16:  ek = 4; break;
					case YAAP_AGG_IN_INT32:  ek = 1; break;
					case YAAP_AGG_IN_UINT32: ek = 5; break;
					default:                 ek = 0; break;
				}
				emit_slice_load_i64(b, lc, fn, tag_base + a, fast_dense,
									in_data[c], in_validity[c], in_dict[c], in_flags[c],
									v_row, ek, &col_val[c], &col_valid[c]);
			}

			LLVMValueRef val_i64 = col_val[c];
			LLVMBasicBlockRef bb_next = nullptr;
			if (!fast_dense)
			{
				LLVMBasicBlockRef bb_upd = l_bb_append_v(fn, "%s.a%u.u", prefix, a);
				bb_next = l_bb_append_v(fn, "%s.a%u.n", prefix, a);
				LLVMBuildCondBr(b, col_valid[c], bb_upd, bb_next);
				LLVMPositionBuilderAtEnd(b, bb_upd);
			}

			switch (static_cast<YaapAggJitKind>(agg.kind))
			{
				case YAAP_AGG_JIT_COUNT_NONNULL:
				{
					LLVMValueRef p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
					LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, p, ""), LLVMConstInt(i64, 1, 0), ""), p);
					break;
				}
				case YAAP_AGG_JIT_SUM_INT64:
				{
					LLVMValueRef sum_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
					LLVMValueRef cnt_p = LLVMBuildBitCast(b, gep_byte_const(v_row_ptr, off + 8u), ptr_i64, "");
					LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, sum_p, ""), val_i64, ""), sum_p);
					LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, cnt_p, ""), LLVMConstInt(i64, 1, 0), ""), cnt_p);
					break;
				}
				case YAAP_AGG_JIT_SUM_NUMERIC:
				case YAAP_AGG_JIT_AVG_NUMERIC:
				{
					LLVMValueRef acc_p = LLVMBuildBitCast(b, st_i8, ptr_i192, "");
					LLVMValueRef cur192 = LLVMBuildLoad2(b, i192, acc_p, "");
					LLVMSetAlignment(cur192, 8);
					LLVMValueRef next192 = LLVMBuildAdd(b, cur192, LLVMBuildSExt(b, val_i64, i192, ""), "");
					LLVMValueRef st_inst = LLVMBuildStore(b, next192, acc_p);
					LLVMSetAlignment(st_inst, 8);
					LLVMValueRef cnt_p = LLVMBuildBitCast(b, gep_byte_const(v_row_ptr, off + 24u), ptr_i64, "");
					LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i64, cnt_p, ""), LLVMConstInt(i64, 1, 0), ""), cnt_p);
					break;
				}
				case YAAP_AGG_JIT_MIN_INT64:
				case YAAP_AGG_JIT_MAX_INT64:
				{
					const bool is_max = (agg.kind == YAAP_AGG_JIT_MAX_INT64);
					LLVMValueRef val_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
					LLVMValueRef has_p = LLVMBuildBitCast(b, gep_byte_const(v_row_ptr, off + 8u), ptr_i64, "");
					LLVMValueRef cur = LLVMBuildLoad2(b, i64, val_p, "");
					LLVMValueRef has = LLVMBuildLoad2(b, i64, has_p, "");
					LLVMValueRef better = LLVMBuildICmp(b, is_max ? LLVMIntSGT : LLVMIntSLT, val_i64, cur, "");
					LLVMValueRef take = LLVMBuildOr(b, LLVMBuildICmp(b, LLVMIntEQ, has, LLVMConstInt(i64, 0, 0), ""), better, "");
					LLVMBuildStore(b, LLVMBuildSelect(b, take, val_i64, cur, ""), val_p);
					LLVMBuildStore(b, LLVMConstInt(i64, 1, 0), has_p);
					break;
				}
				case YAAP_AGG_JIT_MIN_NUMERIC:
				case YAAP_AGG_JIT_MAX_NUMERIC:
				{
					const bool is_max = (agg.kind == YAAP_AGG_JIT_MAX_NUMERIC);
					LLVMValueRef val_p = LLVMBuildBitCast(b, st_i8, ptr_i64, "");
					LLVMValueRef cur = LLVMBuildLoad2(b, i64, val_p, "");
					LLVMValueRef sentinel = LLVMConstInt(i64, static_cast<uint64_t>(is_max ? INT64_MIN : INT64_MAX), 1);
					LLVMValueRef better = LLVMBuildICmp(b, is_max ? LLVMIntSGT : LLVMIntSLT, val_i64, cur, "");
					LLVMValueRef take = LLVMBuildOr(b, LLVMBuildICmp(b, LLVMIntEQ, cur, sentinel, ""), better, "");
					LLVMBuildStore(b, LLVMBuildSelect(b, take, val_i64, cur, ""), val_p);
					break;
				}
				default:
					break;
			}
			if (!fast_dense)
			{
				LLVMBuildBr(b, bb_next);
				LLVMPositionBuilderAtEnd(b, bb_next);
			}
		}

		LLVMValueRef v_next = LLVMBuildAdd(b, v_i, LLVMConstInt(i32, 1, 0), "");
		LLVMBasicBlockRef cur_end = LLVMGetInsertBlock(b);
		LLVMBuildBr(b, bb_cond);

		LLVMValueRef phi_vals[2] = {LLVMConstInt(i32, 0, 0), v_next};
		LLVMBasicBlockRef phi_bbs[2] = {bb_pre, cur_end};
		LLVMAddIncoming(v_i, phi_vals, phi_bbs, 2);
		return bb_pre;
	};

	LLVMBasicBlockRef bb_fast = emit_loop(/*fast_dense=*/true, "fast", 1000u);
	LLVMBasicBlockRef bb_gen = emit_loop(/*fast_dense=*/false, "gen", 1500u);

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMBuildCondBr(b, v_all_fast, bb_fast, bb_gen);

	LLVMPositionBuilderAtEnd(b, bb_exit);
	LLVMBuildRet(b, LLVMConstInt(i32, YAAP_JIT_STATUS_OK, 0));

	LLVMDisposeBuilder(b);
	return fn;
}

static bool
yaap_llvmjit_compile_agg_kernel(const YaapAggJitRequest *req,
								YaapAggJitCompileResult *out,
								char *err_buf,
								size_t err_buf_len)
{
	if (req == nullptr || out == nullptr || req->aggs == nullptr || req->agg_count == 0)
	{
		write_err(err_buf, err_buf_len, "invalid YaapAggJitRequest");
		return false;
	}
	if (req->abi_version != YAAP_JIT_RUNTIME_ABI_VERSION)
	{
		write_err(err_buf, err_buf_len, "YaapAggJitRequest ABI version mismatch");
		return false;
	}

	std::memset(out, 0, sizeof(*out));
	const auto t_start = std::chrono::steady_clock::now();

	std::lock_guard<std::mutex> lock(g_engine_mu);
	std::string llvm_err;
	uint64_t init_ns = 0;
	if (!ensure_singleton_engine_locked(&init_ns, &llvm_err))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const bool use_obj_cache = (g_obj_cache_cbs.lookup != nullptr);
	const uint64_t key_hash = use_obj_cache ? yaap_jit_hash_agg_request(req) : 0ULL;
	char gather_name[128];
	char batch_name[128];
	if (use_obj_cache)
	{
		std::snprintf(gather_name, sizeof(gather_name), "yaap_ag_%016llx_g",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(batch_name, sizeof(batch_name), "yaap_ag_%016llx_b",
					  static_cast<unsigned long long>(key_hash));
		uint64_t g_addr = 0, b_addr = 0, link_ns = 0;
		YaapOrcModuleHandle *hit_handle = nullptr;
		int hit = try_load_from_obj_cache_locked(
			key_hash, YAAP_JIT_OBJ_AGG,
			gather_name, &g_addr, batch_name, &b_addr,
			&hit_handle, &link_ns, &llvm_err);
		if (hit == 1)
		{
			const auto t_end = std::chrono::steady_clock::now();
			out->context = hit_handle;
			out->gather_fn = reinterpret_cast<YaapCompiledAggGatherFn>(static_cast<uintptr_t>(g_addr));
			out->batch_ptrs_fn = reinterpret_cast<YaapCompiledAggBatchPtrsFn>(static_cast<uintptr_t>(b_addr));
			out->compile_ns = static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
			out->engine_init_ns = init_ns;
			out->codegen_link_ns = link_ns;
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
		std::snprintf(gather_name, sizeof(gather_name), "pg_yaap_agg_gather_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(batch_name, sizeof(batch_name), "pg_yaap_agg_batch_%llu",
					  static_cast<unsigned long long>(serial));
	}

	const auto t_ir_start = std::chrono::steady_clock::now();
	LLVMOrcThreadSafeContextRef tsc = nullptr;
	LLVMContextRef lc = nullptr;
	if (!allocate_thread_safe_llvm_context(&tsc, &lc))
	{
		abort_obj_cache_compile_if_active(key_hash, use_obj_cache ? YAAP_JIT_OBJ_AGG : 0u);
		write_err(err_buf, err_buf_len, "failed to allocate Orc ThreadSafeContext");
		return false;
	}

	LLVMModuleRef mod = LLVMModuleCreateWithNameInContext("pg_yaap_agg_jit", lc);
	LLVMSetTarget(mod, LLVMOrcLLJITGetTripleString(g_engine.lljit));
	LLVMSetDataLayout(mod, LLVMOrcLLJITGetDataLayoutStr(g_engine.lljit));

	if (build_agg_kernel_fn(mod, req, gather_name, /*is_gather=*/true) == nullptr ||
		build_agg_kernel_fn(mod, req, batch_name, /*is_gather=*/false) == nullptr)
	{
		LLVMDisposeModule(mod);
		LLVMOrcDisposeThreadSafeContext(tsc);
		write_err(err_buf, err_buf_len, "failed to build agg JIT IR");
		return false;
	}

	const auto t_ir_end = std::chrono::steady_clock::now();
	const uint64_t ir_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_ir_end - t_ir_start).count());

	uint64_t gather_addr = 0;
	uint64_t batch_addr = 0;
	uint64_t opt_ns = 0;
	uint64_t codegen_ns = 0;
	YaapOrcModuleHandle *handle = nullptr;

	if (!optimize_and_link_module_locked(mod, tsc, req->opt_tier,
										 gather_name, &gather_addr,
										 batch_name, &batch_addr,
										 &handle, &opt_ns, &codegen_ns, &llvm_err,
										 key_hash, use_obj_cache ? YAAP_JIT_OBJ_AGG : 0u))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const auto t_end = std::chrono::steady_clock::now();
	out->context = handle;
	out->gather_fn = reinterpret_cast<YaapCompiledAggGatherFn>(static_cast<uintptr_t>(gather_addr));
	out->batch_ptrs_fn = reinterpret_cast<YaapCompiledAggBatchPtrsFn>(static_cast<uintptr_t>(batch_addr));
	out->compile_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
	out->engine_init_ns = init_ns;
	out->ir_build_ns = ir_ns;
	out->opt_pass_ns = opt_ns;
	out->codegen_link_ns = codegen_ns;
	return true;
}

/* ============================================================================
 * Phase 3: Compiled Composite-Key & Residual-Predicate Hash Join Probe Builder
 * ============================================================================ */

static LLVMValueRef
emit_mix64(LLVMBuilderRef b, LLVMContextRef lc, LLVMValueRef v)
{
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	v = LLVMBuildXor(b, v, LLVMBuildLShr(b, v, LLVMConstInt(i64, 30, 0), ""), "");
	v = LLVMBuildMul(b, v, LLVMConstInt(i64, 0xbf58476d1ce4e5b9ULL, 0), "");
	v = LLVMBuildXor(b, v, LLVMBuildLShr(b, v, LLVMConstInt(i64, 27, 0), ""), "");
	v = LLVMBuildMul(b, v, LLVMConstInt(i64, 0x94d049bb133111ebULL, 0), "");
	v = LLVMBuildXor(b, v, LLVMBuildLShr(b, v, LLVMConstInt(i64, 31, 0), ""), "");
	return v;
}

static LLVMValueRef
emit_canon_f32_bits(LLVMBuilderRef b, LLVMContextRef lc, LLVMValueRef bits32)
{
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMValueRef abs32 = LLVMBuildAnd(b, bits32, LLVMConstInt(i32, 0x7FFFFFFFu, 0), "");
	LLVMValueRef is_nan = LLVMBuildICmp(b, LLVMIntUGT, abs32, LLVMConstInt(i32, 0x7F800000u, 0), "");
	LLVMValueRef is_zero = LLVMBuildICmp(b, LLVMIntEQ, abs32, LLVMConstInt(i32, 0u, 0), "");
	LLVMValueRef nz = LLVMBuildSelect(b, is_zero, LLVMConstInt(i32, 0u, 0), bits32, "");
	return LLVMBuildSelect(b, is_nan, LLVMConstInt(i32, 0x7fc00000u, 0), nz, "");
}

static LLVMValueRef
emit_canon_f64_bits(LLVMBuilderRef b, LLVMContextRef lc, LLVMValueRef bits64)
{
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMValueRef abs64 = LLVMBuildAnd(b, bits64, LLVMConstInt(i64, 0x7FFFFFFFFFFFFFFFULL, 0), "");
	LLVMValueRef is_nan = LLVMBuildICmp(b, LLVMIntUGT, abs64, LLVMConstInt(i64, 0x7FF0000000000000ULL, 0), "");
	LLVMValueRef is_zero = LLVMBuildICmp(b, LLVMIntEQ, abs64, LLVMConstInt(i64, 0ULL, 0), "");
	LLVMValueRef nz = LLVMBuildSelect(b, is_zero, LLVMConstInt(i64, 0ULL, 0), bits64, "");
	return LLVMBuildSelect(b, is_nan, LLVMConstInt(i64, 0x7ff8000000000000ULL, 0), nz, "");
}

static LLVMValueRef
mask_val_for_hash(LLVMBuilderRef b, LLVMContextRef lc, LLVMValueRef v_i64, uint8_t join_col_kind)
{
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	switch (static_cast<YaapJoinColKind>(join_col_kind))
	{
		case YAAP_JOIN_COL_UINT8:   return LLVMBuildAnd(b, v_i64, LLVMConstInt(i64, 0xFFULL, 0), "");
		case YAAP_JOIN_COL_INT16:   return LLVMBuildAnd(b, v_i64, LLVMConstInt(i64, 0xFFFFULL, 0), "");
		case YAAP_JOIN_COL_INT32:
		case YAAP_JOIN_COL_UINT32:  return LLVMBuildAnd(b, v_i64, LLVMConstInt(i64, 0xFFFFFFFFULL, 0), "");
		case YAAP_JOIN_COL_FLOAT64: return emit_canon_f64_bits(b, lc, v_i64);
		case YAAP_JOIN_COL_INT64:
		default:                    return v_i64;
	}
}

static uint8_t
join_col_kind_to_elem_kind(uint8_t col_kind)
{
	switch (static_cast<YaapJoinColKind>(col_kind))
	{
		case YAAP_JOIN_COL_UINT8:   return 3;
		case YAAP_JOIN_COL_INT16:   return 4;
		case YAAP_JOIN_COL_INT32:   return 1;
		case YAAP_JOIN_COL_UINT32:  return 5;
		case YAAP_JOIN_COL_INT64:   return 0;
		case YAAP_JOIN_COL_FLOAT64: return 2;
		default:                    return 0;
	}
}

static LLVMValueRef
build_join_hash_batch_fn(LLVMModuleRef mod,
						 const YaapJoinProbeJitRequest *req,
						 const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef void_ty = LLVMVoidTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kColSliceOffDict = 16u;
	constexpr uint32_t kColSliceOffFlags = 24u;

	LLVMTypeRef pt[5] = {ptr_i8, ptr_i16, i16, ptr_i64, ptr_i8};
	LLVMTypeRef fn_sig = LLVMFunctionType(void_ty, pt, 5, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);

	LLVMValueRef v_probe_cols = LLVMGetParam(fn, 0);
	LLVMValueRef v_phys_rows = LLVMGetParam(fn, 1);
	LLVMValueRef v_count16 = LLVMGetParam(fn, 2);
	LLVMValueRef v_out_hashes = LLVMGetParam(fn, 3);
	LLVMValueRef v_out_valid = LLVMGetParam(fn, 4);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};
	auto load_dense_hash_val = [&](LLVMValueRef data_i8p, LLVMValueRef row64, uint8_t col_kind) -> LLVMValueRef {
		switch (static_cast<YaapJoinColKind>(col_kind))
		{
			case YAAP_JOIN_COL_UINT8:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, data_i8p, &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT16:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, data_i8p, ptr_i16, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT32:
			case YAAP_JOIN_COL_UINT32:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, data_i8p, ptr_i32, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_FLOAT64:
				return emit_canon_f64_bits(b, lc,
					LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, data_i8p, ptr_i64, ""), &row64, 1, ""), ""));
			case YAAP_JOIN_COL_INT64:
			default:
				return LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, data_i8p, ptr_i64, ""), &row64, 1, ""), "");
		}
	};

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(lc, fn, "loop.exit");

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMValueRef v_count64 = LLVMBuildZExt(b, v_count16, i64, "count64");
	LLVMValueRef v_count32 = LLVMBuildZExt(b, v_count16, i32, "count32");

	/* Only inspect probe columns actually referenced by req->keys (skip unused filter/payload cols).
	 * Defer validity/dict pointer loads to hgen.pre so hfast avoids unused loads & register pressure. */
	std::vector<uint8_t> key_col_used(req->num_probe_cols, 0);
	for (uint16_t k = 0; k < req->num_keys; ++k)
	{
		if (req->keys[k].probe_col_idx < req->num_probe_cols)
			key_col_used[req->keys[k].probe_col_idx] = 1;
	}

	std::vector<LLVMValueRef> in_data(req->num_probe_cols, nullptr);
	std::vector<LLVMValueRef> in_flags(req->num_probe_cols, nullptr);
	LLVMValueRef v_all_fast = LLVMConstInt(i1, 1, 0);
	for (uint16_t c = 0; c < req->num_probe_cols; ++c)
	{
		if (!key_col_used[c])
			continue;
		const uint32_t base = static_cast<uint32_t>(c) * kColSliceBytes;
		in_data[c] = load_ptr_at(v_probe_cols, base + kColSliceOffData, ptr_i8);
		LLVMValueRef fp = LLVMBuildBitCast(b, gep_byte_const(v_probe_cols, base + kColSliceOffFlags), ptr_i16, "");
		in_flags[c] = LLVMBuildLoad2(b, i16, fp, "");
		const uint16_t want_mask = YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY | YAAP_COL_SLICE_FLAG_ALL_VALID;
		LLVMValueRef is_fast_c = LLVMBuildICmp(
			b, LLVMIntEQ,
			LLVMBuildAnd(b, in_flags[c], LLVMConstInt(i16, want_mask, 0), ""),
			LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), "");
		v_all_fast = LLVMBuildAnd(b, v_all_fast, is_fast_c, "");
	}

	/* ---- Fast dense path: 4x ILP-unrolled main loop + 1x scalar tail ---- */
	LLVMBasicBlockRef bb_f_pre = LLVMAppendBasicBlockInContext(lc, fn, "hfast.pre");
	LLVMBasicBlockRef bb_f4_cond = LLVMAppendBasicBlockInContext(lc, fn, "hfast4.cond");
	LLVMBasicBlockRef bb_f4_body = LLVMAppendBasicBlockInContext(lc, fn, "hfast4.body");
	LLVMBasicBlockRef bb_f1_cond = LLVMAppendBasicBlockInContext(lc, fn, "hfast1.cond");
	LLVMBasicBlockRef bb_f1_body = LLVMAppendBasicBlockInContext(lc, fn, "hfast1.body");

	LLVMPositionBuilderAtEnd(b, bb_f_pre);
	LLVMValueRef v_limit4 = LLVMBuildAnd(b, v_count64, LLVMConstInt(i64, ~3ULL, 0), "limit4");
	LLVMBuildBr(b, bb_f4_cond);

	LLVMPositionBuilderAtEnd(b, bb_f4_cond);
	LLVMValueRef v_i4 = LLVMBuildPhi(b, i64, "i4");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i4, v_limit4, ""), bb_f4_body, bb_f1_cond);

	LLVMPositionBuilderAtEnd(b, bb_f4_body);
	LLVMValueRef idx4[4];
	LLVMValueRef r4[4];
	LLVMValueRef h4[4];
	for (uint32_t lane = 0; lane < 4; ++lane)
	{
		idx4[lane] = (lane == 0) ? v_i4 : LLVMBuildAdd(b, v_i4, LLVMConstInt(i64, lane, 0), "");
		LLVMValueRef rp = LLVMBuildGEP2(b, i16, v_phys_rows, &idx4[lane], 1, "");
		r4[lane] = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, rp, ""), i64, "");
		h4[lane] = LLVMConstInt(i64, 0x9ae16a3b2f90404fULL, 0);
	}
	for (uint16_t k = 0; k < req->num_keys; ++k)
	{
		const YaapJoinKeyColABI &kc = req->keys[k];
		const uint64_t col_salt = 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1u);
		LLVMValueRef v_salt = LLVMConstInt(i64, col_salt, 0);
		LLVMValueRef mixed_lane[4];
		for (uint32_t lane = 0; lane < 4; ++lane)
		{
			LLVMValueRef v = load_dense_hash_val(in_data[kc.probe_col_idx], r4[lane], kc.col_kind);
			mixed_lane[lane] = emit_mix64(b, lc, LLVMBuildAdd(b, v, v_salt, ""));
		}
		for (uint32_t lane = 0; lane < 4; ++lane)
			h4[lane] = emit_mix64(b, lc, LLVMBuildXor(b, h4[lane], mixed_lane[lane], ""));
	}
	LLVMValueRef v_nk = LLVMConstInt(i64, static_cast<uint64_t>(req->num_keys), 0);
	for (uint32_t lane = 0; lane < 4; ++lane)
	{
		h4[lane] = emit_mix64(b, lc, LLVMBuildXor(b, h4[lane], v_nk, ""));
		LLVMBuildStore(b, h4[lane], LLVMBuildGEP2(b, i64, v_out_hashes, &idx4[lane], 1, ""));
	}
	/* Write 4 validity bytes (1,1,1,1) in a single 32-bit store */
	LLVMValueRef vp4 = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, v_out_valid, &v_i4, 1, ""), ptr_i32, "");
	LLVMValueRef st_v4 = LLVMBuildStore(b, LLVMConstInt(i32, 0x01010101u, 0), vp4);
	LLVMSetAlignment(st_v4, 1);

	LLVMValueRef v_i4_next = LLVMBuildAdd(b, v_i4, LLVMConstInt(i64, 4, 0), "");
	LLVMBuildBr(b, bb_f4_cond);
	{
		LLVMValueRef pvals[2] = {LLVMConstInt(i64, 0, 0), v_i4_next};
		LLVMBasicBlockRef pbbs[2] = {bb_f_pre, bb_f4_body};
		LLVMAddIncoming(v_i4, pvals, pbbs, 2);
	}

	/* Scalar tail for remaining 0..3 rows */
	LLVMPositionBuilderAtEnd(b, bb_f1_cond);
	LLVMValueRef v_i1 = LLVMBuildPhi(b, i64, "i1");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i1, v_count64, ""), bb_f1_body, bb_exit);

	LLVMPositionBuilderAtEnd(b, bb_f1_body);
	{
		LLVMValueRef rp = LLVMBuildGEP2(b, i16, v_phys_rows, &v_i1, 1, "");
		LLVMValueRef v_r = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, rp, ""), i64, "");
		LLVMValueRef h = LLVMConstInt(i64, 0x9ae16a3b2f90404fULL, 0);
		for (uint16_t k = 0; k < req->num_keys; ++k)
		{
			const YaapJoinKeyColABI &kc = req->keys[k];
			LLVMValueRef v = load_dense_hash_val(in_data[kc.probe_col_idx], v_r, kc.col_kind);
			const uint64_t col_salt = 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1u);
			LLVMValueRef lane = LLVMBuildAdd(b, v, LLVMConstInt(i64, col_salt, 0), "");
			h = emit_mix64(b, lc, LLVMBuildXor(b, h, emit_mix64(b, lc, lane), ""));
		}
		h = emit_mix64(b, lc, LLVMBuildXor(b, h, v_nk, ""));
		LLVMBuildStore(b, h, LLVMBuildGEP2(b, i64, v_out_hashes, &v_i1, 1, ""));
		LLVMBuildStore(b, LLVMConstInt(i8, 1, 0), LLVMBuildGEP2(b, i8, v_out_valid, &v_i1, 1, ""));
	}
	LLVMValueRef v_i1_next = LLVMBuildAdd(b, v_i1, LLVMConstInt(i64, 1, 0), "");
	LLVMBuildBr(b, bb_f1_cond);
	{
		LLVMValueRef pvals[2] = {v_limit4, v_i1_next};
		LLVMBasicBlockRef pbbs[2] = {bb_f4_cond, bb_f1_body};
		LLVMAddIncoming(v_i1, pvals, pbbs, 2);
	}

	/* ---- General path (dict / const / nullable) ---- */
	LLVMBasicBlockRef bb_g_pre = LLVMAppendBasicBlockInContext(lc, fn, "hgen.pre");
	LLVMBasicBlockRef bb_g_cond = LLVMAppendBasicBlockInContext(lc, fn, "hgen.cond");
	LLVMBasicBlockRef bb_g_body = LLVMAppendBasicBlockInContext(lc, fn, "hgen.body");
	LLVMBasicBlockRef bb_g_null = LLVMAppendBasicBlockInContext(lc, fn, "hgen.null");
	LLVMBasicBlockRef bb_g_latch = LLVMAppendBasicBlockInContext(lc, fn, "hgen.latch");

	LLVMPositionBuilderAtEnd(b, bb_g_pre);
	std::vector<LLVMValueRef> in_validity(req->num_probe_cols, nullptr);
	std::vector<LLVMValueRef> in_dict(req->num_probe_cols, nullptr);
	for (uint16_t c = 0; c < req->num_probe_cols; ++c)
	{
		if (!key_col_used[c])
			continue;
		const uint32_t base = static_cast<uint32_t>(c) * kColSliceBytes;
		in_validity[c] = load_ptr_at(v_probe_cols, base + kColSliceOffValidity, ptr_i64);
		in_dict[c] = load_ptr_at(v_probe_cols, base + kColSliceOffDict, ptr_i16);
	}
	LLVMBuildBr(b, bb_g_cond);

	LLVMPositionBuilderAtEnd(b, bb_g_cond);
	LLVMValueRef v_ig = LLVMBuildPhi(b, i32, "ig");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_ig, v_count32, ""), bb_g_body, bb_exit);

	LLVMPositionBuilderAtEnd(b, bb_g_body);
	{
		LLVMValueRef rp = LLVMBuildGEP2(b, i16, v_phys_rows, &v_ig, 1, "");
		LLVMValueRef v_row = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, rp, ""), i32, "phys");
		LLVMValueRef h = LLVMConstInt(i64, 0x9ae16a3b2f90404fULL, 0);
		for (uint16_t k = 0; k < req->num_keys; ++k)
		{
			const YaapJoinKeyColABI &kc = req->keys[k];
			LLVMValueRef val_i64 = nullptr;
			LLVMValueRef valid_i1 = nullptr;
			emit_slice_load_i64(b, lc, fn, 2500u + k, /*dense_nonnull=*/false,
								in_data[kc.probe_col_idx], in_validity[kc.probe_col_idx],
								in_dict[kc.probe_col_idx], in_flags[kc.probe_col_idx],
								v_row, join_col_kind_to_elem_kind(kc.col_kind),
								&val_i64, &valid_i1);

			LLVMBasicBlockRef bb_ok = l_bb_append_v(fn, "hgen.k%u.ok", k);
			LLVMBuildCondBr(b, valid_i1, bb_ok, bb_g_null);
			LLVMPositionBuilderAtEnd(b, bb_ok);

			LLVMValueRef hash_val = mask_val_for_hash(b, lc, val_i64, kc.col_kind);
			const uint64_t col_salt = 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1u);
			LLVMValueRef lane = LLVMBuildAdd(b, hash_val, LLVMConstInt(i64, col_salt, 0), "");
			h = emit_mix64(b, lc, LLVMBuildXor(b, h, emit_mix64(b, lc, lane), ""));
		}
		h = emit_mix64(b, lc, LLVMBuildXor(b, h, v_nk, ""));
		LLVMBuildStore(b, h, LLVMBuildGEP2(b, i64, v_out_hashes, &v_ig, 1, ""));
		LLVMBuildStore(b, LLVMConstInt(i8, 1, 0), LLVMBuildGEP2(b, i8, v_out_valid, &v_ig, 1, ""));
		LLVMBuildBr(b, bb_g_latch);
	}

	LLVMPositionBuilderAtEnd(b, bb_g_null);
	LLVMBuildStore(b, LLVMConstInt(i8, 0, 0), LLVMBuildGEP2(b, i8, v_out_valid, &v_ig, 1, ""));
	LLVMBuildBr(b, bb_g_latch);

	LLVMPositionBuilderAtEnd(b, bb_g_latch);
	LLVMValueRef v_ig_next = LLVMBuildAdd(b, v_ig, LLVMConstInt(i32, 1, 0), "");
	LLVMBuildBr(b, bb_g_cond);
	{
		LLVMValueRef pvals[2] = {LLVMConstInt(i32, 0, 0), v_ig_next};
		LLVMBasicBlockRef pbbs[2] = {bb_g_pre, bb_g_latch};
		LLVMAddIncoming(v_ig, pvals, pbbs, 2);
	}

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMBuildCondBr(b, v_all_fast, bb_f_pre, bb_g_pre);

	LLVMPositionBuilderAtEnd(b, bb_exit);
	LLVMBuildRetVoid(b);

	LLVMDisposeBuilder(b);
	return fn;
}

static LLVMValueRef
build_join_match_key_fn(LLVMModuleRef mod,
						const YaapJoinProbeJitRequest *req,
						const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef f64 = LLVMDoubleTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kColSliceOffDict = 16u;
	constexpr uint32_t kColSliceOffFlags = 24u;
	constexpr uint16_t kFastWantMask =
		YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY | YAAP_COL_SLICE_FLAG_ALL_VALID;

	LLVMTypeRef pt[4] = {ptr_i8, i16, ptr_i8, ptr_i8};
	LLVMTypeRef fn_sig = LLVMFunctionType(i32, pt, 4, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);

	LLVMValueRef v_probe_cols = LLVMGetParam(fn, 0);
	LLVMValueRef v_phys16 = LLVMGetParam(fn, 1);
	LLVMValueRef v_build_key_row = LLVMGetParam(fn, 2);
	LLVMValueRef v_build_payload_row = LLVMGetParam(fn, 3);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};
	auto load_build_val = [&](LLVMValueRef row_i8p, uint32_t byte_off, uint8_t col_kind) -> LLVMValueRef {
		LLVMValueRef ep = gep_byte_const(row_i8p, byte_off);
		switch (static_cast<YaapJoinColKind>(col_kind))
		{
			case YAAP_JOIN_COL_UINT8:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, ep, ""), i64, "");
			case YAAP_JOIN_COL_INT16:
				return LLVMBuildSExt(b, LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, ep, ptr_i16, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT32:
				return LLVMBuildSExt(b, LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, ep, ptr_i32, ""), ""), i64, "");
			case YAAP_JOIN_COL_UINT32:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, ep, ptr_i32, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT64:
			case YAAP_JOIN_COL_FLOAT64:
			default:
				return LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, ep, ptr_i64, ""), "");
		}
	};
	auto load_probe_dense_val = [&](LLVMValueRef data_i8p, LLVMValueRef row64, uint8_t col_kind) -> LLVMValueRef {
		switch (static_cast<YaapJoinColKind>(col_kind))
		{
			case YAAP_JOIN_COL_UINT8:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, data_i8p, &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT16:
				return LLVMBuildSExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, data_i8p, ptr_i16, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT32:
				return LLVMBuildSExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, data_i8p, ptr_i32, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_UINT32:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, data_i8p, ptr_i32, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT64:
			case YAAP_JOIN_COL_FLOAT64:
			default:
				return LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, data_i8p, ptr_i64, ""), &row64, 1, ""), "");
		}
	};

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMBasicBlockRef bb_fail = LLVMAppendBasicBlockInContext(lc, fn, "match.fail");

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMValueRef v_row64 = LLVMBuildZExt(b, v_phys16, i64, "phys64");
	LLVMValueRef v_row32 = LLVMBuildTrunc(b, v_row64, i32, "phys32");

	/* Lazy per-key evaluation: load ONLY the current key's probe slice and compare immediately.
	 * On key-0 mismatch (~95%+ of chain probes), keys 1..N, build validity, and residual filters
	 * are never even touched. */
	auto emit_lazy_probe_cmp = [&](uint16_t probe_col_idx, uint8_t col_kind,
								   LLVMValueRef b_val, bool is_filter, uint8_t cmp_op,
								   uint32_t tag, const char *label) {
		const uint32_t sb = static_cast<uint32_t>(probe_col_idx) * kColSliceBytes;
		LLVMValueRef p_data = load_ptr_at(v_probe_cols, sb + kColSliceOffData, ptr_i8);
		LLVMValueRef p_flags = LLVMBuildLoad2(
			b, i16, LLVMBuildBitCast(b, gep_byte_const(v_probe_cols, sb + kColSliceOffFlags), ptr_i16, ""), "");
		LLVMValueRef is_fast = LLVMBuildICmp(
			b, LLVMIntEQ,
			LLVMBuildAnd(b, p_flags, LLVMConstInt(i16, kFastWantMask, 0), ""),
			LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), "");

		LLVMBasicBlockRef bb_fast = l_bb_append_v(fn, "%s.fast", label);
		LLVMBasicBlockRef bb_slow = l_bb_append_v(fn, "%s.slow", label);
		LLVMBasicBlockRef bb_next = l_bb_append_v(fn, "%s.ok", label);
		LLVMBuildCondBr(b, is_fast, bb_fast, bb_slow);

		auto emit_cmp = [&](LLVMValueRef p_val) -> LLVMValueRef {
			if (!is_filter)
			{
				if (col_kind == YAAP_JOIN_COL_FLOAT64)
					return LLVMBuildICmp(b, LLVMIntEQ,
										 emit_canon_f64_bits(b, lc, p_val),
										 emit_canon_f64_bits(b, lc, b_val), "");
				return LLVMBuildICmp(b, LLVMIntEQ, p_val, b_val, "");
			}
			if (col_kind == YAAP_JOIN_COL_FLOAT64)
				return LLVMBuildFCmp(b, micro_cmp_to_llvm_real_pred(cmp_op),
									 LLVMBuildBitCast(b, p_val, f64, ""),
									 LLVMBuildBitCast(b, b_val, f64, ""), "");
			const bool is_u = (col_kind == YAAP_JOIN_COL_UINT8 || col_kind == YAAP_JOIN_COL_UINT32);
			return LLVMBuildICmp(b, micro_cmp_to_llvm_int_pred(cmp_op, is_u), p_val, b_val, "");
		};

		/* Fast flat-nonnull branch */
		LLVMPositionBuilderAtEnd(b, bb_fast);
		LLVMValueRef p_fast = load_probe_dense_val(p_data, v_row64, col_kind);
		LLVMBuildCondBr(b, emit_cmp(p_fast), bb_next, bb_fail);

		/* Slow dict/const/nullable branch */
		LLVMPositionBuilderAtEnd(b, bb_slow);
		LLVMValueRef p_vw = load_ptr_at(v_probe_cols, sb + kColSliceOffValidity, ptr_i64);
		LLVMValueRef p_dt = load_ptr_at(v_probe_cols, sb + kColSliceOffDict, ptr_i16);
		LLVMValueRef p_slow = nullptr;
		LLVMValueRef p_valid = nullptr;
		emit_slice_load_i64(b, lc, fn, tag, /*dense_nonnull=*/false,
							p_data, p_vw, p_dt, p_flags,
							v_row32, join_col_kind_to_elem_kind(col_kind),
							&p_slow, &p_valid);
		LLVMValueRef slow_ok = LLVMBuildAnd(b, p_valid, emit_cmp(p_slow), "");
		LLVMBuildCondBr(b, slow_ok, bb_next, bb_fail);

		LLVMPositionBuilderAtEnd(b, bb_next);
	};

	/* 1. Compare all join keys lazily */
	for (uint16_t k = 0; k < req->num_keys; ++k)
	{
		const YaapJoinKeyColABI &kc = req->keys[k];
		LLVMValueRef b_val = load_build_val(v_build_key_row, kc.build_key_offset, kc.col_kind);
		char lbl[32];
		std::snprintf(lbl, sizeof(lbl), "k%u", k);
		emit_lazy_probe_cmp(kc.probe_col_idx, kc.col_kind, b_val, /*is_filter=*/false, 0, 3000u + k, lbl);
	}

	/* 2. Coalesced build-key validity check (1 byte load per touched validity byte) */
	if (req->build_key_has_validity)
	{
		uint32_t max_byte = 0;
		for (uint16_t k = 0; k < req->num_keys; ++k)
			max_byte = std::max<uint32_t>(max_byte, req->keys[k].build_key_col_idx >> 3);
		std::vector<uint8_t> masks(max_byte + 1u, 0);
		for (uint16_t k = 0; k < req->num_keys; ++k)
			masks[req->keys[k].build_key_col_idx >> 3] |= static_cast<uint8_t>(1u << (req->keys[k].build_key_col_idx & 7u));
		for (uint32_t bi = 0; bi <= max_byte; ++bi)
		{
			if (masks[bi] == 0)
				continue;
			LLVMValueRef bbyte = LLVMBuildLoad2(b, i8, gep_byte_const(v_build_key_row, req->build_key_validity_offset + bi), "");
			LLVMValueRef any_null = LLVMBuildICmp(
				b, LLVMIntNE, LLVMBuildAnd(b, bbyte, LLVMConstInt(i8, masks[bi], 0), ""),
				LLVMConstInt(i8, 0, 0), "");
			LLVMBasicBlockRef bb_nn = l_bb_append_v(fn, "bk.val%u.ok", bi);
			LLVMBuildCondBr(b, any_null, bb_fail, bb_nn);
			LLVMPositionBuilderAtEnd(b, bb_nn);
		}
	}

	/* 3. Residual filters (only reached when all join keys matched!) */
	for (uint16_t f = 0; f < req->num_filters; ++f)
	{
		const YaapJoinResidualFilterABI &rf = req->filters[f];
		LLVMValueRef b_val = load_build_val(v_build_payload_row, rf.build_col_offset, rf.col_kind);
		char lbl[32];
		std::snprintf(lbl, sizeof(lbl), "rf%u", f);
		emit_lazy_probe_cmp(rf.probe_col_idx, rf.col_kind, b_val, /*is_filter=*/true, rf.cmp_op, 3200u + f, lbl);
	}

	/* 4. Coalesced build-row validity check for residual filter columns */
	if (req->build_row_has_validity && req->num_filters > 0)
	{
		uint32_t max_byte = 0;
		for (uint16_t f = 0; f < req->num_filters; ++f)
			max_byte = std::max<uint32_t>(max_byte, req->filters[f].build_col_idx >> 3);
		std::vector<uint8_t> masks(max_byte + 1u, 0);
		for (uint16_t f = 0; f < req->num_filters; ++f)
			masks[req->filters[f].build_col_idx >> 3] |= static_cast<uint8_t>(1u << (req->filters[f].build_col_idx & 7u));
		for (uint32_t bi = 0; bi <= max_byte; ++bi)
		{
			if (masks[bi] == 0)
				continue;
			LLVMValueRef bbyte = LLVMBuildLoad2(b, i8, gep_byte_const(v_build_payload_row, req->build_row_validity_offset + bi), "");
			LLVMValueRef any_null = LLVMBuildICmp(
				b, LLVMIntNE, LLVMBuildAnd(b, bbyte, LLVMConstInt(i8, masks[bi], 0), ""),
				LLVMConstInt(i8, 0, 0), "");
			LLVMBasicBlockRef bb_nn = l_bb_append_v(fn, "br.val%u.ok", bi);
			LLVMBuildCondBr(b, any_null, bb_fail, bb_nn);
			LLVMPositionBuilderAtEnd(b, bb_nn);
		}
	}

	LLVMBuildRet(b, LLVMConstInt(i32, 1, 0));

	LLVMPositionBuilderAtEnd(b, bb_fail);
	LLVMBuildRet(b, LLVMConstInt(i32, 0, 0));

	LLVMDisposeBuilder(b);
	return fn;
}

static LLVMValueRef
build_join_probe_batch_fn(LLVMModuleRef mod,
						  const YaapJoinProbeJitRequest *req,
						  const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef f64 = LLVMDoubleTypeInContext(lc);
	LLVMTypeRef void_ty = LLVMVoidTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffFlags = 24u;
	constexpr uint16_t kFastWantMask =
		YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY | YAAP_COL_SLICE_FLAG_ALL_VALID;

	/* int32_t fn(probe_cols, phys_rows, count, ht, max_matches,
	 *            out_probe_phys, out_build_idx, out_rows_consumed,
	 *            out_resume_build_idx, out_resume_salt) */
	LLVMTypeRef pt[10] = {
		ptr_i8, ptr_i16, i16, ptr_i8, i16,
		ptr_i16, ptr_i32, ptr_i16, ptr_i32, ptr_i16
	};
	LLVMTypeRef fn_sig = LLVMFunctionType(i32, pt, 10, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMPositionBuilderAtEnd(b, bb_entry);

	if (req->probe_mode > YAAP_JOIN_PROBE_MODE_BUILD_SEMI ||
		(req->num_filters > 0 && req->filters == nullptr))
	{
		LLVMBuildRet(b, LLVMConstInt(i32, static_cast<uint64_t>(YAAP_JOIN_PROBE_FALLBACK), 1));
		LLVMDisposeBuilder(b);
		return fn;
	}
	const uint8_t pmode = req->probe_mode;
	const bool is_semi = (pmode == YAAP_JOIN_PROBE_MODE_SEMI);
	const bool is_left = (pmode == YAAP_JOIN_PROBE_MODE_LEFT);
	const bool is_build_semi = (pmode == YAAP_JOIN_PROBE_MODE_BUILD_SEMI);
	const bool has_filters = (req->num_filters > 0);

	LLVMValueRef v_probe_cols = LLVMGetParam(fn, 0);
	LLVMValueRef v_phys_rows = LLVMGetParam(fn, 1);
	LLVMValueRef v_count16 = LLVMGetParam(fn, 2);
	LLVMValueRef v_ht = LLVMGetParam(fn, 3);
	LLVMValueRef v_max_matches16 = LLVMGetParam(fn, 4);
	LLVMValueRef v_out_probe_phys = LLVMGetParam(fn, 5);
	LLVMValueRef v_out_build_idx = LLVMGetParam(fn, 6);
	LLVMValueRef v_out_rows_consumed = LLVMGetParam(fn, 7);
	LLVMValueRef v_out_resume_idx = LLVMGetParam(fn, 8);
	LLVMValueRef v_out_resume_salt = LLVMGetParam(fn, 9);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};
	auto load_u32_at = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		return LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_i32, ""), "");
	};
	auto load_u64_at = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		return LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_i64, ""), "");
	};
	auto load_dense_hash_val = [&](LLVMValueRef data_i8p, LLVMValueRef row64, uint8_t col_kind) -> LLVMValueRef {
		switch (static_cast<YaapJoinColKind>(col_kind))
		{
			case YAAP_JOIN_COL_UINT8:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, data_i8p, &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT16:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, data_i8p, ptr_i16, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT32:
			case YAAP_JOIN_COL_UINT32:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, data_i8p, ptr_i32, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_FLOAT64:
				return emit_canon_f64_bits(b, lc,
					LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, data_i8p, ptr_i64, ""), &row64, 1, ""), ""));
			case YAAP_JOIN_COL_INT64:
			default:
				return LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, data_i8p, ptr_i64, ""), &row64, 1, ""), "");
		}
	};
	auto load_probe_cmp_val = [&](LLVMValueRef data_i8p, LLVMValueRef row64, uint8_t col_kind, bool raw_f64 = false) -> LLVMValueRef {
		switch (static_cast<YaapJoinColKind>(col_kind))
		{
			case YAAP_JOIN_COL_UINT8:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, data_i8p, &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT16:
				return LLVMBuildSExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, data_i8p, ptr_i16, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_INT32:
				return LLVMBuildSExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, data_i8p, ptr_i32, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_UINT32:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, data_i8p, ptr_i32, ""), &row64, 1, ""), ""), i64, "");
			case YAAP_JOIN_COL_FLOAT64:
			{
				LLVMValueRef raw = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, data_i8p, ptr_i64, ""), &row64, 1, ""), "");
				return raw_f64 ? raw : emit_canon_f64_bits(b, lc, raw);
			}
			case YAAP_JOIN_COL_INT64:
			default:
				return LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, data_i8p, ptr_i64, ""), &row64, 1, ""), "");
		}
	};
	auto load_build_cmp_val = [&](LLVMValueRef row_i8p, uint32_t byte_off, uint8_t col_kind, bool raw_f64 = false) -> LLVMValueRef {
		LLVMValueRef ep = gep_byte_const(row_i8p, byte_off);
		switch (static_cast<YaapJoinColKind>(col_kind))
		{
			case YAAP_JOIN_COL_UINT8:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, ep, ""), i64, "");
			case YAAP_JOIN_COL_INT16:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, ep, ptr_i16, ""), "");
				LLVMSetAlignment(ld, 1);
				return LLVMBuildSExt(b, ld, i64, "");
			}
			case YAAP_JOIN_COL_INT32:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, ep, ptr_i32, ""), "");
				LLVMSetAlignment(ld, 1);
				return LLVMBuildSExt(b, ld, i64, "");
			}
			case YAAP_JOIN_COL_UINT32:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, ep, ptr_i32, ""), "");
				LLVMSetAlignment(ld, 1);
				return LLVMBuildZExt(b, ld, i64, "");
			}
			case YAAP_JOIN_COL_FLOAT64:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, ep, ptr_i64, ""), "");
				LLVMSetAlignment(ld, 1);
				return raw_f64 ? ld : emit_canon_f64_bits(b, lc, ld);
			}
			case YAAP_JOIN_COL_INT64:
			default:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, ep, ptr_i64, ""), "");
				LLVMSetAlignment(ld, 1);
				return ld;
			}
		}
	};

	/* Declare @llvm.prefetch.p0(ptr, i32 rw, i32 locality, i32 cache_type) */
	LLVMTypeRef pf_pt[4] = {ptr_i8, i32, i32, i32};
	LLVMTypeRef pf_ty = LLVMFunctionType(void_ty, pf_pt, 4, 0);
	LLVMValueRef fn_prefetch = LLVMGetNamedFunction(mod, "llvm.prefetch.p0");
	if (fn_prefetch == nullptr)
		fn_prefetch = LLVMAddFunction(mod, "llvm.prefetch.p0", pf_ty);
	auto emit_prefetch = [&](LLVMValueRef addr_i8p) {
		LLVMValueRef args[4] = {
			addr_i8p,
			LLVMConstInt(i32, 0, 0), /* read */
			LLVMConstInt(i32, 1, 0), /* low temporal locality */
			LLVMConstInt(i32, 1, 0)  /* data cache */
		};
		LLVMBuildCall2(b, pf_ty, fn_prefetch, args, 4, "");
	};

	LLVMBasicBlockRef bb_fallback = LLVMAppendBasicBlockInContext(lc, fn, "ret.fallback");
	LLVMBasicBlockRef bb_err_part = LLVMAppendBasicBlockInContext(lc, fn, "ret.err_part");
	LLVMBasicBlockRef bb_err_bnds = LLVMAppendBasicBlockInContext(lc, fn, "ret.err_bnds");
	LLVMBasicBlockRef bb_zero = LLVMAppendBasicBlockInContext(lc, fn, "ret.zero");
	LLVMBasicBlockRef bb_check_fast = LLVMAppendBasicBlockInContext(lc, fn, "check.fast");

	/* Stack scratch for 3-stage prefetch (max 64 rows, 512 bytes total in L1) */
	LLVMValueRef v_bkt_arr = LLVMBuildAlloca(b, LLVMArrayType(i32, 64), "bkt_arr");
	LLVMValueRef v_salt_arr = LLVMBuildAlloca(b, LLVMArrayType(i16, 64), "salt_arr");
	LLVMValueRef v_head_arr = LLVMBuildAlloca(b, LLVMArrayType(i32, 64), "head_arr");
	LLVMValueRef v_matches_slot = LLVMBuildAlloca(b, i32, "matches_slot");
	LLVMValueRef v_matched_row_slot = is_left ? LLVMBuildAlloca(b, i1, "matched_row_slot") : nullptr;
	LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), v_matches_slot);
	LLVMValueRef v_bkt_p = LLVMBuildBitCast(b, v_bkt_arr, ptr_i32, "");
	LLVMValueRef v_salt_p = LLVMBuildBitCast(b, v_salt_arr, ptr_i16, "");
	LLVMValueRef v_head_p = LLVMBuildBitCast(b, v_head_arr, ptr_i32, "");

	LLVMValueRef v_count64 = LLVMBuildZExt(b, v_count16, i64, "count64");
	LLVMValueRef v_max_matches32 = LLVMBuildZExt(b, v_max_matches16, i32, "max_matches32");

	LLVMValueRef is_zero = LLVMBuildICmp(b, LLVMIntEQ, v_count16, LLVMConstInt(i16, 0, 0), "");
	LLVMBasicBlockRef bb_chk64 = LLVMAppendBasicBlockInContext(lc, fn, "chk64");
	LLVMBuildCondBr(b, is_zero, bb_zero, bb_chk64);

	LLVMPositionBuilderAtEnd(b, bb_chk64);
	LLVMValueRef too_big = LLVMBuildICmp(b, LLVMIntUGT, v_count16, LLVMConstInt(i16, 64, 0), "");
	LLVMValueRef no_room = LLVMBuildICmp(b, LLVMIntEQ, v_max_matches16, LLVMConstInt(i16, 0, 0), "");
	LLVMBuildCondBr(b, LLVMBuildOr(b, too_big, no_room, ""), bb_fallback, bb_check_fast);

	LLVMPositionBuilderAtEnd(b, bb_check_fast);
	std::vector<uint8_t> col_used(req->num_probe_cols, 0);
	for (uint16_t k = 0; k < req->num_keys; ++k)
	{
		if (req->keys[k].probe_col_idx < req->num_probe_cols)
			col_used[req->keys[k].probe_col_idx] = 1;
	}
	for (uint16_t f = 0; f < req->num_filters; ++f)
	{
		if (req->filters[f].probe_col_idx < req->num_probe_cols)
			col_used[req->filters[f].probe_col_idx] = 1;
	}
	std::vector<LLVMValueRef> in_data(req->num_probe_cols, nullptr);
	LLVMValueRef v_all_fast = LLVMConstInt(i1, 1, 0);
	for (uint16_t c = 0; c < req->num_probe_cols; ++c)
	{
		if (!col_used[c])
			continue;
		const uint32_t base = static_cast<uint32_t>(c) * kColSliceBytes;
		in_data[c] = load_ptr_at(v_probe_cols, base + kColSliceOffData, ptr_i8);
		LLVMValueRef fl = LLVMBuildLoad2(
			b, i16, LLVMBuildBitCast(b, gep_byte_const(v_probe_cols, base + kColSliceOffFlags), ptr_i16, ""), "");
		LLVMValueRef is_fast_c = LLVMBuildICmp(
			b, LLVMIntEQ,
			LLVMBuildAnd(b, fl, LLVMConstInt(i16, kFastWantMask, 0), ""),
			LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), "");
		v_all_fast = LLVMBuildAnd(b, v_all_fast, is_fast_c, "");
	}

	LLVMBasicBlockRef bb_s1_pre = LLVMAppendBasicBlockInContext(lc, fn, "s1.pre");
	LLVMBuildCondBr(b, v_all_fast, bb_s1_pre, bb_fallback);

	/* Load YaapJoinHashTableABI fields once into registers */
	LLVMPositionBuilderAtEnd(b, bb_s1_pre);
	LLVMValueRef v_bkt_offsets = load_ptr_at(v_ht, 0u, ptr_i32);
	LLVMValueRef v_bkt_masks = load_ptr_at(v_ht, 8u, ptr_i32);
	LLVMValueRef v_batch_heads = load_ptr_at(v_ht, 16u, ptr_i32);
	LLVMValueRef v_salts = load_ptr_at(v_ht, 24u, ptr_i16);
	LLVMValueRef v_links = load_ptr_at(v_ht, 32u, ptr_i32);
	LLVMValueRef v_key_refs = load_ptr_at(v_ht, 40u, ptr_i64);
	LLVMValueRef v_seg_bases = load_ptr_at(v_ht, 48u, ptr_ptr_i8);
	LLVMValueRef v_part_mask64 = load_u64_at(v_ht, 56u);
	LLVMValueRef v_part_shift64 = LLVMBuildZExt(b, load_u32_at(v_ht, 64u), i64, "pshift");
	LLVMValueRef v_part_mask32 = load_u32_at(v_ht, 68u);
	LLVMValueRef v_batch_row_count = load_u32_at(v_ht, 72u);
	LLVMValueRef v_segment_count = load_u32_at(v_ht, 76u);
	LLVMValueRef v_row_refs = nullptr;
	if (has_filters)
	{
		LLVMValueRef raw_rr = load_ptr_at(v_ht, 80u, ptr_i64);
		LLVMValueRef rr_null = LLVMBuildICmp(b, LLVMIntEQ, raw_rr, LLVMConstPointerNull(ptr_i64), "");
		v_row_refs = LLVMBuildSelect(b, rr_null, v_key_refs, raw_rr, "eff_row_refs");
	}
	LLVMValueRef v_skip_bm = is_build_semi ? load_ptr_at(v_ht, 88u, ptr_i32) : nullptr;
	LLVMValueRef v_has_skip_bm = is_build_semi
		? LLVMBuildICmp(b, LLVMIntNE, v_skip_bm, LLVMConstPointerNull(ptr_i32), "has_skip_bm")
		: nullptr;

	LLVMValueRef v_limit4 = LLVMBuildAnd(b, v_count64, LLVMConstInt(i64, ~3ULL, 0), "limit4");
	LLVMValueRef v_nk = LLVMConstInt(i64, static_cast<uint64_t>(req->num_keys), 0);

	/* Helper: map computed 64-bit hash -> bkt_arr[idx], salt_arr[idx], prefetch batch_heads[bkt] */
	auto emit_hash_to_bucket = [&](LLVMValueRef idx64, LLVMValueRef h, const char *lbl) {
		LLVMValueRef part32 = LLVMBuildAnd(
			b, LLVMBuildTrunc(b, LLVMBuildLShr(b, h, v_part_shift64, ""), i32, ""), v_part_mask32, "");
		LLVMValueRef part64 = LLVMBuildZExt(b, part32, i64, "");
		LLVMValueRef bit = LLVMBuildAnd(
			b, LLVMBuildLShr(b, v_part_mask64, part64, ""), LLVMConstInt(i64, 1, 0), "");
		LLVMBasicBlockRef bb_ok = l_bb_append_v(fn, "%s.pok", lbl);
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntNE, bit, LLVMConstInt(i64, 0, 0), ""), bb_ok, bb_err_part);
		LLVMPositionBuilderAtEnd(b, bb_ok);

		LLVMValueRef boff = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_bkt_offsets, &part64, 1, ""), "");
		LLVMValueRef bmsk = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_bkt_masks, &part64, 1, ""), "");
		LLVMValueRef bkt32 = LLVMBuildAdd(b, boff, LLVMBuildAnd(b, LLVMBuildTrunc(b, h, i32, ""), bmsk, ""), "");
		LLVMValueRef salt16 = LLVMBuildTrunc(b, LLVMBuildLShr(b, h, LLVMConstInt(i64, 48, 0), ""), i16, "");
		LLVMBuildStore(b, bkt32, LLVMBuildGEP2(b, i32, v_bkt_p, &idx64, 1, ""));
		LLVMBuildStore(b, salt16, LLVMBuildGEP2(b, i16, v_salt_p, &idx64, 1, ""));

		LLVMValueRef bkt64 = LLVMBuildZExt(b, bkt32, i64, "");
		LLVMValueRef head_ptr = LLVMBuildGEP2(b, i32, v_batch_heads, &bkt64, 1, "");
		emit_prefetch(LLVMBuildBitCast(b, head_ptr, ptr_i8, ""));
	};

	/* ---- Stage 1: 4x ILP unrolled hash -> bucket + prefetch batch_heads ---- */
	LLVMBasicBlockRef bb_s1_4_cond = LLVMAppendBasicBlockInContext(lc, fn, "s1.4.cond");
	LLVMBasicBlockRef bb_s1_4_body = LLVMAppendBasicBlockInContext(lc, fn, "s1.4.body");
	LLVMBasicBlockRef bb_s1_1_cond = LLVMAppendBasicBlockInContext(lc, fn, "s1.1.cond");
	LLVMBasicBlockRef bb_s1_1_body = LLVMAppendBasicBlockInContext(lc, fn, "s1.1.body");
	LLVMBasicBlockRef bb_s2_cond = LLVMAppendBasicBlockInContext(lc, fn, "s2.cond");

	LLVMBuildBr(b, bb_s1_4_cond);

	LLVMPositionBuilderAtEnd(b, bb_s1_4_cond);
	LLVMValueRef v_i4 = LLVMBuildPhi(b, i64, "s1_i4");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i4, v_limit4, ""), bb_s1_4_body, bb_s1_1_cond);

	LLVMPositionBuilderAtEnd(b, bb_s1_4_body);
	{
		LLVMValueRef idx4[4], r4[4], h4[4];
		for (uint32_t lane = 0; lane < 4; ++lane)
		{
			idx4[lane] = (lane == 0) ? v_i4 : LLVMBuildAdd(b, v_i4, LLVMConstInt(i64, lane, 0), "");
			r4[lane] = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, v_phys_rows, &idx4[lane], 1, ""), ""), i64, "");
			h4[lane] = LLVMConstInt(i64, 0x9ae16a3b2f90404fULL, 0);
		}
		for (uint16_t k = 0; k < req->num_keys; ++k)
		{
			const YaapJoinKeyColABI &kc = req->keys[k];
			LLVMValueRef v_salt = LLVMConstInt(i64, 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1u), 0);
			LLVMValueRef mixed[4];
			for (uint32_t lane = 0; lane < 4; ++lane)
			{
				LLVMValueRef v = load_dense_hash_val(in_data[kc.probe_col_idx], r4[lane], kc.col_kind);
				mixed[lane] = emit_mix64(b, lc, LLVMBuildAdd(b, v, v_salt, ""));
			}
			for (uint32_t lane = 0; lane < 4; ++lane)
				h4[lane] = emit_mix64(b, lc, LLVMBuildXor(b, h4[lane], mixed[lane], ""));
		}
		for (uint32_t lane = 0; lane < 4; ++lane)
		{
			h4[lane] = emit_mix64(b, lc, LLVMBuildXor(b, h4[lane], v_nk, ""));
			char lbl[24];
			std::snprintf(lbl, sizeof(lbl), "s1_4_l%u", lane);
			emit_hash_to_bucket(idx4[lane], h4[lane], lbl);
		}
		LLVMValueRef v_i4_next = LLVMBuildAdd(b, v_i4, LLVMConstInt(i64, 4, 0), "");
		LLVMBasicBlockRef bb_s1_4_end = LLVMGetInsertBlock(b);
		LLVMBuildBr(b, bb_s1_4_cond);
		LLVMValueRef pvals[2] = {LLVMConstInt(i64, 0, 0), v_i4_next};
		LLVMBasicBlockRef pbbs[2] = {bb_s1_pre, bb_s1_4_end};
		LLVMAddIncoming(v_i4, pvals, pbbs, 2);
	}

	/* Scalar tail for Stage 1 */
	LLVMPositionBuilderAtEnd(b, bb_s1_1_cond);
	LLVMValueRef v_i1 = LLVMBuildPhi(b, i64, "s1_i1");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i1, v_count64, ""), bb_s1_1_body, bb_s2_cond);

	LLVMPositionBuilderAtEnd(b, bb_s1_1_body);
	{
		LLVMValueRef r = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, v_phys_rows, &v_i1, 1, ""), ""), i64, "");
		LLVMValueRef h = LLVMConstInt(i64, 0x9ae16a3b2f90404fULL, 0);
		for (uint16_t k = 0; k < req->num_keys; ++k)
		{
			const YaapJoinKeyColABI &kc = req->keys[k];
			LLVMValueRef v = load_dense_hash_val(in_data[kc.probe_col_idx], r, kc.col_kind);
			LLVMValueRef lane = LLVMBuildAdd(b, v, LLVMConstInt(i64, 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1u), 0), "");
			h = emit_mix64(b, lc, LLVMBuildXor(b, h, emit_mix64(b, lc, lane), ""));
		}
		h = emit_mix64(b, lc, LLVMBuildXor(b, h, v_nk, ""));
		emit_hash_to_bucket(v_i1, h, "s1_1");
		LLVMValueRef v_i1_next = LLVMBuildAdd(b, v_i1, LLVMConstInt(i64, 1, 0), "");
		LLVMBasicBlockRef bb_s1_1_end = LLVMGetInsertBlock(b);
		LLVMBuildBr(b, bb_s1_1_cond);
		LLVMValueRef pvals[2] = {v_limit4, v_i1_next};
		LLVMBasicBlockRef pbbs[2] = {bb_s1_4_cond, bb_s1_1_end};
		LLVMAddIncoming(v_i1, pvals, pbbs, 2);
	}

	/* ---- Stage 2: Load bucket heads + prefetch salts[cur] & links[cur] ---- */
	LLVMBasicBlockRef bb_s2_body = LLVMAppendBasicBlockInContext(lc, fn, "s2.body");
	LLVMBasicBlockRef bb_s2_pf = LLVMAppendBasicBlockInContext(lc, fn, "s2.pf");
	LLVMBasicBlockRef bb_s2_latch = LLVMAppendBasicBlockInContext(lc, fn, "s2.latch");
	LLVMBasicBlockRef bb_s3_cond = LLVMAppendBasicBlockInContext(lc, fn, "s3.cond");

	LLVMPositionBuilderAtEnd(b, bb_s2_cond);
	LLVMValueRef v_i2 = LLVMBuildPhi(b, i64, "s2_i");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i2, v_count64, ""), bb_s2_body, bb_s3_cond);

	LLVMPositionBuilderAtEnd(b, bb_s2_body);
	{
		LLVMValueRef bkt64 = LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_bkt_p, &v_i2, 1, ""), ""), i64, "");
		LLVMValueRef cur = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_batch_heads, &bkt64, 1, ""), "");
		LLVMBuildStore(b, cur, LLVMBuildGEP2(b, i32, v_head_p, &v_i2, 1, ""));
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntNE, cur, LLVMConstInt(i32, UINT32_MAX, 0), ""), bb_s2_pf, bb_s2_latch);

		LLVMPositionBuilderAtEnd(b, bb_s2_pf);
		LLVMValueRef cur64 = LLVMBuildZExt(b, cur, i64, "");
		emit_prefetch(LLVMBuildBitCast(b, LLVMBuildGEP2(b, i16, v_salts, &cur64, 1, ""), ptr_i8, ""));
		emit_prefetch(LLVMBuildBitCast(b, LLVMBuildGEP2(b, i32, v_links, &cur64, 1, ""), ptr_i8, ""));
		LLVMBuildBr(b, bb_s2_latch);

		LLVMPositionBuilderAtEnd(b, bb_s2_latch);
		LLVMValueRef v_i2_next = LLVMBuildAdd(b, v_i2, LLVMConstInt(i64, 1, 0), "");
		LLVMBuildBr(b, bb_s2_cond);
		LLVMValueRef pvals[2] = {LLVMConstInt(i64, 0, 0), v_i2_next};
		LLVMBasicBlockRef pbbs[2] = {bb_s1_1_cond, bb_s2_latch};
		LLVMAddIncoming(v_i2, pvals, pbbs, 2);
	}

	/* ---- Stage 3: Tight inline salt-filtered chain walk + composite key/filter match ---- */
	LLVMBasicBlockRef bb_s3_body = LLVMAppendBasicBlockInContext(lc, fn, "s3.body");
	LLVMBasicBlockRef bb_s3_preload = LLVMAppendBasicBlockInContext(lc, fn, "s3.preload");
	LLVMBasicBlockRef bb_s3_chain = LLVMAppendBasicBlockInContext(lc, fn, "s3.chain");
	LLVMBasicBlockRef bb_s3_chain_inb = LLVMAppendBasicBlockInContext(lc, fn, "s3.chain.inb");
	LLVMBasicBlockRef bb_s3_salt_ok = LLVMAppendBasicBlockInContext(lc, fn, "s3.salt.ok");
	LLVMBasicBlockRef bb_s3_key_fetch = LLVMAppendBasicBlockInContext(lc, fn, "s3.key.fetch");
	LLVMBasicBlockRef bb_s3_seg_ok = LLVMAppendBasicBlockInContext(lc, fn, "s3.seg.ok");
	LLVMBasicBlockRef bb_s3_chain_next = LLVMAppendBasicBlockInContext(lc, fn, "s3.chain.next");
	LLVMBasicBlockRef bb_s3_left_unm = is_left
		? LLVMAppendBasicBlockInContext(lc, fn, "s3.left.unm") : nullptr;
	LLVMBasicBlockRef bb_s3_latch = LLVMAppendBasicBlockInContext(lc, fn, "s3.latch");
	LLVMBasicBlockRef bb_done = LLVMAppendBasicBlockInContext(lc, fn, "ret.done");

	LLVMPositionBuilderAtEnd(b, bb_s3_cond);
	LLVMValueRef v_i3 = LLVMBuildPhi(b, i64, "s3_i");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i3, v_count64, ""), bb_s3_body, bb_done);

	LLVMPositionBuilderAtEnd(b, bb_s3_body);
	LLVMValueRef v_cur0 = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_head_p, &v_i3, 1, ""), "");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntNE, v_cur0, LLVMConstInt(i32, UINT32_MAX, 0), ""),
					bb_s3_preload, is_left ? bb_s3_left_unm : bb_s3_latch);

	/* Preload probe key & filter values ONCE per non-empty bucket chain */
	LLVMPositionBuilderAtEnd(b, bb_s3_preload);
	if (is_left)
		LLVMBuildStore(b, LLVMConstInt(i1, 0, 0), v_matched_row_slot);
	LLVMValueRef v_phys16 = LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, v_phys_rows, &v_i3, 1, ""), "");
	LLVMValueRef v_phys64 = LLVMBuildZExt(b, v_phys16, i64, "");
	LLVMValueRef v_row_salt = LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, v_salt_p, &v_i3, 1, ""), "");
	std::vector<LLVMValueRef> pv_arr(req->num_keys, nullptr);
	for (uint16_t k = 0; k < req->num_keys; ++k)
	{
		const YaapJoinKeyColABI &kc = req->keys[k];
		pv_arr[k] = load_probe_cmp_val(in_data[kc.probe_col_idx], v_phys64, kc.col_kind, false);
	}
	std::vector<LLVMValueRef> pf_arr(req->num_filters, nullptr);
	for (uint16_t f = 0; f < req->num_filters; ++f)
	{
		const YaapJoinResidualFilterABI &rf = req->filters[f];
		pf_arr[f] = load_probe_cmp_val(in_data[rf.probe_col_idx], v_phys64, rf.col_kind, /*raw_f64=*/true);
	}
	LLVMBuildBr(b, bb_s3_chain);

	/* Chain loop header */
	LLVMPositionBuilderAtEnd(b, bb_s3_chain);
	LLVMValueRef v_cur = LLVMBuildPhi(b, i32, "cur");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_cur, v_batch_row_count, ""), bb_s3_chain_inb, bb_err_bnds);

	LLVMPositionBuilderAtEnd(b, bb_s3_chain_inb);
	LLVMValueRef v_cur64 = LLVMBuildZExt(b, v_cur, i64, "");
	LLVMValueRef v_next_cur = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_links, &v_cur64, 1, ""), "");
	LLVMValueRef v_cand_salt = LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, v_salts, &v_cur64, 1, ""), "");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, v_cand_salt, v_row_salt, ""), bb_s3_salt_ok, bb_s3_chain_next);

	LLVMPositionBuilderAtEnd(b, bb_s3_salt_ok);
	if (is_build_semi)
	{
		LLVMBasicBlockRef bb_chk_bm = LLVMAppendBasicBlockInContext(lc, fn, "s3.chk.bm");
		LLVMBuildCondBr(b, v_has_skip_bm, bb_chk_bm, bb_s3_key_fetch);

		LLVMPositionBuilderAtEnd(b, bb_chk_bm);
		LLVMValueRef w_idx64 = LLVMBuildZExt(b, LLVMBuildLShr(b, v_cur, LLVMConstInt(i32, 5, 0), ""), i64, "");
		LLVMValueRef b_sh = LLVMBuildAnd(b, v_cur, LLVMConstInt(i32, 31, 0), "");
		LLVMValueRef ld_bm = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_skip_bm, &w_idx64, 1, ""), "");
		LLVMSetOrdering(ld_bm, LLVMAtomicOrderingMonotonic);
		LLVMValueRef already = LLVMBuildICmp(
			b, LLVMIntNE,
			LLVMBuildAnd(b, LLVMBuildLShr(b, ld_bm, b_sh, ""), LLVMConstInt(i32, 1, 0), ""),
			LLVMConstInt(i32, 0, 0), "");
		LLVMBuildCondBr(b, already, bb_s3_chain_next, bb_s3_key_fetch);
	}
	else
	{
		LLVMBuildBr(b, bb_s3_key_fetch);
	}

	LLVMPositionBuilderAtEnd(b, bb_s3_key_fetch);
	LLVMValueRef v_ref64 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, v_key_refs, &v_cur64, 1, ""), "");
	LLVMValueRef v_seg32 = LLVMBuildTrunc(b, v_ref64, i32, "");
	LLVMValueRef v_off64 = LLVMBuildLShr(b, v_ref64, LLVMConstInt(i64, 32, 0), "");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_seg32, v_segment_count, ""), bb_s3_seg_ok, bb_err_bnds);

	LLVMPositionBuilderAtEnd(b, bb_s3_seg_ok);
	LLVMValueRef v_seg64 = LLVMBuildZExt(b, v_seg32, i64, "");
	LLVMValueRef v_seg_base = LLVMBuildLoad2(b, ptr_i8, LLVMBuildGEP2(b, ptr_i8, v_seg_bases, &v_seg64, 1, ""), "");
	LLVMValueRef v_kptr = LLVMBuildGEP2(b, i8, v_seg_base, &v_off64, 1, "");

	/* Inline unrolled composite-key equality check */
	for (uint16_t k = 0; k < req->num_keys; ++k)
	{
		const YaapJoinKeyColABI &kc = req->keys[k];
		LLVMValueRef b_val = load_build_cmp_val(v_kptr, kc.build_key_offset, kc.col_kind, false);
		LLVMBasicBlockRef bb_k_ok = l_bb_append_v(fn, "s3.k%u.ok", k);
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, pv_arr[k], b_val, ""), bb_k_ok, bb_s3_chain_next);
		LLVMPositionBuilderAtEnd(b, bb_k_ok);
	}

	/* Coalesced single-byte build-key validity check */
	if (req->build_key_has_validity)
	{
		uint32_t max_byte = 0;
		for (uint16_t k = 0; k < req->num_keys; ++k)
			max_byte = std::max<uint32_t>(max_byte, req->keys[k].build_key_col_idx >> 3);
		std::vector<uint8_t> masks(max_byte + 1u, 0);
		for (uint16_t k = 0; k < req->num_keys; ++k)
			masks[req->keys[k].build_key_col_idx >> 3] |= static_cast<uint8_t>(1u << (req->keys[k].build_key_col_idx & 7u));
		for (uint32_t bi = 0; bi <= max_byte; ++bi)
		{
			if (masks[bi] == 0)
				continue;
			LLVMValueRef bbyte = LLVMBuildLoad2(b, i8, gep_byte_const(v_kptr, req->build_key_validity_offset + bi), "");
			LLVMValueRef any_null = LLVMBuildICmp(
				b, LLVMIntNE, LLVMBuildAnd(b, bbyte, LLVMConstInt(i8, masks[bi], 0), ""),
				LLVMConstInt(i8, 0, 0), "");
			LLVMBasicBlockRef bb_v_ok = l_bb_append_v(fn, "s3.val%u.ok", bi);
			LLVMBuildCondBr(b, any_null, bb_s3_chain_next, bb_v_ok);
			LLVMPositionBuilderAtEnd(b, bb_v_ok);
		}
	}

	/* Optional inline residual predicates on build payload row */
	if (has_filters)
	{
		LLVMValueRef rref64 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, v_row_refs, &v_cur64, 1, ""), "");
		LLVMValueRef rseg32 = LLVMBuildTrunc(b, rref64, i32, "");
		LLVMValueRef roff64 = LLVMBuildLShr(b, rref64, LLVMConstInt(i64, 32, 0), "");
		LLVMBasicBlockRef bb_rseg_ok = LLVMAppendBasicBlockInContext(lc, fn, "s3.rseg.ok");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, rseg32, v_segment_count, ""), bb_rseg_ok, bb_err_bnds);

		LLVMPositionBuilderAtEnd(b, bb_rseg_ok);
		LLVMValueRef rseg64 = LLVMBuildZExt(b, rseg32, i64, "");
		LLVMValueRef rseg_base = LLVMBuildLoad2(b, ptr_i8, LLVMBuildGEP2(b, ptr_i8, v_seg_bases, &rseg64, 1, ""), "");
		LLVMValueRef v_rptr = LLVMBuildGEP2(b, i8, rseg_base, &roff64, 1, "");

		if (req->build_row_has_validity)
		{
			uint32_t max_byte = 0;
			for (uint16_t f = 0; f < req->num_filters; ++f)
				max_byte = std::max<uint32_t>(max_byte, req->filters[f].build_col_idx >> 3);
			std::vector<uint8_t> masks(max_byte + 1u, 0);
			for (uint16_t f = 0; f < req->num_filters; ++f)
				masks[req->filters[f].build_col_idx >> 3] |= static_cast<uint8_t>(1u << (req->filters[f].build_col_idx & 7u));
			for (uint32_t bi = 0; bi <= max_byte; ++bi)
			{
				if (masks[bi] == 0)
					continue;
				LLVMValueRef bbyte = LLVMBuildLoad2(b, i8, gep_byte_const(v_rptr, req->build_row_validity_offset + bi), "");
				LLVMValueRef any_null = LLVMBuildICmp(
					b, LLVMIntNE, LLVMBuildAnd(b, bbyte, LLVMConstInt(i8, masks[bi], 0), ""),
					LLVMConstInt(i8, 0, 0), "");
				LLVMBasicBlockRef bb_rv_ok = l_bb_append_v(fn, "s3.rval%u.ok", bi);
				LLVMBuildCondBr(b, any_null, bb_s3_chain_next, bb_rv_ok);
				LLVMPositionBuilderAtEnd(b, bb_rv_ok);
			}
		}

		for (uint16_t f = 0; f < req->num_filters; ++f)
		{
			const YaapJoinResidualFilterABI &rf = req->filters[f];
			LLVMValueRef b_val = load_build_cmp_val(v_rptr, rf.build_col_offset, rf.col_kind, /*raw_f64=*/true);
			LLVMValueRef f_ok = nullptr;
			if (rf.col_kind == YAAP_JOIN_COL_FLOAT64)
			{
				f_ok = LLVMBuildFCmp(b, micro_cmp_to_llvm_real_pred(rf.cmp_op),
									 LLVMBuildBitCast(b, pf_arr[f], f64, ""),
									 LLVMBuildBitCast(b, b_val, f64, ""), "");
			}
			else
			{
				const bool is_u = (rf.col_kind == YAAP_JOIN_COL_UINT8 || rf.col_kind == YAAP_JOIN_COL_UINT32);
				f_ok = LLVMBuildICmp(b, micro_cmp_to_llvm_int_pred(rf.cmp_op, is_u), pf_arr[f], b_val, "");
			}
			LLVMBasicBlockRef bb_rf_ok = l_bb_append_v(fn, "s3.rf%u.ok", f);
			LLVMBuildCondBr(b, f_ok, bb_rf_ok, bb_s3_chain_next);
			LLVMPositionBuilderAtEnd(b, bb_rf_ok);
		}
	}

	/* Emit matched pair (phys16, cur) */
	if (is_left)
		LLVMBuildStore(b, LLVMConstInt(i1, 1, 0), v_matched_row_slot);
	LLVMValueRef v_cur_m = LLVMBuildLoad2(b, i32, v_matches_slot, "");
	LLVMValueRef v_m64 = LLVMBuildZExt(b, v_cur_m, i64, "");
	LLVMBuildStore(b, v_phys16, LLVMBuildGEP2(b, i16, v_out_probe_phys, &v_m64, 1, ""));
	LLVMBuildStore(b, v_cur, LLVMBuildGEP2(b, i32, v_out_build_idx, &v_m64, 1, ""));
	LLVMValueRef v_next_m = LLVMBuildAdd(b, v_cur_m, LLVMConstInt(i32, 1, 0), "");
	LLVMBuildStore(b, v_next_m, v_matches_slot);
	LLVMBasicBlockRef bb_s3_full = LLVMAppendBasicBlockInContext(lc, fn, "s3.full");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, v_next_m, v_max_matches32, ""),
					bb_s3_full, is_semi ? bb_s3_latch : bb_s3_chain_next);

	/* Buffer full: suspend cleanly with exact cursor state */
	LLVMPositionBuilderAtEnd(b, bb_s3_full);
	{
		LLVMValueRef eff_next_cur = is_semi ? LLVMConstInt(i32, UINT32_MAX, 0) : v_next_cur;
		LLVMValueRef is_chain_end = LLVMBuildICmp(b, LLVMIntEQ, eff_next_cur, LLVMConstInt(i32, UINT32_MAX, 0), "");
		LLVMValueRef i_plus_1 = LLVMBuildAdd(b, v_i3, LLVMConstInt(i64, 1, 0), "");
		LLVMValueRef rows_done = LLVMBuildSelect(b, is_chain_end, i_plus_1, v_i3, "");
		LLVMBuildStore(b, LLVMBuildTrunc(b, rows_done, i16, ""), v_out_rows_consumed);
		LLVMBuildStore(b, eff_next_cur, v_out_resume_idx);
		LLVMBuildStore(b, v_row_salt, v_out_resume_salt);
		LLVMBuildRet(b, v_next_m);
	}

	/* Advance chain */
	LLVMPositionBuilderAtEnd(b, bb_s3_chain_next);
	if (is_left)
	{
		LLVMBasicBlockRef bb_s3_chain_end = LLVMAppendBasicBlockInContext(lc, fn, "s3.chain.end");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntNE, v_next_cur, LLVMConstInt(i32, UINT32_MAX, 0), ""),
						bb_s3_chain, bb_s3_chain_end);
		LLVMPositionBuilderAtEnd(b, bb_s3_chain_end);
		LLVMValueRef was_m = LLVMBuildLoad2(b, i1, v_matched_row_slot, "");
		LLVMBuildCondBr(b, was_m, bb_s3_latch, bb_s3_left_unm);
	}
	else
	{
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntNE, v_next_cur, LLVMConstInt(i32, UINT32_MAX, 0), ""),
						bb_s3_chain, bb_s3_latch);
	}
	{
		LLVMValueRef pvals[2] = {v_cur0, v_next_cur};
		LLVMBasicBlockRef pbbs[2] = {bb_s3_preload, bb_s3_chain_next};
		LLVMAddIncoming(v_cur, pvals, pbbs, 2);
	}

	if (is_left)
	{
		LLVMPositionBuilderAtEnd(b, bb_s3_left_unm);
		LLVMValueRef u_phys16 = LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, v_phys_rows, &v_i3, 1, ""), "");
		LLVMValueRef u_cur_m = LLVMBuildLoad2(b, i32, v_matches_slot, "");
		LLVMValueRef u_m64 = LLVMBuildZExt(b, u_cur_m, i64, "");
		LLVMBuildStore(b, u_phys16, LLVMBuildGEP2(b, i16, v_out_probe_phys, &u_m64, 1, ""));
		LLVMBuildStore(b, LLVMConstInt(i32, UINT32_MAX, 0), LLVMBuildGEP2(b, i32, v_out_build_idx, &u_m64, 1, ""));
		LLVMValueRef u_next_m = LLVMBuildAdd(b, u_cur_m, LLVMConstInt(i32, 1, 0), "");
		LLVMBuildStore(b, u_next_m, v_matches_slot);
		LLVMBasicBlockRef bb_left_full = LLVMAppendBasicBlockInContext(lc, fn, "s3.left.full");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, u_next_m, v_max_matches32, ""),
						bb_left_full, bb_s3_latch);

		LLVMPositionBuilderAtEnd(b, bb_left_full);
		LLVMValueRef u_rows_done = LLVMBuildTrunc(b, LLVMBuildAdd(b, v_i3, LLVMConstInt(i64, 1, 0), ""), i16, "");
		LLVMBuildStore(b, u_rows_done, v_out_rows_consumed);
		LLVMBuildStore(b, LLVMConstInt(i32, UINT32_MAX, 0), v_out_resume_idx);
		LLVMBuildStore(b, LLVMConstInt(i16, 0, 0), v_out_resume_salt);
		LLVMBuildRet(b, u_next_m);
	}

	/* Outer Stage 3 latch */
	LLVMPositionBuilderAtEnd(b, bb_s3_latch);
	LLVMValueRef v_i3_next = LLVMBuildAdd(b, v_i3, LLVMConstInt(i64, 1, 0), "");
	LLVMBuildBr(b, bb_s3_cond);
	{
		LLVMValueRef pvals[2] = {LLVMConstInt(i64, 0, 0), v_i3_next};
		LLVMBasicBlockRef pbbs[2] = {bb_s2_cond, bb_s3_latch};
		LLVMAddIncoming(v_i3, pvals, pbbs, 2);
	}

	/* Normal completion */
	LLVMPositionBuilderAtEnd(b, bb_done);
	LLVMBuildStore(b, v_count16, v_out_rows_consumed);
	LLVMBuildStore(b, LLVMConstInt(i32, UINT32_MAX, 0), v_out_resume_idx);
	LLVMBuildStore(b, LLVMConstInt(i16, 0, 0), v_out_resume_salt);
	LLVMBuildRet(b, LLVMBuildLoad2(b, i32, v_matches_slot, ""));

	LLVMPositionBuilderAtEnd(b, bb_zero);
	LLVMBuildStore(b, LLVMConstInt(i16, 0, 0), v_out_rows_consumed);
	LLVMBuildStore(b, LLVMConstInt(i32, UINT32_MAX, 0), v_out_resume_idx);
	LLVMBuildStore(b, LLVMConstInt(i16, 0, 0), v_out_resume_salt);
	LLVMBuildRet(b, LLVMConstInt(i32, 0, 0));

	LLVMPositionBuilderAtEnd(b, bb_fallback);
	LLVMBuildRet(b, LLVMConstInt(i32, static_cast<uint64_t>(YAAP_JOIN_PROBE_FALLBACK), 1));

	LLVMPositionBuilderAtEnd(b, bb_err_part);
	LLVMBuildRet(b, LLVMConstInt(i32, static_cast<uint64_t>(YAAP_JOIN_PROBE_ERR_PARTITION), 1));

	LLVMPositionBuilderAtEnd(b, bb_err_bnds);
	LLVMBuildRet(b, LLVMConstInt(i32, static_cast<uint64_t>(YAAP_JOIN_PROBE_ERR_BOUNDS), 1));

	LLVMDisposeBuilder(b);
	return fn;
}

static bool
yaap_llvmjit_compile_join_probe_kernel(const YaapJoinProbeJitRequest *req,
									   YaapJoinProbeJitCompileResult *out,
									   char *err_buf,
									   size_t err_buf_len)
{
	if (req == nullptr || out == nullptr || req->keys == nullptr || req->num_keys == 0)
	{
		write_err(err_buf, err_buf_len, "invalid YaapJoinProbeJitRequest");
		return false;
	}
	if (req->abi_version != YAAP_JIT_RUNTIME_ABI_VERSION)
	{
		write_err(err_buf, err_buf_len, "YaapJoinProbeJitRequest ABI version mismatch");
		return false;
	}

	std::memset(out, 0, sizeof(*out));
	const auto t_start = std::chrono::steady_clock::now();

	std::lock_guard<std::mutex> lock(g_engine_mu);
	std::string llvm_err;
	uint64_t init_ns = 0;
	if (!ensure_singleton_engine_locked(&init_ns, &llvm_err))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const bool use_obj_cache = (g_obj_cache_cbs.lookup != nullptr);
	const uint64_t key_hash = use_obj_cache ? yaap_jit_hash_join_request(req) : 0ULL;
	char hash_name[128];
	char match_name[128];
	char probe_name[128];
	if (use_obj_cache)
	{
		std::snprintf(hash_name, sizeof(hash_name), "yaap_jp_%016llx_h",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(match_name, sizeof(match_name), "yaap_jp_%016llx_m",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(probe_name, sizeof(probe_name), "yaap_jp_%016llx_p",
					  static_cast<unsigned long long>(key_hash));
		uint64_t h_addr = 0, m_addr = 0, p_addr = 0, link_ns = 0;
		YaapOrcModuleHandle *hit_handle = nullptr;
		int hit = try_load_from_obj_cache_locked(
			key_hash, YAAP_JIT_OBJ_JOIN_PROBE,
			hash_name, &h_addr, match_name, &m_addr,
			&hit_handle, &link_ns, &llvm_err,
			probe_name, &p_addr);
		if (hit == 1)
		{
			const auto t_end = std::chrono::steady_clock::now();
			out->context = hit_handle;
			out->hash_batch_fn = reinterpret_cast<YaapCompiledJoinHashBatchFn>(static_cast<uintptr_t>(h_addr));
			out->match_key_fn = reinterpret_cast<YaapCompiledJoinMatchKeyFn>(static_cast<uintptr_t>(m_addr));
			out->probe_batch_fn = reinterpret_cast<YaapCompiledJoinProbeBatchFn>(static_cast<uintptr_t>(p_addr));
			out->compile_ns = static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
			out->engine_init_ns = init_ns;
			out->codegen_link_ns = link_ns;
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
		std::snprintf(hash_name, sizeof(hash_name), "pg_yaap_join_hash_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(match_name, sizeof(match_name), "pg_yaap_join_match_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(probe_name, sizeof(probe_name), "pg_yaap_join_probe_%llu",
					  static_cast<unsigned long long>(serial));
	}

	const auto t_ir_start = std::chrono::steady_clock::now();
	LLVMOrcThreadSafeContextRef tsc = nullptr;
	LLVMContextRef lc = nullptr;
	if (!allocate_thread_safe_llvm_context(&tsc, &lc))
	{
		abort_obj_cache_compile_if_active(key_hash, use_obj_cache ? YAAP_JIT_OBJ_JOIN_PROBE : 0u);
		write_err(err_buf, err_buf_len, "failed to allocate Orc ThreadSafeContext");
		return false;
	}

	LLVMModuleRef mod = LLVMModuleCreateWithNameInContext("pg_yaap_join_probe_jit", lc);
	LLVMSetTarget(mod, LLVMOrcLLJITGetTripleString(g_engine.lljit));
	LLVMSetDataLayout(mod, LLVMOrcLLJITGetDataLayoutStr(g_engine.lljit));

	if (build_join_hash_batch_fn(mod, req, hash_name) == nullptr ||
		build_join_match_key_fn(mod, req, match_name) == nullptr ||
		build_join_probe_batch_fn(mod, req, probe_name) == nullptr)
	{
		LLVMDisposeModule(mod);
		LLVMOrcDisposeThreadSafeContext(tsc);
		write_err(err_buf, err_buf_len, "failed to build join probe JIT IR");
		return false;
	}

	const auto t_ir_end = std::chrono::steady_clock::now();
	const uint64_t ir_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_ir_end - t_ir_start).count());

	uint64_t hash_addr = 0;
	uint64_t match_addr = 0;
	uint64_t probe_addr = 0;
	uint64_t opt_ns = 0;
	uint64_t codegen_ns = 0;
	YaapOrcModuleHandle *handle = nullptr;

	if (!optimize_and_link_module_locked(mod, tsc, req->opt_tier,
										 hash_name, &hash_addr,
										 match_name, &match_addr,
										 &handle, &opt_ns, &codegen_ns, &llvm_err,
										 key_hash, use_obj_cache ? YAAP_JIT_OBJ_JOIN_PROBE : 0u,
										 probe_name, &probe_addr))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const auto t_end = std::chrono::steady_clock::now();
	out->context = handle;
	out->hash_batch_fn = reinterpret_cast<YaapCompiledJoinHashBatchFn>(static_cast<uintptr_t>(hash_addr));
	out->match_key_fn = reinterpret_cast<YaapCompiledJoinMatchKeyFn>(static_cast<uintptr_t>(match_addr));
	out->probe_batch_fn = reinterpret_cast<YaapCompiledJoinProbeBatchFn>(static_cast<uintptr_t>(probe_addr));
	out->compile_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
	out->engine_init_ns = init_ns;
	out->ir_build_ns = ir_ns;
	out->opt_pass_ns = opt_ns;
	out->codegen_link_ns = codegen_ns;
	return true;
}

/* ============================================================================
 * Step 3B: TupleDataLayout Multi-Column Group Hash / Match / Scatter-Init
 * ============================================================================ */

static void
emit_tdc_resolve_slice_row(LLVMBuilderRef b,
						   LLVMContextRef lc,
						   LLVMValueRef fn,
						   uint32_t tag_id,
						   bool fast_dense,
						   bool check_nulls,
						   LLVMValueRef validity_i64p,
						   LLVMValueRef dict_i16p,
						   LLVMValueRef flags_i16,
						   LLVMValueRef v_row32,
						   LLVMValueRef *out_eff_idx32,
						   LLVMValueRef *out_valid_i1)
{
	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);

	if (fast_dense)
	{
		*out_eff_idx32 = v_row32;
		*out_valid_i1 = LLVMConstInt(i1, 1, 0);
		return;
	}

	LLVMValueRef is_const = LLVMBuildICmp(
		b, LLVMIntNE,
		LLVMBuildAnd(b, flags_i16, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_CONSTANT, 0), ""),
		LLVMConstInt(i16, 0, 0), "");
	LLVMValueRef is_dict = LLVMBuildICmp(
		b, LLVMIntNE,
		LLVMBuildAnd(b, flags_i16, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_DICTIONARY, 0), ""),
		LLVMConstInt(i16, 0, 0), "");

	LLVMBasicBlockRef cur_bb = LLVMGetInsertBlock(b);
	LLVMBasicBlockRef bb_dict = l_bb_append_v(fn, "tdc.r%u.d", tag_id);
	LLVMBasicBlockRef bb_idx = l_bb_append_v(fn, "tdc.r%u.i", tag_id);
	LLVMBuildCondBr(b, is_dict, bb_dict, bb_idx);

	LLVMPositionBuilderAtEnd(b, bb_dict);
	LLVMValueRef d_idx = LLVMBuildZExt(
		b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, dict_i16p, &v_row32, 1, ""), ""), i32, "");
	LLVMBuildBr(b, bb_idx);

	LLVMPositionBuilderAtEnd(b, bb_idx);
	LLVMValueRef eff_phi = LLVMBuildPhi(b, i32, "");
	{
		LLVMValueRef ivs[2] = {v_row32, d_idx};
		LLVMBasicBlockRef ibs[2] = {cur_bb, bb_dict};
		LLVMAddIncoming(eff_phi, ivs, ibs, 2);
	}
	LLVMValueRef final_idx =
		LLVMBuildSelect(b, is_const, LLVMConstInt(i32, 0, 0), eff_phi, "");
	*out_eff_idx32 = final_idx;

	if (!check_nulls)
	{
		*out_valid_i1 = LLVMConstInt(i1, 1, 0);
		return;
	}

	LLVMValueRef all_v = LLVMBuildICmp(
		b, LLVMIntNE,
		LLVMBuildAnd(b, flags_i16, LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), ""),
		LLVMConstInt(i16, 0, 0), "");
	LLVMValueRef vm_null = LLVMBuildICmp(b, LLVMIntEQ, validity_i64p, LLVMConstPointerNull(ptr_i64), "");
	LLVMBasicBlockRef bb_vm = l_bb_append_v(fn, "tdc.r%u.vm", tag_id);
	LLVMBasicBlockRef bb_vd = l_bb_append_v(fn, "tdc.r%u.vd", tag_id);
	LLVMBuildCondBr(b, LLVMBuildOr(b, is_const, vm_null, ""), bb_vd, bb_vm);

	LLVMPositionBuilderAtEnd(b, bb_vm);
	LLVMValueRef w_idx = LLVMBuildLShr(b, final_idx, LLVMConstInt(i32, 6, 0), "");
	LLVMValueRef b_idx = LLVMBuildZExt(b, LLVMBuildAnd(b, final_idx, LLVMConstInt(i32, 63, 0), ""), i64, "");
	LLVMValueRef word = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, validity_i64p, &w_idx, 1, ""), "");
	LLVMValueRef bit_ok = LLVMBuildICmp(
		b, LLVMIntNE,
		LLVMBuildAnd(b, LLVMBuildLShr(b, word, b_idx, ""), LLVMConstInt(i64, 1, 0), ""),
		LLVMConstInt(i64, 0, 0), "");
	LLVMBuildBr(b, bb_vd);

	LLVMPositionBuilderAtEnd(b, bb_vd);
	LLVMValueRef v_phi = LLVMBuildPhi(b, i1, "");
	{
		LLVMValueRef vvs[2] = {all_v, bit_ok};
		LLVMBasicBlockRef vbs[2] = {bb_idx, bb_vm};
		LLVMAddIncoming(v_phi, vvs, vbs, 2);
	}
	*out_valid_i1 = v_phi;
}

/*
 * Bit-identical LLVM IR emitter for HashStringBytes(YaapStringView, trim_spaces).
 * Zero byte-copy loops, zero shift-by-64 UB, and zero out-of-bounds reads.
 */
static LLVMValueRef
emit_tdc_hash_string_view(LLVMBuilderRef b,
						  LLVMContextRef lc,
						  LLVMValueRef fn,
						  uint32_t tag_id,
						  LLVMValueRef sv_ptr_i8,
						  bool trim_spaces)
{
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);

	LLVMValueRef sv64 = LLVMBuildBitCast(b, sv_ptr_i8, ptr_i64, "");
	LLVMValueRef w0 = LLVMBuildLoad2(b, i64, sv64, "");
	LLVMValueRef idx1 = LLVMConstInt(i32, 1, 0);
	LLVMValueRef w1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, sv64, &idx1, 1, ""), "");

	LLVMValueRef raw_len32 = LLVMBuildTrunc(b, w0, i32, "");
	LLVMValueRef off4 = LLVMConstInt(i64, 4, 0);
	LLVMValueRef inl_ptr = LLVMBuildGEP2(b, i8, sv_ptr_i8, &off4, 1, "");
	LLVMValueRef ext_ptr = LLVMBuildIntToPtr(b, w1, ptr_i8, "");
	LLVMValueRef is_inl = LLVMBuildICmp(b, LLVMIntULE, raw_len32, LLVMConstInt(i32, 12, 0), "");
	LLVMValueRef char_ptr = LLVMBuildSelect(b, is_inl, inl_ptr, ext_ptr, "");

	LLVMValueRef eff_len32 = raw_len32;
	if (trim_spaces)
	{
		LLVMBasicBlockRef bb_tr_pre = LLVMGetInsertBlock(b);
		LLVMBasicBlockRef bb_tr_cond = l_bb_append_v(fn, "sh.%u.tc", tag_id);
		LLVMBasicBlockRef bb_tr_chk = l_bb_append_v(fn, "sh.%u.tk", tag_id);
		LLVMBasicBlockRef bb_tr_done = l_bb_append_v(fn, "sh.%u.td", tag_id);
		LLVMBuildBr(b, bb_tr_cond);

		LLVMPositionBuilderAtEnd(b, bb_tr_cond);
		LLVMValueRef cur_len = LLVMBuildPhi(b, i32, "");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntUGT, cur_len, LLVMConstInt(i32, 0, 0), ""),
						bb_tr_chk, bb_tr_done);

		LLVMPositionBuilderAtEnd(b, bb_tr_chk);
		LLVMValueRef prev_len = LLVMBuildSub(b, cur_len, LLVMConstInt(i32, 1, 0), "");
		LLVMValueRef prev64 = LLVMBuildZExt(b, prev_len, i64, "");
		LLVMValueRef ch = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, char_ptr, &prev64, 1, ""), "");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, ch, LLVMConstInt(i8, 0x20, 0), ""),
						bb_tr_cond, bb_tr_done);
		{
			LLVMValueRef lvs[2] = {raw_len32, prev_len};
			LLVMBasicBlockRef lbs[2] = {bb_tr_pre, bb_tr_chk};
			LLVMAddIncoming(cur_len, lvs, lbs, 2);
		}

		LLVMPositionBuilderAtEnd(b, bb_tr_done);
		LLVMValueRef fin_len = LLVMBuildPhi(b, i32, "");
		{
			LLVMValueRef fvs[2] = {cur_len, cur_len};
			LLVMBasicBlockRef fbs[2] = {bb_tr_cond, bb_tr_chk};
			LLVMAddIncoming(fin_len, fvs, fbs, 2);
		}
		eff_len32 = fin_len;
	}

	LLVMValueRef eff_len64 = LLVMBuildZExt(b, eff_len32, i64, "");
	LLVMValueRef len_tag = LLVMBuildMul(b, eff_len64, LLVMConstInt(i64, 0x9e3779b97f4a7c15ULL, 0), "");

	LLVMBasicBlockRef bb_zero_chk = LLVMGetInsertBlock(b);
	LLVMBasicBlockRef bb_nonempty = l_bb_append_v(fn, "sh.%u.ne", tag_id);
	LLVMBasicBlockRef bb_le8 = l_bb_append_v(fn, "sh.%u.le8", tag_id);
	LLVMBasicBlockRef bb_gt8 = l_bb_append_v(fn, "sh.%u.gt8", tag_id);
	LLVMBasicBlockRef bb_loop_cond = l_bb_append_v(fn, "sh.%u.lc", tag_id);
	LLVMBasicBlockRef bb_loop_body = l_bb_append_v(fn, "sh.%u.lb", tag_id);
	LLVMBasicBlockRef bb_tail_chk = l_bb_append_v(fn, "sh.%u.tc2", tag_id);
	LLVMBasicBlockRef bb_tail_do = l_bb_append_v(fn, "sh.%u.td2", tag_id);
	LLVMBasicBlockRef bb_gt8_fin = l_bb_append_v(fn, "sh.%u.gf", tag_id);
	LLVMBasicBlockRef bb_done = l_bb_append_v(fn, "sh.%u.dn", tag_id);

	/* Mix64(0) == 0 */
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, eff_len32, LLVMConstInt(i32, 0, 0), ""),
					bb_done, bb_nonempty);

	LLVMPositionBuilderAtEnd(b, bb_nonempty);
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULE, eff_len32, LLVMConstInt(i32, 8, 0), ""),
					bb_le8, bb_gt8);

	/* 1 <= eff_len <= 8: char_ptr always has >= 8 readable bytes (12B inline slot or >=13B heap) */
	LLVMPositionBuilderAtEnd(b, bb_le8);
	LLVMValueRef raw_first8 = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, char_ptr, ptr_i64, ""), "");
	LLVMSetAlignment(raw_first8, 1);
	LLVMValueRef sh_le8 = LLVMBuildShl(
		b, LLVMBuildSub(b, LLVMConstInt(i64, 8, 0), eff_len64, ""), LLVMConstInt(i64, 3, 0), "");
	LLVMValueRef mask_le8 = LLVMBuildLShr(b, LLVMConstInt(i64, ~0ULL, 0), sh_le8, "");
	LLVMValueRef w_le8 = LLVMBuildAnd(b, raw_first8, mask_le8, "");
	LLVMValueRef h_le8 = emit_mix64(b, lc, LLVMBuildXor(b, w_le8, len_tag, ""));
	LLVMBuildBr(b, bb_done);

	/* eff_len > 8 */
	LLVMPositionBuilderAtEnd(b, bb_gt8);
	LLVMValueRef h_init = LLVMBuildXor(b, LLVMConstInt(i64, 0x9ae16a3b2f90404fULL, 0), len_tag, "");
	LLVMBuildBr(b, bb_loop_cond);

	LLVMPositionBuilderAtEnd(b, bb_loop_cond);
	LLVMValueRef h_cur = LLVMBuildPhi(b, i64, "");
	LLVMValueRef pos_cur = LLVMBuildPhi(b, i64, "");
	LLVMValueRef next_pos = LLVMBuildAdd(b, pos_cur, LLVMConstInt(i64, 8, 0), "");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULE, next_pos, eff_len64, ""),
					bb_loop_body, bb_tail_chk);

	LLVMPositionBuilderAtEnd(b, bb_loop_body);
	LLVMValueRef wp = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, char_ptr, &pos_cur, 1, ""), ptr_i64, "");
	LLVMValueRef w_chunk = LLVMBuildLoad2(b, i64, wp, "");
	LLVMSetAlignment(w_chunk, 1);
	LLVMValueRef hm = LLVMBuildMul(b, LLVMBuildXor(b, h_cur, w_chunk, ""),
								   LLVMConstInt(i64, 0xbf58476d1ce4e5b9ULL, 0), "");
	LLVMValueRef h_next = LLVMBuildXor(b, hm, LLVMBuildLShr(b, hm, LLVMConstInt(i64, 29, 0), ""), "");
	LLVMBuildBr(b, bb_loop_cond);
	{
		LLVMValueRef hvs[2] = {h_init, h_next};
		LLVMValueRef pvs[2] = {LLVMConstInt(i64, 0, 0), next_pos};
		LLVMBasicBlockRef lbs[2] = {bb_gt8, bb_loop_body};
		LLVMAddIncoming(h_cur, hvs, lbs, 2);
		LLVMAddIncoming(pos_cur, pvs, lbs, 2);
	}

	LLVMPositionBuilderAtEnd(b, bb_tail_chk);
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, pos_cur, eff_len64, ""),
					bb_tail_do, bb_gt8_fin);

	/* Tail 1..7 bytes: load last 8 bytes at char_ptr + eff_len - 8 (always >= char_ptr + 1) */
	LLVMPositionBuilderAtEnd(b, bb_tail_do);
	LLVMValueRef rem64 = LLVMBuildSub(b, eff_len64, pos_cur, "");
	LLVMValueRef tail_off = LLVMBuildSub(b, eff_len64, LLVMConstInt(i64, 8, 0), "");
	LLVMValueRef tp = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, char_ptr, &tail_off, 1, ""), ptr_i64, "");
	LLVMValueRef tail_raw = LLVMBuildLoad2(b, i64, tp, "");
	LLVMSetAlignment(tail_raw, 1);
	LLVMValueRef tshift = LLVMBuildShl(
		b, LLVMBuildSub(b, LLVMConstInt(i64, 8, 0), rem64, ""), LLVMConstInt(i64, 3, 0), "");
	LLVMValueRef tail_val = LLVMBuildLShr(b, tail_raw, tshift, "");
	LLVMValueRef htm = LLVMBuildMul(b, LLVMBuildXor(b, h_cur, tail_val, ""),
									LLVMConstInt(i64, 0xbf58476d1ce4e5b9ULL, 0), "");
	LLVMValueRef h_tailed = LLVMBuildXor(b, htm, LLVMBuildLShr(b, htm, LLVMConstInt(i64, 29, 0), ""), "");
	LLVMBuildBr(b, bb_gt8_fin);

	LLVMPositionBuilderAtEnd(b, bb_gt8_fin);
	LLVMValueRef h_pre_mix = LLVMBuildPhi(b, i64, "");
	{
		LLVMValueRef gvs[2] = {h_cur, h_tailed};
		LLVMBasicBlockRef gbs[2] = {bb_tail_chk, bb_tail_do};
		LLVMAddIncoming(h_pre_mix, gvs, gbs, 2);
	}
	LLVMValueRef h_gt8 = emit_mix64(b, lc, h_pre_mix);
	LLVMBuildBr(b, bb_done);

	LLVMPositionBuilderAtEnd(b, bb_done);
	LLVMValueRef h_res = LLVMBuildPhi(b, i64, "str_hash");
	{
		LLVMValueRef rvs[3] = {LLVMConstInt(i64, 0, 0), h_le8, h_gt8};
		LLVMBasicBlockRef rbs[3] = {bb_zero_chk, bb_le8, bb_gt8_fin};
		LLVMAddIncoming(h_res, rvs, rbs, 3);
	}
	return h_res;
}

static LLVMValueRef
build_tdc_hash_batch_fn(LLVMModuleRef mod,
						const YaapTdcGroupJitRequest *req,
						const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef void_ty = LLVMVoidTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kColSliceOffDict = 16u;
	constexpr uint32_t kColSliceOffFlags = 24u;
	constexpr uint16_t kFastWantMask =
		YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY | YAAP_COL_SLICE_FLAG_ALL_VALID;

	/* void fn(in_cols, sel_in, logical_count, out_hashes, out_parts,
	 *         io_part_counts, partition_shift, partition_mask, out_physical) */
	LLVMTypeRef pt[9] = {
		ptr_i8, ptr_i16, i16, ptr_i64, ptr_i32, ptr_i16, i8, i32, i8
	};
	LLVMTypeRef fn_sig = LLVMFunctionType(void_ty, pt, 9, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);
	l_param_add_enum_attr(fn, 0, "noalias", 7);
	l_param_add_enum_attr(fn, 3, "noalias", 7);
	l_param_add_enum_attr(fn, 4, "noalias", 7);
	l_param_add_enum_attr(fn, 5, "noalias", 7);

	LLVMValueRef v_in_cols = LLVMGetParam(fn, 0);
	LLVMValueRef v_sel_in = LLVMGetParam(fn, 1);
	LLVMValueRef v_count16 = LLVMGetParam(fn, 2);
	LLVMValueRef v_out_hashes = LLVMGetParam(fn, 3);
	LLVMValueRef v_out_parts = LLVMGetParam(fn, 4);
	LLVMValueRef v_part_counts = LLVMGetParam(fn, 5);
	LLVMValueRef v_part_shift8 = LLVMGetParam(fn, 6);
	LLVMValueRef v_part_mask32 = LLVMGetParam(fn, 7);
	LLVMValueRef v_out_phys8 = LLVMGetParam(fn, 8);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMBasicBlockRef bb_setup = LLVMAppendBasicBlockInContext(lc, fn, "setup");
	LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(lc, fn, "exit");

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, v_count16, LLVMConstInt(i16, 0, 0), ""),
					bb_exit, bb_setup);

	LLVMPositionBuilderAtEnd(b, bb_setup);
	LLVMValueRef v_count32 = LLVMBuildZExt(b, v_count16, i32, "count32");
	LLVMValueRef v_has_sel = LLVMBuildICmp(b, LLVMIntNE, v_sel_in, LLVMConstPointerNull(ptr_i16), "");
	LLVMValueRef v_has_parts = LLVMBuildICmp(b, LLVMIntNE, v_out_parts, LLVMConstPointerNull(ptr_i32), "");
	LLVMValueRef v_out_phys = LLVMBuildICmp(b, LLVMIntNE, v_out_phys8, LLVMConstInt(i8, 0, 0), "");
	LLVMValueRef v_pshift64 = LLVMBuildZExt(b, v_part_shift8, i64, "");

	std::vector<LLVMValueRef> in_data(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_validity(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_dict(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_flags(req->num_in_cols, nullptr);
	LLVMValueRef v_all_fast = LLVMBuildNot(b, v_has_sel, "");
	for (uint16_t c = 0; c < req->num_in_cols; ++c)
	{
		const uint32_t base = static_cast<uint32_t>(c) * kColSliceBytes;
		in_data[c] = load_ptr_at(v_in_cols, base + kColSliceOffData, ptr_i8);
		in_validity[c] = load_ptr_at(v_in_cols, base + kColSliceOffValidity, ptr_i64);
		in_dict[c] = load_ptr_at(v_in_cols, base + kColSliceOffDict, ptr_i16);
		LLVMValueRef fp = LLVMBuildBitCast(b, gep_byte_const(v_in_cols, base + kColSliceOffFlags), ptr_i16, "");
		in_flags[c] = LLVMBuildLoad2(b, i16, fp, "");
		LLVMValueRef is_fast_c = LLVMBuildICmp(
			b, LLVMIntEQ,
			LLVMBuildAnd(b, in_flags[c], LLVMConstInt(i16, kFastWantMask, 0), ""),
			LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), "");
		v_all_fast = LLVMBuildAnd(b, v_all_fast, is_fast_c, "");
	}

	const bool check_nulls = (req->row_has_validity != 0);

	auto emit_col_hash_val = [&](const YaapTdcGroupColABI &kc,
								 LLVMValueRef eff_idx32,
								 uint32_t tag_id) -> LLVMValueRef {
		LLVMValueRef idx64 = LLVMBuildZExt(b, eff_idx32, i64, "");
		LLVMValueRef dp = in_data[kc.in_col_idx];
		switch (static_cast<YaapTdcColKind>(kc.col_kind))
		{
			case YAAP_TDC_COL_UINT8:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, dp, &idx64, 1, ""), ""), i64, "");
			case YAAP_TDC_COL_INT16:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, dp, ptr_i16, ""), &idx64, 1, ""), ""), i64, "");
			case YAAP_TDC_COL_INT32:
			case YAAP_TDC_COL_UINT32:
				return LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, dp, ptr_i32, ""), &idx64, 1, ""), ""), i64, "");
			case YAAP_TDC_COL_INT64:
				return LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, dp, ptr_i64, ""), &idx64, 1, ""), "");
			case YAAP_TDC_COL_INT128:
			{
				LLVMValueRef off16 = LLVMBuildShl(b, idx64, LLVMConstInt(i64, 4, 0), "");
				LLVMValueRef p64 = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, dp, &off16, 1, ""), ptr_i64, "");
				LLVMValueRef lo = LLVMBuildLoad2(b, i64, p64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				LLVMValueRef hi = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, p64, &c1, 1, ""), "");
				LLVMValueRef fits = LLVMBuildICmp(b, LLVMIntEQ, LLVMBuildAShr(b, lo, LLVMConstInt(i64, 63, 0), ""), hi, "");
				LLVMValueRef wide_h = emit_mix64(b, lc, LLVMBuildXor(b, lo, emit_mix64(b, lc, hi), ""));
				return LLVMBuildSelect(b, fits, lo, wide_h, "");
			}
			case YAAP_TDC_COL_FLOAT32:
			{
				LLVMValueRef bits32 = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, dp, ptr_i32, ""), &idx64, 1, ""), "");
				return LLVMBuildZExt(b, emit_canon_f32_bits(b, lc, bits32), i64, "");
			}
			case YAAP_TDC_COL_FLOAT64:
			{
				LLVMValueRef bits64 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, dp, ptr_i64, ""), &idx64, 1, ""), "");
				return emit_canon_f64_bits(b, lc, bits64);
			}
			case YAAP_TDC_COL_STRING_REF:
			default:
			{
				LLVMValueRef off16 = LLVMBuildShl(b, idx64, LLVMConstInt(i64, 4, 0), "");
				LLVMValueRef sv_p = LLVMBuildGEP2(b, i8, dp, &off16, 1, "");
				const bool trim = (kc.col_flags & YAAP_TDC_COL_FLAG_TRIM_SPACES) != 0;
				return emit_tdc_hash_string_view(b, lc, fn, tag_id, sv_p, trim);
			}
		}
	};

	auto emit_hash_loop = [&](bool fast_dense, const char *prefix, uint32_t tag_base) -> LLVMBasicBlockRef {
		LLVMBasicBlockRef bb_pre = l_bb_append_v(fn, "%s.pre", prefix);
		LLVMBasicBlockRef bb_cond = l_bb_append_v(fn, "%s.cond", prefix);
		LLVMBasicBlockRef bb_body = l_bb_append_v(fn, "%s.body", prefix);

		LLVMPositionBuilderAtEnd(b, bb_pre);
		LLVMBuildBr(b, bb_cond);

		LLVMPositionBuilderAtEnd(b, bb_cond);
		LLVMValueRef v_s = LLVMBuildPhi(b, i32, "s");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_s, v_count32, ""), bb_body, bb_exit);

		LLVMPositionBuilderAtEnd(b, bb_body);
		LLVMValueRef v_phys = v_s;
		if (!fast_dense)
		{
			LLVMBasicBlockRef bb_sel = l_bb_append_v(fn, "%s.sel", prefix);
			LLVMBasicBlockRef bb_rdy = l_bb_append_v(fn, "%s.rdy", prefix);
			LLVMBuildCondBr(b, v_has_sel, bb_sel, bb_rdy);
			LLVMPositionBuilderAtEnd(b, bb_sel);
			LLVMValueRef sr = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, v_sel_in, &v_s, 1, ""), ""), i32, "");
			LLVMBuildBr(b, bb_rdy);
			LLVMPositionBuilderAtEnd(b, bb_rdy);
			LLVMValueRef pphi = LLVMBuildPhi(b, i32, "");
			LLVMValueRef pvs[2] = {v_s, sr};
			LLVMBasicBlockRef pbs[2] = {bb_body, bb_sel};
			LLVMAddIncoming(pphi, pvs, pbs, 2);
			v_phys = pphi;
		}

		LLVMValueRef h = LLVMConstInt(i64, 0x9ae16a3b2f90404fULL, 0);
		for (uint16_t k = 0; k < req->num_cols; ++k)
		{
			const YaapTdcGroupColABI &kc = req->cols[k];
			const uint16_t c = kc.in_col_idx;
			LLVMValueRef eff_idx32 = nullptr;
			LLVMValueRef valid_i1 = nullptr;
			emit_tdc_resolve_slice_row(b, lc, fn, tag_base + k, fast_dense, check_nulls,
									   in_validity[c], in_dict[c], in_flags[c],
									   v_phys, &eff_idx32, &valid_i1);

			LLVMValueRef col_val = nullptr;
			if (fast_dense || !check_nulls)
			{
				col_val = emit_col_hash_val(kc, eff_idx32, tag_base + 100u + k);
			}
			else
			{
				LLVMBasicBlockRef bb_pre_v = LLVMGetInsertBlock(b);
				LLVMBasicBlockRef bb_ld_v = l_bb_append_v(fn, "%s.k%u.ld", prefix, k);
				LLVMBasicBlockRef bb_mg_v = l_bb_append_v(fn, "%s.k%u.mg", prefix, k);
				LLVMBuildCondBr(b, valid_i1, bb_ld_v, bb_mg_v);

				LLVMPositionBuilderAtEnd(b, bb_ld_v);
				LLVMValueRef loaded_v = emit_col_hash_val(kc, eff_idx32, tag_base + 100u + k);
				LLVMBasicBlockRef bb_ld_end = LLVMGetInsertBlock(b);
				LLVMBuildBr(b, bb_mg_v);

				LLVMPositionBuilderAtEnd(b, bb_mg_v);
				LLVMValueRef vphi = LLVMBuildPhi(b, i64, "");
				LLVMValueRef vvs[2] = {LLVMConstInt(i64, 0x9e3779b97f4a7c15ULL, 0), loaded_v};
				LLVMBasicBlockRef vbs[2] = {bb_pre_v, bb_ld_end};
				LLVMAddIncoming(vphi, vvs, vbs, 2);
				col_val = vphi;
			}

			const uint64_t salt = 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1u);
			LLVMValueRef lane = LLVMBuildAdd(b, col_val, LLVMConstInt(i64, salt, 0), "");
			h = emit_mix64(b, lc, LLVMBuildXor(b, h, emit_mix64(b, lc, lane), ""));
		}

		h = emit_mix64(b, lc, LLVMBuildXor(b, h, LLVMConstInt(i64, req->num_cols, 0), ""));

		LLVMValueRef dst_idx32 = fast_dense ? v_s : LLVMBuildSelect(b, v_out_phys, v_phys, v_s, "");
		LLVMValueRef dst_idx64 = LLVMBuildZExt(b, dst_idx32, i64, "");
		LLVMBuildStore(b, h, LLVMBuildGEP2(b, i64, v_out_hashes, &dst_idx64, 1, ""));

		LLVMBasicBlockRef bb_do_part = l_bb_append_v(fn, "%s.part", prefix);
		LLVMBasicBlockRef bb_latch = l_bb_append_v(fn, "%s.latch", prefix);
		LLVMBuildCondBr(b, v_has_parts, bb_do_part, bb_latch);

		LLVMPositionBuilderAtEnd(b, bb_do_part);
		LLVMValueRef p32 = LLVMBuildAnd(
			b, LLVMBuildTrunc(b, LLVMBuildLShr(b, h, v_pshift64, ""), i32, ""), v_part_mask32, "");
		LLVMBuildStore(b, p32, LLVMBuildGEP2(b, i32, v_out_parts, &dst_idx64, 1, ""));
		LLVMValueRef p64 = LLVMBuildZExt(b, p32, i64, "");
		LLVMValueRef cnt_p = LLVMBuildGEP2(b, i16, v_part_counts, &p64, 1, "");
		LLVMBuildStore(b, LLVMBuildAdd(b, LLVMBuildLoad2(b, i16, cnt_p, ""), LLVMConstInt(i16, 1, 0), ""), cnt_p);
		LLVMBuildBr(b, bb_latch);

		LLVMPositionBuilderAtEnd(b, bb_latch);
		LLVMValueRef v_next = LLVMBuildAdd(b, v_s, LLVMConstInt(i32, 1, 0), "");
		LLVMBuildBr(b, bb_cond);
		{
			LLVMValueRef svs[2] = {LLVMConstInt(i32, 0, 0), v_next};
			LLVMBasicBlockRef sbs[2] = {bb_pre, bb_latch};
			LLVMAddIncoming(v_s, svs, sbs, 2);
		}
		return bb_pre;
	};

	LLVMBasicBlockRef bb_fast = emit_hash_loop(/*fast_dense=*/true, "thfast", 6000u);
	LLVMBasicBlockRef bb_gen = emit_hash_loop(/*fast_dense=*/false, "thgen", 6500u);

	LLVMPositionBuilderAtEnd(b, bb_setup);
	LLVMBuildCondBr(b, v_all_fast, bb_fast, bb_gen);

	LLVMPositionBuilderAtEnd(b, bb_exit);
	LLVMBuildRetVoid(b);

	LLVMDisposeBuilder(b);
	return fn;
}

static LLVMValueRef
build_tdc_match_fn(LLVMModuleRef mod,
				   const YaapTdcGroupJitRequest *req,
				   const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kColSliceOffDict = 16u;
	constexpr uint32_t kColSliceOffFlags = 24u;
	constexpr uint16_t kFastWantMask =
		YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY | YAAP_COL_SLICE_FLAG_ALL_VALID;

	/* int32_t fn(in_cols, phys_row, row_ptr) */
	LLVMTypeRef pt[3] = {ptr_i8, i16, ptr_i8};
	LLVMTypeRef fn_sig = LLVMFunctionType(i32, pt, 3, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);

	LLVMValueRef v_in_cols = LLVMGetParam(fn, 0);
	LLVMValueRef v_phys16 = LLVMGetParam(fn, 1);
	LLVMValueRef v_row_ptr = LLVMGetParam(fn, 2);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMBasicBlockRef bb_start = LLVMAppendBasicBlockInContext(lc, fn, "start");
	LLVMBasicBlockRef bb_fail = LLVMAppendBasicBlockInContext(lc, fn, "fail");

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMValueRef need_host_p = LLVMBuildAlloca(b, i1, "need_host_str");
	LLVMBuildStore(b, LLVMConstInt(i1, 0, 0), need_host_p);
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, v_row_ptr, LLVMConstPointerNull(ptr_i8), ""),
					bb_fail, bb_start);

	LLVMPositionBuilderAtEnd(b, bb_start);
	LLVMValueRef v_row32 = LLVMBuildZExt(b, v_phys16, i32, "phys32");
	const bool check_nulls = (req->row_has_validity != 0);

	auto emit_trim_inline12_len = [&](LLVMValueRef ptr4_i8, LLVMValueRef len32, uint32_t tag_id) -> LLVMValueRef {
		LLVMBasicBlockRef bb_p = LLVMGetInsertBlock(b);
		LLVMBasicBlockRef bb_c = l_bb_append_v(fn, "tm.tr%u.c", tag_id);
		LLVMBasicBlockRef bb_k = l_bb_append_v(fn, "tm.tr%u.k", tag_id);
		LLVMBasicBlockRef bb_d = l_bb_append_v(fn, "tm.tr%u.d", tag_id);
		LLVMBuildBr(b, bb_c);

		LLVMPositionBuilderAtEnd(b, bb_c);
		LLVMValueRef cl = LLVMBuildPhi(b, i32, "");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntUGT, cl, LLVMConstInt(i32, 0, 0), ""), bb_k, bb_d);

		LLVMPositionBuilderAtEnd(b, bb_k);
		LLVMValueRef pl = LLVMBuildSub(b, cl, LLVMConstInt(i32, 1, 0), "");
		LLVMValueRef pl64 = LLVMBuildZExt(b, pl, i64, "");
		LLVMValueRef ch = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, ptr4_i8, &pl64, 1, ""), "");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, ch, LLVMConstInt(i8, 0x20, 0), ""), bb_c, bb_d);
		{
			LLVMValueRef lvs[2] = {len32, pl};
			LLVMBasicBlockRef lbs[2] = {bb_p, bb_k};
			LLVMAddIncoming(cl, lvs, lbs, 2);
		}

		LLVMPositionBuilderAtEnd(b, bb_d);
		LLVMValueRef fl = LLVMBuildPhi(b, i32, "");
		{
			LLVMValueRef fvs[2] = {cl, cl};
			LLVMBasicBlockRef fbs[2] = {bb_c, bb_k};
			LLVMAddIncoming(fl, fvs, fbs, 2);
		}
		return fl;
	};

	for (uint16_t k = 0; k < req->num_cols; ++k)
	{
		const YaapTdcGroupColABI &kc = req->cols[k];
		const uint32_t sb = static_cast<uint32_t>(kc.in_col_idx) * kColSliceBytes;
		LLVMValueRef c_data = load_ptr_at(v_in_cols, sb + kColSliceOffData, ptr_i8);
		LLVMValueRef c_flags = LLVMBuildLoad2(
			b, i16, LLVMBuildBitCast(b, gep_byte_const(v_in_cols, sb + kColSliceOffFlags), ptr_i16, ""), "");
		LLVMValueRef is_fast = LLVMBuildICmp(
			b, LLVMIntEQ,
			LLVMBuildAnd(b, c_flags, LLVMConstInt(i16, kFastWantMask, 0), ""),
			LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), "");

		LLVMBasicBlockRef bb_fast_idx = l_bb_append_v(fn, "tm.k%u.fi", k);
		LLVMBasicBlockRef bb_slow_idx = l_bb_append_v(fn, "tm.k%u.si", k);
		LLVMBasicBlockRef bb_got_idx = l_bb_append_v(fn, "tm.k%u.gi", k);
		LLVMBuildCondBr(b, is_fast, bb_fast_idx, bb_slow_idx);

		LLVMPositionBuilderAtEnd(b, bb_fast_idx);
		LLVMBuildBr(b, bb_got_idx);

		LLVMPositionBuilderAtEnd(b, bb_slow_idx);
		LLVMValueRef c_vw = load_ptr_at(v_in_cols, sb + kColSliceOffValidity, ptr_i64);
		LLVMValueRef c_dt = load_ptr_at(v_in_cols, sb + kColSliceOffDict, ptr_i16);
		LLVMValueRef slow_idx = nullptr;
		LLVMValueRef slow_valid = nullptr;
		emit_tdc_resolve_slice_row(b, lc, fn, 7000u + k, /*fast_dense=*/false, check_nulls,
								   c_vw, c_dt, c_flags, v_row32, &slow_idx, &slow_valid);
		LLVMBasicBlockRef bb_slow_end = LLVMGetInsertBlock(b);
		LLVMBuildBr(b, bb_got_idx);

		LLVMPositionBuilderAtEnd(b, bb_got_idx);
		LLVMValueRef eff_idx32 = LLVMBuildPhi(b, i32, "");
		LLVMValueRef chunk_valid = LLVMBuildPhi(b, i1, "");
		{
			LLVMValueRef ivs[2] = {v_row32, slow_idx};
			LLVMValueRef vvs[2] = {LLVMConstInt(i1, 1, 0), slow_valid};
			LLVMBasicBlockRef ibs[2] = {bb_fast_idx, bb_slow_end};
			LLVMAddIncoming(eff_idx32, ivs, ibs, 2);
			LLVMAddIncoming(chunk_valid, vvs, ibs, 2);
		}

		LLVMBasicBlockRef bb_cmp_val = l_bb_append_v(fn, "tm.k%u.cv", k);
		LLVMBasicBlockRef bb_col_ok = l_bb_append_v(fn, "tm.k%u.ok", k);
		if (check_nulls)
		{
			const uint32_t vbyte_off = req->row_validity_offset + (kc.null_bit_idx >> 3);
			const uint8_t vbit_mask = static_cast<uint8_t>(1u << (kc.null_bit_idx & 7u));
			LLVMValueRef vb = LLVMBuildLoad2(b, i8, gep_byte_const(v_row_ptr, vbyte_off), "");
			LLVMValueRef row_valid = LLVMBuildICmp(
				b, LLVMIntEQ, LLVMBuildAnd(b, vb, LLVMConstInt(i8, vbit_mask, 0), ""),
				LLVMConstInt(i8, 0, 0), "");
			LLVMBasicBlockRef bb_v_match = l_bb_append_v(fn, "tm.k%u.vm", k);
			LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, row_valid, chunk_valid, ""), bb_v_match, bb_fail);
			LLVMPositionBuilderAtEnd(b, bb_v_match);
			LLVMBuildCondBr(b, chunk_valid, bb_cmp_val, bb_col_ok);
		}
		else
		{
			LLVMBuildBr(b, bb_cmp_val);
		}

		LLVMPositionBuilderAtEnd(b, bb_cmp_val);
		LLVMValueRef idx64 = LLVMBuildZExt(b, eff_idx32, i64, "");
		LLVMValueRef rp_col = gep_byte_const(v_row_ptr, kc.row_offset);
		switch (static_cast<YaapTdcColKind>(kc.col_kind))
		{
			case YAAP_TDC_COL_UINT8:
			{
				LLVMValueRef cv = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, c_data, &idx64, 1, ""), "");
				LLVMValueRef rv = LLVMBuildLoad2(b, i8, rp_col, "");
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, cv, rv, ""), bb_col_ok, bb_fail);
				break;
			}
			case YAAP_TDC_COL_INT16:
			{
				LLVMValueRef cv = LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, c_data, ptr_i16, ""), &idx64, 1, ""), "");
				LLVMValueRef rv = LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, rp_col, ptr_i16, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, cv, rv, ""), bb_col_ok, bb_fail);
				break;
			}
			case YAAP_TDC_COL_INT32:
			case YAAP_TDC_COL_UINT32:
			{
				LLVMValueRef cv = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, c_data, ptr_i32, ""), &idx64, 1, ""), "");
				LLVMValueRef rv = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, rp_col, ptr_i32, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, cv, rv, ""), bb_col_ok, bb_fail);
				break;
			}
			case YAAP_TDC_COL_INT64:
			{
				LLVMValueRef cv = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, c_data, ptr_i64, ""), &idx64, 1, ""), "");
				LLVMValueRef rv = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, rp_col, ptr_i64, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, cv, rv, ""), bb_col_ok, bb_fail);
				break;
			}
			case YAAP_TDC_COL_INT128:
			{
				LLVMValueRef off16 = LLVMBuildShl(b, idx64, LLVMConstInt(i64, 4, 0), "");
				LLVMValueRef cp64 = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, c_data, &off16, 1, ""), ptr_i64, "");
				LLVMValueRef rp64 = LLVMBuildBitCast(b, rp_col, ptr_i64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				LLVMValueRef clo = LLVMBuildLoad2(b, i64, cp64, "");
				LLVMValueRef chi = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, cp64, &c1, 1, ""), "");
				LLVMValueRef rlo = LLVMBuildLoad2(b, i64, rp64, "");
				LLVMSetAlignment(rlo, 1);
				LLVMValueRef rhi = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, rp64, &c1, 1, ""), "");
				LLVMSetAlignment(rhi, 1);
				LLVMValueRef eq = LLVMBuildAnd(
					b, LLVMBuildICmp(b, LLVMIntEQ, clo, rlo, ""),
					LLVMBuildICmp(b, LLVMIntEQ, chi, rhi, ""), "");
				LLVMBuildCondBr(b, eq, bb_col_ok, bb_fail);
				break;
			}
			case YAAP_TDC_COL_FLOAT32:
			{
				LLVMValueRef cv = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, c_data, ptr_i32, ""), &idx64, 1, ""), "");
				LLVMValueRef rv = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, rp_col, ptr_i32, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMValueRef eq = LLVMBuildICmp(b, LLVMIntEQ,
												emit_canon_f32_bits(b, lc, cv),
												emit_canon_f32_bits(b, lc, rv), "");
				LLVMBuildCondBr(b, eq, bb_col_ok, bb_fail);
				break;
			}
			case YAAP_TDC_COL_FLOAT64:
			{
				LLVMValueRef cv = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, c_data, ptr_i64, ""), &idx64, 1, ""), "");
				LLVMValueRef rv = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, rp_col, ptr_i64, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMValueRef eq = LLVMBuildICmp(b, LLVMIntEQ,
												emit_canon_f64_bits(b, lc, cv),
												emit_canon_f64_bits(b, lc, rv), "");
				LLVMBuildCondBr(b, eq, bb_col_ok, bb_fail);
				break;
			}
			case YAAP_TDC_COL_STRING_REF:
			default:
			{
				LLVMValueRef off16 = LLVMBuildShl(b, idx64, LLVMConstInt(i64, 4, 0), "");
				LLVMValueRef csv_i8 = LLVMBuildGEP2(b, i8, c_data, &off16, 1, "");
				LLVMValueRef cp64 = LLVMBuildBitCast(b, csv_i8, ptr_i64, "");
				LLVMValueRef rp64 = LLVMBuildBitCast(b, rp_col, ptr_i64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				LLVMValueRef cw0 = LLVMBuildLoad2(b, i64, cp64, "");
				LLVMValueRef cw1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, cp64, &c1, 1, ""), "");
				LLVMValueRef rw0 = LLVMBuildLoad2(b, i64, rp64, "");
				LLVMSetAlignment(rw0, 1);
				LLVMValueRef rw1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, rp64, &c1, 1, ""), "");
				LLVMSetAlignment(rw1, 1);

				const bool trim = (kc.col_flags & YAAP_TDC_COL_FLAG_TRIM_SPACES) != 0;
				if (!trim)
				{
					LLVMBasicBlockRef bb_w0_ok = l_bb_append_v(fn, "tm.k%u.sw0", k);
					LLVMBasicBlockRef bb_inl = l_bb_append_v(fn, "tm.k%u.sinl", k);
					LLVMBasicBlockRef bb_ext = l_bb_append_v(fn, "tm.k%u.sext", k);
					LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, cw0, rw0, ""), bb_w0_ok, bb_fail);

					LLVMPositionBuilderAtEnd(b, bb_w0_ok);
					LLVMValueRef clen = LLVMBuildTrunc(b, cw0, i32, "");
					LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULE, clen, LLVMConstInt(i32, 12, 0), ""),
									bb_inl, bb_ext);

					LLVMPositionBuilderAtEnd(b, bb_inl);
					LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, cw1, rw1, ""), bb_col_ok, bb_fail);

					LLVMPositionBuilderAtEnd(b, bb_ext);
					LLVMBuildStore(b, LLVMConstInt(i1, 1, 0), need_host_p);
					LLVMBuildBr(b, bb_col_ok);
				}
				else
				{
					LLVMValueRef clen = LLVMBuildTrunc(b, cw0, i32, "");
					LLVMValueRef rlen = LLVMBuildTrunc(b, rw0, i32, "");
					LLVMValueRef both_inl = LLVMBuildAnd(
						b,
						LLVMBuildICmp(b, LLVMIntULE, clen, LLVMConstInt(i32, 12, 0), ""),
						LLVMBuildICmp(b, LLVMIntULE, rlen, LLVMConstInt(i32, 12, 0), ""), "");
					LLVMBasicBlockRef bb_tinl = l_bb_append_v(fn, "tm.k%u.tinl", k);
					LLVMBasicBlockRef bb_ttrim = l_bb_append_v(fn, "tm.k%u.ttrm", k);
					LLVMBasicBlockRef bb_tl_ok = l_bb_append_v(fn, "tm.k%u.tlok", k);
					LLVMBasicBlockRef bb_tle8 = l_bb_append_v(fn, "tm.k%u.tle8", k);
					LLVMBasicBlockRef bb_tgt8 = l_bb_append_v(fn, "tm.k%u.tgt8", k);
					LLVMBasicBlockRef bb_text = l_bb_append_v(fn, "tm.k%u.text", k);
					LLVMBuildCondBr(b, both_inl, bb_tinl, bb_text);

					/* Fast exact check before trimming */
					LLVMPositionBuilderAtEnd(b, bb_tinl);
					LLVMValueRef exact_eq = LLVMBuildAnd(
						b, LLVMBuildICmp(b, LLVMIntEQ, cw0, rw0, ""),
						LLVMBuildICmp(b, LLVMIntEQ, cw1, rw1, ""), "");
					LLVMBuildCondBr(b, exact_eq, bb_col_ok, bb_ttrim);

					LLVMPositionBuilderAtEnd(b, bb_ttrim);
					LLVMValueRef off4 = LLVMConstInt(i64, 4, 0);
					LLVMValueRef c_p4 = LLVMBuildGEP2(b, i8, csv_i8, &off4, 1, "");
					LLVMValueRef r_p4 = LLVMBuildGEP2(b, i8, rp_col, &off4, 1, "");
					LLVMValueRef ec = emit_trim_inline12_len(c_p4, clen, 7200u + k);
					LLVMValueRef er = emit_trim_inline12_len(r_p4, rlen, 7300u + k);
					LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, ec, er, ""), bb_tl_ok, bb_fail);

					LLVMPositionBuilderAtEnd(b, bb_tl_ok);
					LLVMBasicBlockRef bb_tnz = l_bb_append_v(fn, "tm.k%u.tnz", k);
					LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, ec, LLVMConstInt(i32, 0, 0), ""),
									bb_col_ok, bb_tnz);

					LLVMPositionBuilderAtEnd(b, bb_tnz);
					LLVMValueRef ec64 = LLVMBuildZExt(b, ec, i64, "");
					LLVMValueRef cf8 = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, c_p4, ptr_i64, ""), "");
					LLVMSetAlignment(cf8, 1);
					LLVMValueRef rf8 = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, r_p4, ptr_i64, ""), "");
					LLVMSetAlignment(rf8, 1);
					LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULE, ec, LLVMConstInt(i32, 8, 0), ""),
									bb_tle8, bb_tgt8);

					LLVMPositionBuilderAtEnd(b, bb_tle8);
					LLVMValueRef sh8 = LLVMBuildShl(
						b, LLVMBuildSub(b, LLVMConstInt(i64, 8, 0), ec64, ""), LLVMConstInt(i64, 3, 0), "");
					LLVMValueRef m8 = LLVMBuildLShr(b, LLVMConstInt(i64, ~0ULL, 0), sh8, "");
					LLVMBuildCondBr(b,
						LLVMBuildICmp(b, LLVMIntEQ, LLVMBuildAnd(b, cf8, m8, ""), LLVMBuildAnd(b, rf8, m8, ""), ""),
						bb_col_ok, bb_fail);

					LLVMPositionBuilderAtEnd(b, bb_tgt8);
					LLVMValueRef sh12 = LLVMBuildShl(
						b, LLVMBuildSub(b, LLVMConstInt(i64, 16, 0), ec64, ""), LLVMConstInt(i64, 3, 0), "");
					LLVMValueRef m12 = LLVMBuildLShr(b, LLVMConstInt(i64, ~0ULL, 0), sh12, "");
					LLVMValueRef ct4 = LLVMBuildAnd(b, LLVMBuildLShr(b, cw1, LLVMConstInt(i64, 32, 0), ""), m12, "");
					LLVMValueRef rt4 = LLVMBuildAnd(b, LLVMBuildLShr(b, rw1, LLVMConstInt(i64, 32, 0), ""), m12, "");
					LLVMValueRef eq12 = LLVMBuildAnd(
						b, LLVMBuildICmp(b, LLVMIntEQ, cf8, rf8, ""),
						LLVMBuildICmp(b, LLVMIntEQ, ct4, rt4, ""), "");
					LLVMBuildCondBr(b, eq12, bb_col_ok, bb_fail);

					LLVMPositionBuilderAtEnd(b, bb_text);
					LLVMBuildStore(b, LLVMConstInt(i1, 1, 0), need_host_p);
					LLVMBuildBr(b, bb_col_ok);
				}
				break;
			}
		}

		LLVMPositionBuilderAtEnd(b, bb_col_ok);
	}

	LLVMValueRef need_host = LLVMBuildLoad2(b, i1, need_host_p, "");
	LLVMBuildRet(b, LLVMBuildSelect(b, need_host,
									LLVMConstInt(i32, static_cast<uint64_t>(-1), 1),
									LLVMConstInt(i32, 1, 0), ""));

	LLVMPositionBuilderAtEnd(b, bb_fail);
	LLVMBuildRet(b, LLVMConstInt(i32, 0, 0));

	LLVMDisposeBuilder(b);
	return fn;
}

static LLVMValueRef
build_tdc_scatter_init_fn(LLVMModuleRef mod,
						  const YaapTdcGroupJitRequest *req,
						  const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef void_ty = LLVMVoidTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	/* int32_t fn(in_cols, phys_row, dst_row_ptr) */
	LLVMTypeRef pt[3] = {ptr_i8, i16, ptr_i8};
	LLVMTypeRef fn_sig = LLVMFunctionType(i32, pt, 3, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);
	l_param_add_enum_attr(fn, 0, "noalias", 7);
	l_param_add_enum_attr(fn, 2, "noalias", 7);

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMPositionBuilderAtEnd(b, bb_entry);

	if (req->can_scatter_init == 0 || req->row_width == 0)
	{
		LLVMBuildRet(b, LLVMConstInt(i32, static_cast<uint64_t>(-1), 1));
		LLVMDisposeBuilder(b);
		return fn;
	}

	LLVMValueRef v_in_cols = LLVMGetParam(fn, 0);
	LLVMValueRef v_phys16 = LLVMGetParam(fn, 1);
	LLVMValueRef v_dst_row = LLVMGetParam(fn, 2);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kColSliceOffDict = 16u;
	constexpr uint32_t kColSliceOffFlags = 24u;

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};

	LLVMBasicBlockRef bb_bail = LLVMAppendBasicBlockInContext(lc, fn, "bail.ext_str");
	LLVMValueRef v_row32 = LLVMBuildZExt(b, v_phys16, i32, "phys32");
	const bool check_nulls = (req->row_has_validity != 0);

	/* Phase 1: Resolve all group columns & bail BEFORE touching dst_row_ptr if any non-null STRING_REF has len > 12 */
	struct LoadedCol {
		LLVMValueRef valid = nullptr;
		LLVMValueRef w0 = nullptr;
		LLVMValueRef w1 = nullptr;
	};
	std::vector<LoadedCol> cols(req->num_cols);

	for (uint16_t k = 0; k < req->num_cols; ++k)
	{
		const YaapTdcGroupColABI &kc = req->cols[k];
		const uint32_t sb = static_cast<uint32_t>(kc.in_col_idx) * kColSliceBytes;
		LLVMValueRef c_data = load_ptr_at(v_in_cols, sb + kColSliceOffData, ptr_i8);
		LLVMValueRef c_vw = load_ptr_at(v_in_cols, sb + kColSliceOffValidity, ptr_i64);
		LLVMValueRef c_dt = load_ptr_at(v_in_cols, sb + kColSliceOffDict, ptr_i16);
		LLVMValueRef c_fl = LLVMBuildLoad2(
			b, i16, LLVMBuildBitCast(b, gep_byte_const(v_in_cols, sb + kColSliceOffFlags), ptr_i16, ""), "");

		LLVMValueRef eff_idx32 = nullptr;
		LLVMValueRef valid_i1 = nullptr;
		emit_tdc_resolve_slice_row(b, lc, fn, 8000u + k, /*fast_dense=*/false, check_nulls,
								   c_vw, c_dt, c_fl, v_row32, &eff_idx32, &valid_i1);

		LLVMBasicBlockRef bb_pre_ld = LLVMGetInsertBlock(b);
		LLVMBasicBlockRef bb_do_ld = l_bb_append_v(fn, "ts.k%u.ld", k);
		LLVMBasicBlockRef bb_done_ld = l_bb_append_v(fn, "ts.k%u.dn", k);
		if (check_nulls)
			LLVMBuildCondBr(b, valid_i1, bb_do_ld, bb_done_ld);
		else
			LLVMBuildBr(b, bb_do_ld);

		LLVMPositionBuilderAtEnd(b, bb_do_ld);
		LLVMValueRef idx64 = LLVMBuildZExt(b, eff_idx32, i64, "");
		LLVMValueRef lw0 = LLVMConstInt(i64, 0, 0);
		LLVMValueRef lw1 = LLVMConstInt(i64, 0, 0);
		switch (static_cast<YaapTdcColKind>(kc.col_kind))
		{
			case YAAP_TDC_COL_UINT8:
				lw0 = LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, c_data, &idx64, 1, ""), ""), i64, "");
				break;
			case YAAP_TDC_COL_INT16:
				lw0 = LLVMBuildZExt(b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, c_data, ptr_i16, ""), &idx64, 1, ""), ""), i64, "");
				break;
			case YAAP_TDC_COL_INT32:
			case YAAP_TDC_COL_UINT32:
			case YAAP_TDC_COL_FLOAT32:
				lw0 = LLVMBuildZExt(b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, c_data, ptr_i32, ""), &idx64, 1, ""), ""), i64, "");
				break;
			case YAAP_TDC_COL_INT64:
			case YAAP_TDC_COL_FLOAT64:
				lw0 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, c_data, ptr_i64, ""), &idx64, 1, ""), "");
				break;
			case YAAP_TDC_COL_INT128:
			case YAAP_TDC_COL_STRING_REF:
			default:
			{
				LLVMValueRef off16 = LLVMBuildShl(b, idx64, LLVMConstInt(i64, 4, 0), "");
				LLVMValueRef p64 = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, c_data, &off16, 1, ""), ptr_i64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				lw0 = LLVMBuildLoad2(b, i64, p64, "");
				lw1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, p64, &c1, 1, ""), "");
				if (kc.col_kind == YAAP_TDC_COL_STRING_REF)
				{
					LLVMValueRef slen = LLVMBuildTrunc(b, lw0, i32, "");
					LLVMBasicBlockRef bb_inl_ok = l_bb_append_v(fn, "ts.k%u.sok", k);
					LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULE, slen, LLVMConstInt(i32, 12, 0), ""),
									bb_inl_ok, bb_bail);
					LLVMPositionBuilderAtEnd(b, bb_inl_ok);
				}
				break;
			}
		}
		LLVMBasicBlockRef bb_ld_end = LLVMGetInsertBlock(b);
		LLVMBuildBr(b, bb_done_ld);

		LLVMPositionBuilderAtEnd(b, bb_done_ld);
		if (check_nulls)
		{
			LLVMValueRef pw0 = LLVMBuildPhi(b, i64, "");
			LLVMValueRef pw1 = LLVMBuildPhi(b, i64, "");
			LLVMValueRef w0s[2] = {LLVMConstInt(i64, 0, 0), lw0};
			LLVMValueRef w1s[2] = {LLVMConstInt(i64, 0, 0), lw1};
			LLVMBasicBlockRef wbs[2] = {bb_pre_ld, bb_ld_end};
			LLVMAddIncoming(pw0, w0s, wbs, 2);
			LLVMAddIncoming(pw1, w1s, wbs, 2);
			cols[k] = {valid_i1, pw0, pw1};
		}
		else
		{
			cols[k] = {LLVMConstInt(i1, 1, 0), lw0, lw1};
		}
	}

	/* Phase 2: Zero dst_row_ptr[0..row_width), store group values + validity bits + agg sentinels */
	LLVMTypeRef ms_pt[4] = {ptr_i8, i8, i64, i1};
	LLVMTypeRef ms_ty = LLVMFunctionType(void_ty, ms_pt, 4, 0);
	LLVMValueRef fn_memset = LLVMGetNamedFunction(mod, "llvm.memset.p0.i64");
	if (fn_memset == nullptr)
		fn_memset = LLVMAddFunction(mod, "llvm.memset.p0.i64", ms_ty);
	{
		LLVMValueRef ms_args[4] = {
			v_dst_row,
			LLVMConstInt(i8, 0, 0),
			LLVMConstInt(i64, req->row_width, 0),
			LLVMConstInt(i1, 0, 0)
		};
		LLVMBuildCall2(b, ms_ty, fn_memset, ms_args, 4, "");
	}

	for (uint16_t k = 0; k < req->num_cols; ++k)
	{
		const YaapTdcGroupColABI &kc = req->cols[k];
		LLVMValueRef dp = gep_byte_const(v_dst_row, kc.row_offset);
		switch (static_cast<YaapTdcColKind>(kc.col_kind))
		{
			case YAAP_TDC_COL_UINT8:
				LLVMBuildStore(b, LLVMBuildTrunc(b, cols[k].w0, i8, ""), dp);
				break;
			case YAAP_TDC_COL_INT16:
			{
				LLVMValueRef st = LLVMBuildStore(b, LLVMBuildTrunc(b, cols[k].w0, i16, ""),
												 LLVMBuildBitCast(b, dp, ptr_i16, ""));
				LLVMSetAlignment(st, 1);
				break;
			}
			case YAAP_TDC_COL_INT32:
			case YAAP_TDC_COL_UINT32:
			case YAAP_TDC_COL_FLOAT32:
			{
				LLVMValueRef st = LLVMBuildStore(b, LLVMBuildTrunc(b, cols[k].w0, i32, ""),
												 LLVMBuildBitCast(b, dp, ptr_i32, ""));
				LLVMSetAlignment(st, 1);
				break;
			}
			case YAAP_TDC_COL_INT64:
			case YAAP_TDC_COL_FLOAT64:
			{
				LLVMValueRef st = LLVMBuildStore(b, cols[k].w0, LLVMBuildBitCast(b, dp, ptr_i64, ""));
				LLVMSetAlignment(st, 1);
				break;
			}
			case YAAP_TDC_COL_INT128:
			case YAAP_TDC_COL_STRING_REF:
			default:
			{
				LLVMValueRef p64 = LLVMBuildBitCast(b, dp, ptr_i64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				LLVMValueRef st0 = LLVMBuildStore(b, cols[k].w0, p64);
				LLVMSetAlignment(st0, 1);
				LLVMValueRef st1 = LLVMBuildStore(b, cols[k].w1, LLVMBuildGEP2(b, i64, p64, &c1, 1, ""));
				LLVMSetAlignment(st1, 1);
				break;
			}
		}
	}

	if (check_nulls)
	{
		uint32_t max_vbyte = 0;
		for (uint16_t k = 0; k < req->num_cols; ++k)
			max_vbyte = std::max<uint32_t>(max_vbyte, req->cols[k].null_bit_idx >> 3);
		std::vector<LLVMValueRef> vbytes(max_vbyte + 1u, nullptr);
		for (uint16_t k = 0; k < req->num_cols; ++k)
		{
			const uint32_t bi = req->cols[k].null_bit_idx >> 3;
			const uint8_t bit = static_cast<uint8_t>(1u << (req->cols[k].null_bit_idx & 7u));
			LLVMValueRef is_null = LLVMBuildNot(b, cols[k].valid, "");
			LLVMValueRef mask_val = LLVMBuildSelect(b, is_null, LLVMConstInt(i8, bit, 0), LLVMConstInt(i8, 0, 0), "");
			vbytes[bi] = (vbytes[bi] == nullptr) ? mask_val : LLVMBuildOr(b, vbytes[bi], mask_val, "");
		}
		for (uint32_t bi = 0; bi <= max_vbyte; ++bi)
		{
			if (vbytes[bi] != nullptr)
				LLVMBuildStore(b, vbytes[bi], gep_byte_const(v_dst_row, req->row_validity_offset + bi));
		}
	}

	for (uint16_t a = 0; a < req->num_agg_inits; ++a)
	{
		const YaapTdcAggInitABI &ai = req->agg_inits[a];
		LLVMValueRef ap = LLVMBuildBitCast(b, gep_byte_const(v_dst_row, ai.byte_offset), ptr_i64, "");
		LLVMValueRef st = LLVMBuildStore(b, LLVMConstInt(i64, ai.init_u64, 0), ap);
		LLVMSetAlignment(st, 1);
	}

	LLVMBuildRet(b, LLVMConstInt(i32, 1, 0));

	LLVMPositionBuilderAtEnd(b, bb_bail);
	LLVMBuildRet(b, LLVMConstInt(i32, static_cast<uint64_t>(-1), 1));

	LLVMDisposeBuilder(b);
	return fn;
}

static bool
yaap_llvmjit_compile_tdc_group_kernel(const YaapTdcGroupJitRequest *req,
									  YaapTdcGroupCompileResult *out,
									  char *err_buf,
									  size_t err_buf_len)
{
	if (req == nullptr || out == nullptr || req->cols == nullptr || req->num_cols == 0)
	{
		write_err(err_buf, err_buf_len, "invalid YaapTdcGroupJitRequest");
		return false;
	}
	if (req->abi_version != YAAP_JIT_RUNTIME_ABI_VERSION)
	{
		write_err(err_buf, err_buf_len, "YaapTdcGroupJitRequest ABI version mismatch");
		return false;
	}

	std::memset(out, 0, sizeof(*out));
	const auto t_start = std::chrono::steady_clock::now();

	std::lock_guard<std::mutex> lock(g_engine_mu);
	std::string llvm_err;
	uint64_t init_ns = 0;
	if (!ensure_singleton_engine_locked(&init_ns, &llvm_err))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const bool use_obj_cache = (g_obj_cache_cbs.lookup != nullptr);
	const uint64_t key_hash = use_obj_cache ? yaap_jit_hash_tdc_group_request(req) : 0ULL;
	char hash_name[128];
	char match_name[128];
	char scatter_name[128];
	if (use_obj_cache)
	{
		std::snprintf(hash_name, sizeof(hash_name), "yaap_tg_%016llx_h",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(match_name, sizeof(match_name), "yaap_tg_%016llx_m",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(scatter_name, sizeof(scatter_name), "yaap_tg_%016llx_s",
					  static_cast<unsigned long long>(key_hash));
		uint64_t h_addr = 0, m_addr = 0, s_addr = 0, link_ns = 0;
		YaapOrcModuleHandle *hit_handle = nullptr;
		int hit = try_load_from_obj_cache_locked(
			key_hash, YAAP_JIT_OBJ_TDC_GROUP,
			hash_name, &h_addr, match_name, &m_addr,
			&hit_handle, &link_ns, &llvm_err,
			scatter_name, &s_addr);
		if (hit == 1)
		{
			const auto t_end = std::chrono::steady_clock::now();
			out->context = hit_handle;
			out->hash_batch_fn = reinterpret_cast<YaapCompiledTdcHashBatchFn>(static_cast<uintptr_t>(h_addr));
			out->match_fn = reinterpret_cast<YaapCompiledTdcMatchFn>(static_cast<uintptr_t>(m_addr));
			out->scatter_init_fn = req->can_scatter_init
				? reinterpret_cast<YaapCompiledTdcScatterInitFn>(static_cast<uintptr_t>(s_addr))
				: nullptr;
			out->compile_ns = static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
			out->engine_init_ns = init_ns;
			out->codegen_link_ns = link_ns;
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
		std::snprintf(hash_name, sizeof(hash_name), "pg_yaap_tdc_hash_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(match_name, sizeof(match_name), "pg_yaap_tdc_match_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(scatter_name, sizeof(scatter_name), "pg_yaap_tdc_scatter_%llu",
					  static_cast<unsigned long long>(serial));
	}

	const auto t_ir_start = std::chrono::steady_clock::now();
	LLVMOrcThreadSafeContextRef tsc = nullptr;
	LLVMContextRef lc = nullptr;
	if (!allocate_thread_safe_llvm_context(&tsc, &lc))
	{
		abort_obj_cache_compile_if_active(key_hash, use_obj_cache ? YAAP_JIT_OBJ_TDC_GROUP : 0u);
		write_err(err_buf, err_buf_len, "failed to allocate Orc ThreadSafeContext");
		return false;
	}

	LLVMModuleRef mod = LLVMModuleCreateWithNameInContext("pg_yaap_tdc_group_jit", lc);
	LLVMSetTarget(mod, LLVMOrcLLJITGetTripleString(g_engine.lljit));
	LLVMSetDataLayout(mod, LLVMOrcLLJITGetDataLayoutStr(g_engine.lljit));

	if (build_tdc_hash_batch_fn(mod, req, hash_name) == nullptr ||
		build_tdc_match_fn(mod, req, match_name) == nullptr ||
		build_tdc_scatter_init_fn(mod, req, scatter_name) == nullptr)
	{
		LLVMDisposeModule(mod);
		LLVMOrcDisposeThreadSafeContext(tsc);
		abort_obj_cache_compile_if_active(key_hash, use_obj_cache ? YAAP_JIT_OBJ_TDC_GROUP : 0u);
		write_err(err_buf, err_buf_len, "failed to build TDC group JIT IR");
		return false;
	}

	const auto t_ir_end = std::chrono::steady_clock::now();
	const uint64_t ir_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_ir_end - t_ir_start).count());

	uint64_t hash_addr = 0, match_addr = 0, scatter_addr = 0;
	uint64_t opt_ns = 0, codegen_ns = 0;
	YaapOrcModuleHandle *handle = nullptr;

	if (!optimize_and_link_module_locked(mod, tsc, req->opt_tier,
										 hash_name, &hash_addr,
										 match_name, &match_addr,
										 &handle, &opt_ns, &codegen_ns, &llvm_err,
										 key_hash, use_obj_cache ? YAAP_JIT_OBJ_TDC_GROUP : 0u,
										 scatter_name, &scatter_addr))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const auto t_end = std::chrono::steady_clock::now();
	out->context = handle;
	out->hash_batch_fn = reinterpret_cast<YaapCompiledTdcHashBatchFn>(static_cast<uintptr_t>(hash_addr));
	out->match_fn = reinterpret_cast<YaapCompiledTdcMatchFn>(static_cast<uintptr_t>(match_addr));
	out->scatter_init_fn = req->can_scatter_init
		? reinterpret_cast<YaapCompiledTdcScatterInitFn>(static_cast<uintptr_t>(scatter_addr))
		: nullptr;
	out->compile_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
	out->engine_init_ns = init_ns;
	out->ir_build_ns = ir_ns;
	out->opt_pass_ns = opt_ns;
	out->codegen_link_ns = codegen_ns;
	return true;
}

/* ============================================================================
 * Step 3C: Single-Pass Row-Major Prefetched Hash Join Right-Payload Gather
 * ============================================================================ */

static LLVMValueRef
build_join_right_gather_fn(LLVMModuleRef mod,
						   const YaapJoinRightGatherJitRequest *req,
						   const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef void_ty = LLVMVoidTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kValidityAllValidByteOff = 256u;

	/* uint32_t fn(right_rows, out_cols, out_row_base, batch_count, out_ext_str_rows) */
	LLVMTypeRef pt[5] = {ptr_ptr_i8, ptr_i8, i16, i16, ptr_i16};
	LLVMTypeRef fn_sig = LLVMFunctionType(i32, pt, 5, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);
	l_param_add_enum_attr(fn, 0, "noalias", 7);
	l_param_add_enum_attr(fn, 1, "noalias", 7);
	l_param_add_enum_attr(fn, 4, "noalias", 7);

	LLVMValueRef v_right_rows = LLVMGetParam(fn, 0);
	LLVMValueRef v_out_cols = LLVMGetParam(fn, 1);
	LLVMValueRef v_out_base16 = LLVMGetParam(fn, 2);
	LLVMValueRef v_batch_cnt16 = LLVMGetParam(fn, 3);
	LLVMValueRef v_out_ext_rows = LLVMGetParam(fn, 4);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};

	LLVMTypeRef pf_pt[4] = {ptr_i8, i32, i32, i32};
	LLVMTypeRef pf_ty = LLVMFunctionType(void_ty, pf_pt, 4, 0);
	LLVMValueRef fn_prefetch = LLVMGetNamedFunction(mod, "llvm.prefetch.p0");
	if (fn_prefetch == nullptr)
		fn_prefetch = LLVMAddFunction(mod, "llvm.prefetch.p0", pf_ty);

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMBasicBlockRef bb_setup = LLVMAppendBasicBlockInContext(lc, fn, "setup");
	LLVMBasicBlockRef bb_cond = LLVMAppendBasicBlockInContext(lc, fn, "loop.cond");
	LLVMBasicBlockRef bb_body = LLVMAppendBasicBlockInContext(lc, fn, "loop.body");
	LLVMBasicBlockRef bb_pf = LLVMAppendBasicBlockInContext(lc, fn, "loop.pf");
	LLVMBasicBlockRef bb_load_row = LLVMAppendBasicBlockInContext(lc, fn, "loop.row");
	LLVMBasicBlockRef bb_row_null = LLVMAppendBasicBlockInContext(lc, fn, "row.null");
	LLVMBasicBlockRef bb_row_valid = LLVMAppendBasicBlockInContext(lc, fn, "row.valid");
	LLVMBasicBlockRef bb_latch = LLVMAppendBasicBlockInContext(lc, fn, "loop.latch");
	LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(lc, fn, "exit");

	LLVMPositionBuilderAtEnd(b, bb_entry);
	LLVMValueRef ext_cnt_p = LLVMBuildAlloca(b, i32, "ext_cnt_p");
	LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), ext_cnt_p);
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, v_batch_cnt16, LLVMConstInt(i16, 0, 0), ""),
					bb_exit, bb_setup);

	LLVMPositionBuilderAtEnd(b, bb_setup);
	LLVMValueRef v_out_base32 = LLVMBuildZExt(b, v_out_base16, i32, "out_base32");
	LLVMValueRef v_cnt32 = LLVMBuildZExt(b, v_batch_cnt16, i32, "cnt32");

	std::vector<LLVMValueRef> out_data(req->num_cols, nullptr);
	std::vector<LLVMValueRef> out_val(req->num_cols, nullptr);
	for (uint16_t c = 0; c < req->num_cols; ++c)
	{
		const uint32_t sb = static_cast<uint32_t>(req->cols[c].out_col_idx) * kColSliceBytes;
		out_data[c] = load_ptr_at(v_out_cols, sb + kColSliceOffData, ptr_i8);
		out_val[c] = load_ptr_at(v_out_cols, sb + kColSliceOffValidity, ptr_i64);
	}
	LLVMBuildBr(b, bb_cond);

	LLVMPositionBuilderAtEnd(b, bb_cond);
	LLVMValueRef v_b = LLVMBuildPhi(b, i32, "b");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_b, v_cnt32, ""), bb_body, bb_exit);

	LLVMPositionBuilderAtEnd(b, bb_body);
	LLVMValueRef v_pf_b = LLVMBuildAdd(b, v_b, LLVMConstInt(i32, 16, 0), "");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_pf_b, v_cnt32, ""), bb_pf, bb_load_row);

	LLVMPositionBuilderAtEnd(b, bb_pf);
	{
		LLVMValueRef pf64 = LLVMBuildZExt(b, v_pf_b, i64, "");
		LLVMValueRef pf_row = LLVMBuildLoad2(b, ptr_i8, LLVMBuildGEP2(b, ptr_i8, v_right_rows, &pf64, 1, ""), "");
		LLVMValueRef pf_args[4] = {
			pf_row,
			LLVMConstInt(i32, 0, 0),
			LLVMConstInt(i32, 3, 0),
			LLVMConstInt(i32, 1, 0)
		};
		LLVMBuildCall2(b, pf_ty, fn_prefetch, pf_args, 4, "");
		LLVMBuildBr(b, bb_load_row);
	}

	LLVMPositionBuilderAtEnd(b, bb_load_row);
	LLVMValueRef v_b64 = LLVMBuildZExt(b, v_b, i64, "");
	LLVMValueRef v_rrow = LLVMBuildLoad2(b, ptr_i8, LLVMBuildGEP2(b, ptr_i8, v_right_rows, &v_b64, 1, ""), "rrow");
	LLVMValueRef v_out_r32 = LLVMBuildAdd(b, v_out_base32, v_b, "out_r32");
	LLVMValueRef v_out_r64 = LLVMBuildZExt(b, v_out_r32, i64, "out_r64");

	auto emit_store_zero_and_null = [&](uint16_t c, const char *tag_prefix) {
		const YaapJoinRightGatherColABI &gc = req->cols[c];
		LLVMValueRef dp = out_data[c];
		switch (static_cast<YaapTdcColKind>(gc.col_kind))
		{
			case YAAP_TDC_COL_UINT8:
				LLVMBuildStore(b, LLVMConstInt(i8, 0, 0), LLVMBuildGEP2(b, i8, dp, &v_out_r64, 1, ""));
				break;
			case YAAP_TDC_COL_INT16:
				LLVMBuildStore(b, LLVMConstInt(i16, 0, 0),
							   LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, dp, ptr_i16, ""), &v_out_r64, 1, ""));
				break;
			case YAAP_TDC_COL_INT32:
			case YAAP_TDC_COL_UINT32:
			case YAAP_TDC_COL_FLOAT32:
				LLVMBuildStore(b, LLVMConstInt(i32, 0, 0),
							   LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, dp, ptr_i32, ""), &v_out_r64, 1, ""));
				break;
			case YAAP_TDC_COL_INT64:
			case YAAP_TDC_COL_FLOAT64:
				LLVMBuildStore(b, LLVMConstInt(i64, 0, 0),
							   LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, dp, ptr_i64, ""), &v_out_r64, 1, ""));
				break;
			case YAAP_TDC_COL_INT128:
			case YAAP_TDC_COL_STRING_REF:
			default:
			{
				LLVMValueRef off16 = LLVMBuildShl(b, v_out_r64, LLVMConstInt(i64, 4, 0), "");
				LLVMValueRef p64 = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, dp, &off16, 1, ""), ptr_i64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), p64);
				LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), LLVMBuildGEP2(b, i64, p64, &c1, 1, ""));
				break;
			}
		}

		LLVMValueRef vw = out_val[c];
		LLVMBasicBlockRef bb_clr = l_bb_append_v(fn, "%s.c%u.clr", tag_prefix, c);
		LLVMBasicBlockRef bb_nxt = l_bb_append_v(fn, "%s.c%u.nxt", tag_prefix, c);
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntNE, vw, LLVMConstPointerNull(ptr_i64), ""), bb_clr, bb_nxt);

		LLVMPositionBuilderAtEnd(b, bb_clr);
		LLVMValueRef w_idx = LLVMBuildLShr(b, v_out_r32, LLVMConstInt(i32, 6, 0), "");
		LLVMValueRef b_idx = LLVMBuildZExt(b, LLVMBuildAnd(b, v_out_r32, LLVMConstInt(i32, 63, 0), ""), i64, "");
		LLVMValueRef wp = LLVMBuildGEP2(b, i64, vw, &w_idx, 1, "");
		LLVMValueRef clear_mask = LLVMBuildNot(b, LLVMBuildShl(b, LLVMConstInt(i64, 1, 0), b_idx, ""), "");
		LLVMBuildStore(b, LLVMBuildAnd(b, LLVMBuildLoad2(b, i64, wp, ""), clear_mask, ""), wp);
		/* Maintain EvalValidityMask Strong Invariant #2: clear all_valid at byte offset 256 */
		LLVMValueRef av_p = gep_byte_const(LLVMBuildBitCast(b, vw, ptr_i8, ""), kValidityAllValidByteOff);
		LLVMBuildStore(b, LLVMConstInt(i8, 0, 0), av_p);
		LLVMBuildBr(b, bb_nxt);

		LLVMPositionBuilderAtEnd(b, bb_nxt);
	};

	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, v_rrow, LLVMConstPointerNull(ptr_i8), ""),
					bb_row_null, bb_row_valid);

	/* Unmatched outer-join row (rrow == NULL): mark every right column NULL */
	LLVMPositionBuilderAtEnd(b, bb_row_null);
	for (uint16_t c = 0; c < req->num_cols; ++c)
		emit_store_zero_and_null(c, "rn");
	LLVMBuildBr(b, bb_latch);

	/* Matched build row (rrow != NULL): single-pass gather across all right payload columns */
	LLVMPositionBuilderAtEnd(b, bb_row_valid);
	{
		/* Coalesce null_byte_off loads so each distinct build validity byte is loaded once */
		std::vector<std::pair<uint32_t, LLVMValueRef>> cached_vbytes;
		auto get_rrow_vbyte = [&](uint32_t byte_off) -> LLVMValueRef {
			for (const auto &kv : cached_vbytes)
			{
				if (kv.first == byte_off)
					return kv.second;
			}
			LLVMValueRef ld = LLVMBuildLoad2(b, i8, gep_byte_const(v_rrow, byte_off), "");
			cached_vbytes.emplace_back(byte_off, ld);
			return ld;
		};

		LLVMValueRef has_ext_str = LLVMConstInt(i1, 0, 0);
		for (uint16_t c = 0; c < req->num_cols; ++c)
		{
			const YaapJoinRightGatherColABI &gc = req->cols[c];
			LLVMBasicBlockRef bb_copy = l_bb_append_v(fn, "rv.c%u.cp", c);
			LLVMBasicBlockRef bb_done_c = l_bb_append_v(fn, "rv.c%u.dn", c);

			if (gc.has_null_bit != 0)
			{
				LLVMValueRef vb = get_rrow_vbyte(gc.null_byte_off);
				LLVMValueRef is_n = LLVMBuildICmp(
					b, LLVMIntNE,
					LLVMBuildAnd(b, vb, LLVMConstInt(i8, gc.null_bit_mask, 0), ""),
					LLVMConstInt(i8, 0, 0), "");
				LLVMBasicBlockRef bb_null_c = l_bb_append_v(fn, "rv.c%u.nl", c);
				LLVMBuildCondBr(b, is_n, bb_null_c, bb_copy);

				LLVMPositionBuilderAtEnd(b, bb_null_c);
				emit_store_zero_and_null(c, "rcn");
				LLVMBasicBlockRef bb_null_end = LLVMGetInsertBlock(b);
				LLVMBuildBr(b, bb_done_c);

				LLVMPositionBuilderAtEnd(b, bb_copy);
				LLVMValueRef src_p = gep_byte_const(v_rrow, gc.right_offset);
				LLVMValueRef dp = out_data[c];
				LLVMValueRef ext_on_copy = has_ext_str;
				switch (static_cast<YaapTdcColKind>(gc.col_kind))
				{
					case YAAP_TDC_COL_UINT8:
						LLVMBuildStore(b, LLVMBuildLoad2(b, i8, src_p, ""),
									   LLVMBuildGEP2(b, i8, dp, &v_out_r64, 1, ""));
						break;
					case YAAP_TDC_COL_INT16:
					{
						LLVMValueRef ld = LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, src_p, ptr_i16, ""), "");
						LLVMSetAlignment(ld, 1);
						LLVMBuildStore(b, ld, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, dp, ptr_i16, ""), &v_out_r64, 1, ""));
						break;
					}
					case YAAP_TDC_COL_INT32:
					case YAAP_TDC_COL_UINT32:
					case YAAP_TDC_COL_FLOAT32:
					{
						LLVMValueRef ld = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, src_p, ptr_i32, ""), "");
						LLVMSetAlignment(ld, 1);
						LLVMBuildStore(b, ld, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, dp, ptr_i32, ""), &v_out_r64, 1, ""));
						break;
					}
					case YAAP_TDC_COL_INT64:
					case YAAP_TDC_COL_FLOAT64:
					{
						LLVMValueRef ld = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, src_p, ptr_i64, ""), "");
						LLVMSetAlignment(ld, 1);
						LLVMBuildStore(b, ld, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, dp, ptr_i64, ""), &v_out_r64, 1, ""));
						break;
					}
					case YAAP_TDC_COL_INT128:
					case YAAP_TDC_COL_STRING_REF:
					default:
					{
						LLVMValueRef sp64 = LLVMBuildBitCast(b, src_p, ptr_i64, "");
						LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
						LLVMValueRef w0 = LLVMBuildLoad2(b, i64, sp64, "");
						LLVMSetAlignment(w0, 1);
						LLVMValueRef w1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, sp64, &c1, 1, ""), "");
						LLVMSetAlignment(w1, 1);
						LLVMValueRef off16 = LLVMBuildShl(b, v_out_r64, LLVMConstInt(i64, 4, 0), "");
						LLVMValueRef dp64 = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, dp, &off16, 1, ""), ptr_i64, "");
						LLVMBuildStore(b, w0, dp64);
						LLVMBuildStore(b, w1, LLVMBuildGEP2(b, i64, dp64, &c1, 1, ""));
						if (gc.col_kind == YAAP_TDC_COL_STRING_REF)
						{
							LLVMValueRef is_ext = LLVMBuildICmp(
								b, LLVMIntUGT, LLVMBuildTrunc(b, w0, i32, ""), LLVMConstInt(i32, 12, 0), "");
							ext_on_copy = LLVMBuildOr(b, has_ext_str, is_ext, "");
						}
						break;
					}
				}
				LLVMBasicBlockRef bb_copy_end = LLVMGetInsertBlock(b);
				LLVMBuildBr(b, bb_done_c);

				LLVMPositionBuilderAtEnd(b, bb_done_c);
				if (gc.col_kind == YAAP_TDC_COL_STRING_REF)
				{
					LLVMValueRef ephi = LLVMBuildPhi(b, i1, "");
					LLVMValueRef evs[2] = {has_ext_str, ext_on_copy};
					LLVMBasicBlockRef ebs[2] = {bb_null_end, bb_copy_end};
					LLVMAddIncoming(ephi, evs, ebs, 2);
					has_ext_str = ephi;
				}
			}
			else
			{
				LLVMBuildBr(b, bb_copy);
				LLVMPositionBuilderAtEnd(b, bb_copy);
				LLVMValueRef src_p = gep_byte_const(v_rrow, gc.right_offset);
				LLVMValueRef dp = out_data[c];
				switch (static_cast<YaapTdcColKind>(gc.col_kind))
				{
					case YAAP_TDC_COL_UINT8:
						LLVMBuildStore(b, LLVMBuildLoad2(b, i8, src_p, ""),
									   LLVMBuildGEP2(b, i8, dp, &v_out_r64, 1, ""));
						break;
					case YAAP_TDC_COL_INT16:
					{
						LLVMValueRef ld = LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, src_p, ptr_i16, ""), "");
						LLVMSetAlignment(ld, 1);
						LLVMBuildStore(b, ld, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, dp, ptr_i16, ""), &v_out_r64, 1, ""));
						break;
					}
					case YAAP_TDC_COL_INT32:
					case YAAP_TDC_COL_UINT32:
					case YAAP_TDC_COL_FLOAT32:
					{
						LLVMValueRef ld = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, src_p, ptr_i32, ""), "");
						LLVMSetAlignment(ld, 1);
						LLVMBuildStore(b, ld, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, dp, ptr_i32, ""), &v_out_r64, 1, ""));
						break;
					}
					case YAAP_TDC_COL_INT64:
					case YAAP_TDC_COL_FLOAT64:
					{
						LLVMValueRef ld = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, src_p, ptr_i64, ""), "");
						LLVMSetAlignment(ld, 1);
						LLVMBuildStore(b, ld, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, dp, ptr_i64, ""), &v_out_r64, 1, ""));
						break;
					}
					case YAAP_TDC_COL_INT128:
					case YAAP_TDC_COL_STRING_REF:
					default:
					{
						LLVMValueRef sp64 = LLVMBuildBitCast(b, src_p, ptr_i64, "");
						LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
						LLVMValueRef w0 = LLVMBuildLoad2(b, i64, sp64, "");
						LLVMSetAlignment(w0, 1);
						LLVMValueRef w1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, sp64, &c1, 1, ""), "");
						LLVMSetAlignment(w1, 1);
						LLVMValueRef off16 = LLVMBuildShl(b, v_out_r64, LLVMConstInt(i64, 4, 0), "");
						LLVMValueRef dp64 = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, dp, &off16, 1, ""), ptr_i64, "");
						LLVMBuildStore(b, w0, dp64);
						LLVMBuildStore(b, w1, LLVMBuildGEP2(b, i64, dp64, &c1, 1, ""));
						if (gc.col_kind == YAAP_TDC_COL_STRING_REF)
						{
							LLVMValueRef is_ext = LLVMBuildICmp(
								b, LLVMIntUGT, LLVMBuildTrunc(b, w0, i32, ""), LLVMConstInt(i32, 12, 0), "");
							has_ext_str = LLVMBuildOr(b, has_ext_str, is_ext, "");
						}
						break;
					}
				}
				LLVMBuildBr(b, bb_done_c);
				LLVMPositionBuilderAtEnd(b, bb_done_c);
			}
		}

		LLVMBasicBlockRef bb_rec_ext = LLVMAppendBasicBlockInContext(lc, fn, "row.rec_ext");
		LLVMBuildCondBr(b, has_ext_str, bb_rec_ext, bb_latch);

		LLVMPositionBuilderAtEnd(b, bb_rec_ext);
		LLVMValueRef cur_e = LLVMBuildLoad2(b, i32, ext_cnt_p, "");
		LLVMValueRef cur_e64 = LLVMBuildZExt(b, cur_e, i64, "");
		LLVMBuildStore(b, LLVMBuildTrunc(b, v_b, i16, ""),
					   LLVMBuildGEP2(b, i16, v_out_ext_rows, &cur_e64, 1, ""));
		LLVMBuildStore(b, LLVMBuildAdd(b, cur_e, LLVMConstInt(i32, 1, 0), ""), ext_cnt_p);
		LLVMBuildBr(b, bb_latch);
	}

	LLVMPositionBuilderAtEnd(b, bb_latch);
	LLVMValueRef v_b_next = LLVMBuildAdd(b, v_b, LLVMConstInt(i32, 1, 0), "");
	LLVMBuildBr(b, bb_cond);
	{
		LLVMValueRef bvs[2] = {LLVMConstInt(i32, 0, 0), v_b_next};
		LLVMBasicBlockRef bbs[2] = {bb_setup, bb_latch};
		LLVMAddIncoming(v_b, bvs, bbs, 2);
	}

	LLVMPositionBuilderAtEnd(b, bb_exit);
	LLVMBuildRet(b, LLVMBuildLoad2(b, i32, ext_cnt_p, ""));

	LLVMDisposeBuilder(b);
	return fn;
}

static bool
yaap_llvmjit_compile_join_right_gather_kernel(const YaapJoinRightGatherJitRequest *req,
											  YaapJoinRightGatherCompileResult *out,
											  char *err_buf,
											  size_t err_buf_len)
{
	if (req == nullptr || out == nullptr || req->cols == nullptr || req->num_cols == 0)
	{
		write_err(err_buf, err_buf_len, "invalid YaapJoinRightGatherJitRequest");
		return false;
	}
	if (req->abi_version != YAAP_JIT_RUNTIME_ABI_VERSION)
	{
		write_err(err_buf, err_buf_len, "YaapJoinRightGatherJitRequest ABI version mismatch");
		return false;
	}

	std::memset(out, 0, sizeof(*out));
	const auto t_start = std::chrono::steady_clock::now();

	std::lock_guard<std::mutex> lock(g_engine_mu);
	std::string llvm_err;
	uint64_t init_ns = 0;
	if (!ensure_singleton_engine_locked(&init_ns, &llvm_err))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const bool use_obj_cache = (g_obj_cache_cbs.lookup != nullptr);
	const uint64_t key_hash = use_obj_cache ? yaap_jit_hash_join_right_gather_request(req) : 0ULL;
	char gather_name[128];
	if (use_obj_cache)
	{
		std::snprintf(gather_name, sizeof(gather_name), "yaap_jg_%016llx_g",
					  static_cast<unsigned long long>(key_hash));
		uint64_t g_addr = 0, link_ns = 0;
		YaapOrcModuleHandle *hit_handle = nullptr;
		int hit = try_load_from_obj_cache_locked(
			key_hash, YAAP_JIT_OBJ_JOIN_GATHER,
			gather_name, &g_addr, nullptr, nullptr,
			&hit_handle, &link_ns, &llvm_err);
		if (hit == 1)
		{
			const auto t_end = std::chrono::steady_clock::now();
			out->context = hit_handle;
			out->gather_fn = reinterpret_cast<YaapCompiledJoinRightGatherFn>(static_cast<uintptr_t>(g_addr));
			out->compile_ns = static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
			out->engine_init_ns = init_ns;
			out->codegen_link_ns = link_ns;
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
		std::snprintf(gather_name, sizeof(gather_name), "pg_yaap_join_gather_%llu",
					  static_cast<unsigned long long>(serial));
	}

	const auto t_ir_start = std::chrono::steady_clock::now();
	LLVMOrcThreadSafeContextRef tsc = nullptr;
	LLVMContextRef lc = nullptr;
	if (!allocate_thread_safe_llvm_context(&tsc, &lc))
	{
		abort_obj_cache_compile_if_active(key_hash, use_obj_cache ? YAAP_JIT_OBJ_JOIN_GATHER : 0u);
		write_err(err_buf, err_buf_len, "failed to allocate Orc ThreadSafeContext");
		return false;
	}

	LLVMModuleRef mod = LLVMModuleCreateWithNameInContext("pg_yaap_join_gather_jit", lc);
	LLVMSetTarget(mod, LLVMOrcLLJITGetTripleString(g_engine.lljit));
	LLVMSetDataLayout(mod, LLVMOrcLLJITGetDataLayoutStr(g_engine.lljit));

	if (build_join_right_gather_fn(mod, req, gather_name) == nullptr)
	{
		LLVMDisposeModule(mod);
		LLVMOrcDisposeThreadSafeContext(tsc);
		abort_obj_cache_compile_if_active(key_hash, use_obj_cache ? YAAP_JIT_OBJ_JOIN_GATHER : 0u);
		write_err(err_buf, err_buf_len, "failed to build join right gather JIT IR");
		return false;
	}

	const auto t_ir_end = std::chrono::steady_clock::now();
	const uint64_t ir_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_ir_end - t_ir_start).count());

	uint64_t gather_addr = 0, opt_ns = 0, codegen_ns = 0;
	YaapOrcModuleHandle *handle = nullptr;

	if (!optimize_and_link_module_locked(mod, tsc, req->opt_tier,
										 gather_name, &gather_addr,
										 nullptr, nullptr,
										 &handle, &opt_ns, &codegen_ns, &llvm_err,
										 key_hash, use_obj_cache ? YAAP_JIT_OBJ_JOIN_GATHER : 0u))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const auto t_end = std::chrono::steady_clock::now();
	out->context = handle;
	out->gather_fn = reinterpret_cast<YaapCompiledJoinRightGatherFn>(static_cast<uintptr_t>(gather_addr));
	out->compile_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
	out->engine_init_ns = init_ns;
	out->ir_build_ns = ir_ns;
	out->opt_pass_ns = opt_ns;
	out->codegen_link_ns = codegen_ns;
	return true;
}

/* ============================================================================
 * Step 4C: Prefix-Sort & Top-N Register-Direct Big-Endian Encoder & Tiebreak
 * ============================================================================ */

static LLVMValueRef
emit_encode_f32_order_u32(LLVMBuilderRef b, LLVMContextRef lc, LLVMValueRef raw_i32)
{
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMValueRef canon = emit_canon_f32_bits(b, lc, raw_i32);
	LLVMValueRef sign_mask = LLVMBuildOr(
		b, LLVMBuildAShr(b, canon, LLVMConstInt(i32, 31, 0), ""),
		LLVMConstInt(i32, 0x80000000u, 0), "");
	return LLVMBuildXor(b, canon, sign_mask, "");
}

static LLVMValueRef
emit_encode_f64_order_u64(LLVMBuilderRef b, LLVMContextRef lc, LLVMValueRef raw_i64)
{
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMValueRef canon = emit_canon_f64_bits(b, lc, raw_i64);
	LLVMValueRef sign_mask = LLVMBuildOr(
		b, LLVMBuildAShr(b, canon, LLVMConstInt(i64, 63, 0), ""),
		LLVMConstInt(i64, 0x8000000000000000ULL, 0), "");
	return LLVMBuildXor(b, canon, sign_mask, "");
}

/*
 * Pack `num_bytes` (1..8) big-endian-ordered bytes from `full_u64` (whose natural
 * width is `need_bytes` in {1, 2, 4, 8}) into `words[0..n_words)` starting at
 * byte position `vpos` (0 <= vpos, vpos + num_bytes <= n_words * 8).
 */
static void
emit_pack_scalar_be_words(LLVMBuilderRef b,
						  LLVMContextRef lc,
						  LLVMValueRef *words,
						  uint8_t n_words,
						  uint8_t vpos,
						  uint8_t need_bytes,
						  uint8_t num_bytes,
						  bool asc,
						  LLVMValueRef full_u64)
{
	if (num_bytes == 0 || vpos >= n_words * 8u)
		return;
	const uint8_t max_avail = static_cast<uint8_t>(n_words * 8u - vpos);
	const uint8_t B = std::min<uint8_t>(num_bytes, std::min<uint8_t>(need_bytes, max_avail));
	if (B == 0)
		return;

	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMValueRef top = full_u64;
	if (need_bytes < 8u)
	{
		const uint64_t need_mask = (1ULL << (need_bytes * 8u)) - 1ULL;
		top = LLVMBuildAnd(b, top, LLVMConstInt(i64, need_mask, 0), "");
	}
	if (B < need_bytes)
	{
		const uint32_t drop_sh = static_cast<uint32_t>(need_bytes - B) * 8u;
		top = LLVMBuildLShr(b, top, LLVMConstInt(i64, drop_sh, 0), "");
	}
	const uint64_t b_mask = (B == 8u) ? ~0ULL : ((1ULL << (B * 8u)) - 1ULL);
	if (!asc)
		top = LLVMBuildXor(b, top, LLVMConstInt(i64, b_mask, 0), "");
	else if (B < 8u)
		top = LLVMBuildAnd(b, top, LLVMConstInt(i64, b_mask, 0), "");

	const uint8_t w = static_cast<uint8_t>(vpos >> 3);
	const uint8_t off_in_w = static_cast<uint8_t>(vpos & 7u);
	if (off_in_w + B <= 8u)
	{
		const uint32_t sh = static_cast<uint32_t>(8u - off_in_w - B) * 8u;
		LLVMValueRef placed = (sh == 0u)
			? top
			: LLVMBuildShl(b, top, LLVMConstInt(i64, sh, 0), "");
		words[w] = LLVMBuildOr(b, words[w], placed, "");
	}
	else
	{
		const uint8_t b1 = static_cast<uint8_t>(8u - off_in_w);
		const uint8_t b2 = static_cast<uint8_t>(B - b1);
		LLVMValueRef part1 = LLVMBuildLShr(b, top, LLVMConstInt(i64, static_cast<uint32_t>(b2) * 8u, 0), "");
		words[w] = LLVMBuildOr(b, words[w], part1, "");
		if (static_cast<uint8_t>(w + 1u) < n_words)
		{
			const uint64_t low_mask = (1ULL << (b2 * 8u)) - 1ULL;
			LLVMValueRef low_part = LLVMBuildAnd(b, top, LLVMConstInt(i64, low_mask, 0), "");
			LLVMValueRef part2 = LLVMBuildShl(
				b, low_part, LLVMConstInt(i64, static_cast<uint32_t>(8u - b2) * 8u, 0), "");
			words[w + 1u] = LLVMBuildOr(b, words[w + 1u], part2, "");
		}
	}
}

static void
emit_encode_string_into_buf(LLVMBuilderRef b,
							LLVMContextRef lc,
							LLVMModuleRef mod,
							LLVMValueRef fn,
							uint32_t tag_id,
							LLVMValueRef str_buf_i8p,
							uint8_t vpos,
							uint8_t B,
							bool asc,
							bool trim_spaces,
							LLVMValueRef char_ptr,
							LLVMValueRef raw_len32)
{
	if (B == 0)
		return;
	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef void_ty = LLVMVoidTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);

	LLVMValueRef off_vpos = LLVMConstInt(i64, vpos, 0);
	LLVMValueRef dst_base = LLVMBuildGEP2(b, i8, str_buf_i8p, &off_vpos, 1, "");

	if (!asc)
	{
		LLVMTypeRef ms_pt[4] = {ptr_i8, i8, i64, i1};
		LLVMTypeRef ms_ty = LLVMFunctionType(void_ty, ms_pt, 4, 0);
		LLVMValueRef fn_memset = LLVMGetNamedFunction(mod, "llvm.memset.p0.i64");
		if (fn_memset == nullptr)
			fn_memset = LLVMAddFunction(mod, "llvm.memset.p0.i64", ms_ty);
		LLVMValueRef ms_args[4] = {
			dst_base,
			LLVMConstInt(i8, 0xFFu, 0),
			LLVMConstInt(i64, B, 0),
			LLVMConstInt(i1, 0, 0)
		};
		LLVMBuildCall2(b, ms_ty, fn_memset, ms_args, 4, "");
	}

	LLVMBasicBlockRef bb_ptr_ok = l_bb_append_v(fn, "ps.s%u.pok", tag_id);
	LLVMBasicBlockRef bb_done = l_bb_append_v(fn, "ps.s%u.dn", tag_id);
	LLVMValueRef has_chars = LLVMBuildAnd(
		b,
		LLVMBuildICmp(b, LLVMIntNE, char_ptr, LLVMConstPointerNull(ptr_i8), ""),
		LLVMBuildICmp(b, LLVMIntUGT, raw_len32, LLVMConstInt(i32, 0, 0), ""), "");
	LLVMBuildCondBr(b, has_chars, bb_ptr_ok, bb_done);

	LLVMPositionBuilderAtEnd(b, bb_ptr_ok);
	LLVMValueRef eff_len32 = raw_len32;
	if (trim_spaces)
	{
		LLVMBasicBlockRef bb_tr_pre = LLVMGetInsertBlock(b);
		LLVMBasicBlockRef bb_tr_cond = l_bb_append_v(fn, "ps.s%u.tc", tag_id);
		LLVMBasicBlockRef bb_tr_chk = l_bb_append_v(fn, "ps.s%u.tk", tag_id);
		LLVMBasicBlockRef bb_tr_end = l_bb_append_v(fn, "ps.s%u.te", tag_id);
		LLVMBuildBr(b, bb_tr_cond);

		LLVMPositionBuilderAtEnd(b, bb_tr_cond);
		LLVMValueRef cur_len = LLVMBuildPhi(b, i32, "");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntUGT, cur_len, LLVMConstInt(i32, 0, 0), ""),
						bb_tr_chk, bb_tr_end);

		LLVMPositionBuilderAtEnd(b, bb_tr_chk);
		LLVMValueRef prev_len = LLVMBuildSub(b, cur_len, LLVMConstInt(i32, 1, 0), "");
		LLVMValueRef prev64 = LLVMBuildZExt(b, prev_len, i64, "");
		LLVMValueRef ch = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, char_ptr, &prev64, 1, ""), "");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, ch, LLVMConstInt(i8, 0x20, 0), ""),
						bb_tr_cond, bb_tr_end);
		{
			LLVMValueRef lvs[2] = {raw_len32, prev_len};
			LLVMBasicBlockRef lbs[2] = {bb_tr_pre, bb_tr_chk};
			LLVMAddIncoming(cur_len, lvs, lbs, 2);
		}

		LLVMPositionBuilderAtEnd(b, bb_tr_end);
		LLVMValueRef fin_len = LLVMBuildPhi(b, i32, "");
		{
			LLVMValueRef fvs[2] = {cur_len, cur_len};
			LLVMBasicBlockRef fbs[2] = {bb_tr_cond, bb_tr_chk};
			LLVMAddIncoming(fin_len, fvs, fbs, 2);
		}
		eff_len32 = fin_len;
	}

	LLVMValueRef v_B32 = LLVMConstInt(i32, B, 0);
	LLVMValueRef copy_n = LLVMBuildSelect(
		b, LLVMBuildICmp(b, LLVMIntULT, eff_len32, v_B32, ""), eff_len32, v_B32, "");
	LLVMBasicBlockRef bb_cp_pre = LLVMGetInsertBlock(b);
	LLVMBasicBlockRef bb_cp_cond = l_bb_append_v(fn, "ps.s%u.cc", tag_id);
	LLVMBasicBlockRef bb_cp_body = l_bb_append_v(fn, "ps.s%u.cb", tag_id);
	LLVMBuildBr(b, bb_cp_cond);

	LLVMPositionBuilderAtEnd(b, bb_cp_cond);
	LLVMValueRef j32 = LLVMBuildPhi(b, i32, "");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, j32, copy_n, ""), bb_cp_body, bb_done);

	LLVMPositionBuilderAtEnd(b, bb_cp_body);
	LLVMValueRef j64 = LLVMBuildZExt(b, j32, i64, "");
	LLVMValueRef ch_ld = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, char_ptr, &j64, 1, ""), "");
	if (!asc)
		ch_ld = LLVMBuildXor(b, ch_ld, LLVMConstInt(i8, 0xFFu, 0), "");
	LLVMBuildStore(b, ch_ld, LLVMBuildGEP2(b, i8, dst_base, &j64, 1, ""));
	LLVMValueRef j_next = LLVMBuildAdd(b, j32, LLVMConstInt(i32, 1, 0), "");
	LLVMBuildBr(b, bb_cp_cond);
	{
		LLVMValueRef jvs[2] = {LLVMConstInt(i32, 0, 0), j_next};
		LLVMBasicBlockRef jbs[2] = {bb_cp_pre, bb_cp_body};
		LLVMAddIncoming(j32, jvs, jbs, 2);
	}

	LLVMPositionBuilderAtEnd(b, bb_done);
}

static LLVMValueRef
build_topn_filter_encode_fn(LLVMModuleRef mod,
							const YaapPrefixSortJitRequest *req,
							const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i1 = LLVMInt1TypeInContext(lc);
	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);
	LLVMTypeRef ptr_ptr_i8 = LLVMPointerType(ptr_i8, 0);

	/* uint32_t fn(in_cols, sel_in, logical_count, bound_w0, out_row_indices, out_w0) */
	LLVMTypeRef pt[6] = {ptr_i8, ptr_i16, i16, i64, ptr_i16, ptr_i64};
	LLVMTypeRef fn_sig = LLVMFunctionType(i32, pt, 6, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);
	l_param_add_enum_attr(fn, 0, "noalias", 7);
	l_param_add_enum_attr(fn, 4, "noalias", 7);
	l_param_add_enum_attr(fn, 5, "noalias", 7);

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMPositionBuilderAtEnd(b, bb_entry);

	if (req->emit_topn_filter == 0 || req->num_prefix_keys == 0 || req->prefix_keys == nullptr)
	{
		LLVMBuildRet(b, LLVMConstInt(i32, 0, 0));
		LLVMDisposeBuilder(b);
		return fn;
	}

	LLVMValueRef v_in_cols = LLVMGetParam(fn, 0);
	LLVMValueRef v_sel_in = LLVMGetParam(fn, 1);
	LLVMValueRef v_count16 = LLVMGetParam(fn, 2);
	LLVMValueRef v_bound_w0 = LLVMGetParam(fn, 3);
	LLVMValueRef v_out_rows = LLVMGetParam(fn, 4);
	LLVMValueRef v_out_w0 = LLVMGetParam(fn, 5);

	constexpr uint32_t kColSliceBytes = 32u;
	constexpr uint32_t kColSliceOffData = 0u;
	constexpr uint32_t kColSliceOffValidity = 8u;
	constexpr uint32_t kColSliceOffDict = 16u;
	constexpr uint32_t kColSliceOffFlags = 24u;
	constexpr uint16_t kFastWantMask =
		YAAP_COL_SLICE_FLAG_CONSTANT | YAAP_COL_SLICE_FLAG_DICTIONARY | YAAP_COL_SLICE_FLAG_ALL_VALID;

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};
	auto load_ptr_at = [&](LLVMValueRef base_i8p, uint32_t byte_off, LLVMTypeRef dst_ptr_ty) {
		LLVMValueRef p = LLVMBuildBitCast(b, gep_byte_const(base_i8p, byte_off), ptr_ptr_i8, "");
		LLVMValueRef raw = LLVMBuildLoad2(b, ptr_i8, p, "");
		return LLVMBuildBitCast(b, raw, dst_ptr_ty, "");
	};

	bool has_str_key = false;
	for (uint16_t k = 0; k < req->num_prefix_keys; ++k)
	{
		const YaapPrefixKeyABI &kp = req->prefix_keys[k];
		const uint8_t vpos = static_cast<uint8_t>(kp.prefix_offset + (kp.has_null ? 1u : 0u));
		if (kp.prefix_offset < 8u && vpos < 8u && kp.value_bytes > 0 &&
			kp.col_kind == YAAP_TDC_COL_STRING_REF)
		{
			has_str_key = true;
		}
	}

	LLVMValueRef str_buf_u64p = has_str_key ? LLVMBuildAlloca(b, i64, "topn_str_buf") : nullptr;
	if (str_buf_u64p != nullptr)
		LLVMSetAlignment(str_buf_u64p, 8);
	LLVMValueRef str_buf_i8p = has_str_key ? LLVMBuildBitCast(b, str_buf_u64p, ptr_i8, "") : nullptr;
	LLVMValueRef out_cnt_p = LLVMBuildAlloca(b, i32, "out_cnt_p");
	LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), out_cnt_p);

	LLVMTypeRef bswap_ty = LLVMFunctionType(i64, &i64, 1, 0);
	LLVMValueRef fn_bswap64 = nullptr;
	if (has_str_key)
	{
		fn_bswap64 = LLVMGetNamedFunction(mod, "llvm.bswap.i64");
		if (fn_bswap64 == nullptr)
			fn_bswap64 = LLVMAddFunction(mod, "llvm.bswap.i64", bswap_ty);
	}

	LLVMBasicBlockRef bb_setup = LLVMAppendBasicBlockInContext(lc, fn, "setup");
	LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(lc, fn, "exit");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, v_count16, LLVMConstInt(i16, 0, 0), ""),
					bb_exit, bb_setup);

	LLVMPositionBuilderAtEnd(b, bb_setup);
	LLVMValueRef v_count32 = LLVMBuildZExt(b, v_count16, i32, "count32");
	LLVMValueRef v_has_sel = LLVMBuildICmp(b, LLVMIntNE, v_sel_in, LLVMConstPointerNull(ptr_i16), "has_sel");

	std::vector<uint8_t> col_used(req->num_in_cols, 0);
	for (uint16_t k = 0; k < req->num_prefix_keys; ++k)
	{
		if (req->prefix_keys[k].prefix_offset < 8u && req->prefix_keys[k].in_col_idx < req->num_in_cols)
			col_used[req->prefix_keys[k].in_col_idx] = 1;
	}

	std::vector<LLVMValueRef> in_data(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_val(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_dict(req->num_in_cols, nullptr);
	std::vector<LLVMValueRef> in_flags(req->num_in_cols, nullptr);
	LLVMValueRef v_all_fast = LLVMConstInt(i1, 1, 0);
	for (uint16_t c = 0; c < req->num_in_cols; ++c)
	{
		if (!col_used[c])
			continue;
		const uint32_t sb = static_cast<uint32_t>(c) * kColSliceBytes;
		in_data[c] = load_ptr_at(v_in_cols, sb + kColSliceOffData, ptr_i8);
		in_val[c] = load_ptr_at(v_in_cols, sb + kColSliceOffValidity, ptr_i64);
		in_dict[c] = load_ptr_at(v_in_cols, sb + kColSliceOffDict, ptr_i16);
		in_flags[c] = LLVMBuildLoad2(
			b, i16, LLVMBuildBitCast(b, gep_byte_const(v_in_cols, sb + kColSliceOffFlags), ptr_i16, ""), "");
		LLVMValueRef is_fast_c = LLVMBuildICmp(
			b, LLVMIntEQ,
			LLVMBuildAnd(b, in_flags[c], LLVMConstInt(i16, kFastWantMask, 0), ""),
			LLVMConstInt(i16, YAAP_COL_SLICE_FLAG_ALL_VALID, 0), "");
		v_all_fast = LLVMBuildAnd(b, v_all_fast, is_fast_c, "");
	}

	auto emit_loop = [&](bool fast_dense, const char *pfx, uint32_t tag_base) -> LLVMBasicBlockRef {
		LLVMBasicBlockRef bb_pre = l_bb_append_v(fn, "%s.pre", pfx);
		LLVMBasicBlockRef bb_cond = l_bb_append_v(fn, "%s.cond", pfx);
		LLVMBasicBlockRef bb_body = l_bb_append_v(fn, "%s.body", pfx);
		LLVMBasicBlockRef bb_sel_ld = l_bb_append_v(fn, "%s.sel", pfx);
		LLVMBasicBlockRef bb_row_ok = l_bb_append_v(fn, "%s.row", pfx);
		LLVMBasicBlockRef bb_keep = l_bb_append_v(fn, "%s.keep", pfx);
		LLVMBasicBlockRef bb_latch = l_bb_append_v(fn, "%s.latch", pfx);

		LLVMPositionBuilderAtEnd(b, bb_pre);
		LLVMBuildBr(b, bb_cond);

		LLVMPositionBuilderAtEnd(b, bb_cond);
		LLVMValueRef v_i = LLVMBuildPhi(b, i32, "i");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i, v_count32, ""), bb_body, bb_exit);

		LLVMPositionBuilderAtEnd(b, bb_body);
		LLVMBuildCondBr(b, v_has_sel, bb_sel_ld, bb_row_ok);

		LLVMPositionBuilderAtEnd(b, bb_sel_ld);
		LLVMValueRef i64_sel = LLVMBuildZExt(b, v_i, i64, "");
		LLVMValueRef sel_phys = LLVMBuildZExt(
			b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, v_sel_in, &i64_sel, 1, ""), ""), i32, "");
		LLVMBuildBr(b, bb_row_ok);

		LLVMPositionBuilderAtEnd(b, bb_row_ok);
		LLVMValueRef v_phys32 = LLVMBuildPhi(b, i32, "phys32");
		{
			LLVMValueRef pvs[2] = {v_i, sel_phys};
			LLVMBasicBlockRef pbs[2] = {bb_body, bb_sel_ld};
			LLVMAddIncoming(v_phys32, pvs, pbs, 2);
		}

		if (has_str_key)
			LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), str_buf_u64p);

		LLVMValueRef words[1] = {LLVMConstInt(i64, 0, 0)};

		for (uint16_t k = 0; k < req->num_prefix_keys; ++k)
		{
			const YaapPrefixKeyABI &kp = req->prefix_keys[k];
			if (kp.prefix_offset >= 8u || kp.in_col_idx >= req->num_in_cols)
				continue;

			const uint16_t c = kp.in_col_idx;
			const bool check_nulls = (!fast_dense && kp.has_null != 0);
			LLVMValueRef eff_idx32 = nullptr;
			LLVMValueRef valid_i1 = nullptr;
			emit_tdc_resolve_slice_row(b, lc, fn, tag_base + k, fast_dense, check_nulls,
									   in_val[c], in_dict[c], in_flags[c],
									   v_phys32, &eff_idx32, &valid_i1);

			if (kp.has_null != 0)
			{
				const uint32_t tag_sh = static_cast<uint32_t>(7u - kp.prefix_offset) * 8u;
				if (fast_dense)
				{
					if (kp.nulls_first != 0)
						words[0] = LLVMBuildOr(b, words[0], LLVMConstInt(i64, 1ULL << tag_sh, 0), "");
				}
				else
				{
					const uint64_t nn_tag = kp.nulls_first ? 1ULL : 0ULL;
					const uint64_t nl_tag = kp.nulls_first ? 0ULL : 1ULL;
					LLVMValueRef tag_u64 = LLVMBuildSelect(
						b, valid_i1,
						LLVMConstInt(i64, nn_tag << tag_sh, 0),
						LLVMConstInt(i64, nl_tag << tag_sh, 0), "");
					words[0] = LLVMBuildOr(b, words[0], tag_u64, "");
				}
			}

			const uint8_t vpos = static_cast<uint8_t>(kp.prefix_offset + (kp.has_null ? 1u : 0u));
			if (vpos >= 8u || kp.value_bytes == 0)
				continue;
			const uint8_t B = std::min<uint8_t>(kp.value_bytes, static_cast<uint8_t>(8u - vpos));

			LLVMBasicBlockRef bb_pre_val = LLVMGetInsertBlock(b);
			LLVMBasicBlockRef bb_enc_val = l_bb_append_v(fn, "%s.k%u.ev", pfx, k);
			LLVMBasicBlockRef bb_after_val = l_bb_append_v(fn, "%s.k%u.av", pfx, k);
			LLVMValueRef w0_before = words[0];

			if (check_nulls)
				LLVMBuildCondBr(b, valid_i1, bb_enc_val, bb_after_val);
			else
				LLVMBuildBr(b, bb_enc_val);

			LLVMPositionBuilderAtEnd(b, bb_enc_val);
			LLVMValueRef idx64 = LLVMBuildZExt(b, eff_idx32, i64, "");
			LLVMValueRef c_data = in_data[c];
			const bool asc = (kp.asc != 0);

			switch (static_cast<YaapTdcColKind>(kp.col_kind))
			{
				case YAAP_TDC_COL_UINT8:
				{
					LLVMValueRef u = LLVMBuildZExt(
						b, LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, c_data, &idx64, 1, ""), ""), i64, "");
					emit_pack_scalar_be_words(b, lc, words, 1, vpos, 1, B, asc, u);
					break;
				}
				case YAAP_TDC_COL_INT16:
				{
					LLVMValueRef raw = LLVMBuildZExt(
						b, LLVMBuildLoad2(b, i16, LLVMBuildGEP2(b, i16, LLVMBuildBitCast(b, c_data, ptr_i16, ""), &idx64, 1, ""), ""),
						i64, "");
					LLVMValueRef u = LLVMBuildXor(b, raw, LLVMConstInt(i64, 0x8000ULL, 0), "");
					emit_pack_scalar_be_words(b, lc, words, 1, vpos, 2, B, asc, u);
					break;
				}
				case YAAP_TDC_COL_INT32:
				{
					LLVMValueRef raw = LLVMBuildZExt(
						b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, c_data, ptr_i32, ""), &idx64, 1, ""), ""),
						i64, "");
					LLVMValueRef u = LLVMBuildXor(b, raw, LLVMConstInt(i64, 0x80000000ULL, 0), "");
					emit_pack_scalar_be_words(b, lc, words, 1, vpos, 4, B, asc, u);
					break;
				}
				case YAAP_TDC_COL_UINT32:
				{
					LLVMValueRef u = LLVMBuildZExt(
						b, LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, c_data, ptr_i32, ""), &idx64, 1, ""), ""),
						i64, "");
					emit_pack_scalar_be_words(b, lc, words, 1, vpos, 4, B, asc, u);
					break;
				}
				case YAAP_TDC_COL_INT64:
				{
					LLVMValueRef raw = LLVMBuildLoad2(
						b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, c_data, ptr_i64, ""), &idx64, 1, ""), "");
					LLVMValueRef u = LLVMBuildXor(b, raw, LLVMConstInt(i64, 0x8000000000000000ULL, 0), "");
					emit_pack_scalar_be_words(b, lc, words, 1, vpos, 8, B, asc, u);
					break;
				}
				case YAAP_TDC_COL_FLOAT32:
				{
					LLVMValueRef raw32 = LLVMBuildLoad2(
						b, i32, LLVMBuildGEP2(b, i32, LLVMBuildBitCast(b, c_data, ptr_i32, ""), &idx64, 1, ""), "");
					LLVMValueRef u = LLVMBuildZExt(b, emit_encode_f32_order_u32(b, lc, raw32), i64, "");
					emit_pack_scalar_be_words(b, lc, words, 1, vpos, 4, B, asc, u);
					break;
				}
				case YAAP_TDC_COL_FLOAT64:
				{
					LLVMValueRef raw64 = LLVMBuildLoad2(
						b, i64, LLVMBuildGEP2(b, i64, LLVMBuildBitCast(b, c_data, ptr_i64, ""), &idx64, 1, ""), "");
					LLVMValueRef u = emit_encode_f64_order_u64(b, lc, raw64);
					emit_pack_scalar_be_words(b, lc, words, 1, vpos, 8, B, asc, u);
					break;
				}
				case YAAP_TDC_COL_INT128:
				{
					LLVMValueRef off16 = LLVMBuildShl(b, idx64, LLVMConstInt(i64, 4, 0), "");
					LLVMValueRef p64 = LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, c_data, &off16, 1, ""), ptr_i64, "");
					LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
					LLVMValueRef hi = LLVMBuildXor(
						b, LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, p64, &c1, 1, ""), ""),
						LLVMConstInt(i64, 0x8000000000000000ULL, 0), "");
					emit_pack_scalar_be_words(b, lc, words, 1, vpos, 8, B, asc, hi);
					break;
				}
				case YAAP_TDC_COL_STRING_REF:
				default:
				{
					LLVMValueRef off16 = LLVMBuildShl(b, idx64, LLVMConstInt(i64, 4, 0), "");
					LLVMValueRef sv_i8 = LLVMBuildGEP2(b, i8, c_data, &off16, 1, "");
					LLVMValueRef sv64 = LLVMBuildBitCast(b, sv_i8, ptr_i64, "");
					LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
					LLVMValueRef sw0 = LLVMBuildLoad2(b, i64, sv64, "");
					LLVMValueRef sw1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, sv64, &c1, 1, ""), "");
					LLVMValueRef slen = LLVMBuildTrunc(b, sw0, i32, "");
					LLVMValueRef off4 = LLVMConstInt(i64, 4, 0);
					LLVMValueRef inl_p = LLVMBuildGEP2(b, i8, sv_i8, &off4, 1, "");
					LLVMValueRef ext_p = LLVMBuildIntToPtr(b, sw1, ptr_i8, "");
					LLVMValueRef cptr = LLVMBuildSelect(
						b, LLVMBuildICmp(b, LLVMIntULE, slen, LLVMConstInt(i32, 12, 0), ""), inl_p, ext_p, "");
					emit_encode_string_into_buf(
						b, lc, mod, fn, tag_base + 100u + k, str_buf_i8p, vpos, B, asc,
						(kp.col_flags & YAAP_TDC_COL_FLAG_TRIM_SPACES) != 0, cptr, slen);
					break;
				}
			}

			LLVMBasicBlockRef bb_enc_end = LLVMGetInsertBlock(b);
			LLVMBuildBr(b, bb_after_val);

			LLVMPositionBuilderAtEnd(b, bb_after_val);
			if (check_nulls)
			{
				LLVMValueRef wphi = LLVMBuildPhi(b, i64, "");
				LLVMValueRef wvs[2] = {w0_before, words[0]};
				LLVMBasicBlockRef wbs[2] = {bb_pre_val, bb_enc_end};
				LLVMAddIncoming(wphi, wvs, wbs, 2);
				words[0] = wphi;
			}
		}

		LLVMValueRef final_w0 = words[0];
		if (has_str_key)
		{
			LLVMValueRef raw_s = LLVMBuildLoad2(b, i64, str_buf_u64p, "");
			LLVMValueRef be_s = LLVMBuildCall2(b, bswap_ty, fn_bswap64, &raw_s, 1, "");
			final_w0 = LLVMBuildOr(b, final_w0, be_s, "");
		}

		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULE, final_w0, v_bound_w0, ""), bb_keep, bb_latch);

		LLVMPositionBuilderAtEnd(b, bb_keep);
		{
			LLVMValueRef cnt = LLVMBuildLoad2(b, i32, out_cnt_p, "");
			LLVMValueRef cnt64 = LLVMBuildZExt(b, cnt, i64, "");
			LLVMBuildStore(b, LLVMBuildTrunc(b, v_phys32, i16, ""),
						   LLVMBuildGEP2(b, i16, v_out_rows, &cnt64, 1, ""));
			LLVMBuildStore(b, final_w0, LLVMBuildGEP2(b, i64, v_out_w0, &cnt64, 1, ""));
			LLVMBuildStore(b, LLVMBuildAdd(b, cnt, LLVMConstInt(i32, 1, 0), ""), out_cnt_p);
			LLVMBuildBr(b, bb_latch);
		}

		LLVMPositionBuilderAtEnd(b, bb_latch);
		LLVMValueRef v_next = LLVMBuildAdd(b, v_i, LLVMConstInt(i32, 1, 0), "");
		LLVMBuildBr(b, bb_cond);
		{
			LLVMValueRef ivs[2] = {LLVMConstInt(i32, 0, 0), v_next};
			LLVMBasicBlockRef ibs[2] = {bb_pre, bb_latch};
			LLVMAddIncoming(v_i, ivs, ibs, 2);
		}
		return bb_pre;
	};

	LLVMBasicBlockRef bb_fast = emit_loop(/*fast_dense=*/true, "tf", 9000u);
	LLVMBasicBlockRef bb_gen = emit_loop(/*fast_dense=*/false, "tg", 9400u);

	LLVMPositionBuilderAtEnd(b, bb_setup);
	LLVMBuildCondBr(b, v_all_fast, bb_fast, bb_gen);

	LLVMPositionBuilderAtEnd(b, bb_exit);
	LLVMBuildRet(b, LLVMBuildLoad2(b, i32, out_cnt_p, ""));

	LLVMDisposeBuilder(b);
	return fn;
}

static LLVMValueRef
build_prefix_encode_rows_fn(LLVMModuleRef mod,
							const YaapPrefixSortJitRequest *req,
							const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef void_ty = LLVMVoidTypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);

	/* void fn(rows_base, heap_base, indices, count, out_entries) */
	LLVMTypeRef pt[5] = {ptr_i8, ptr_i8, ptr_i32, i32, ptr_i8};
	LLVMTypeRef fn_sig = LLVMFunctionType(void_ty, pt, 5, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);
	l_param_add_enum_attr(fn, 0, "noalias", 7);
	l_param_add_enum_attr(fn, 4, "noalias", 7);

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMPositionBuilderAtEnd(b, bb_entry);

	const uint8_t n_words = req->n_words;
	if (req->emit_prefix_encode == 0 || n_words < 1u || n_words > 3u || req->row_width == 0)
	{
		LLVMBuildRetVoid(b);
		LLVMDisposeBuilder(b);
		return fn;
	}

	LLVMValueRef v_rows_base = LLVMGetParam(fn, 0);
	LLVMValueRef v_heap_base = LLVMGetParam(fn, 1);
	LLVMValueRef v_indices = LLVMGetParam(fn, 2);
	LLVMValueRef v_count32 = LLVMGetParam(fn, 3);
	LLVMValueRef v_out_entries = LLVMGetParam(fn, 4);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};

	const uint8_t max_bytes = static_cast<uint8_t>(n_words * 8u);
	bool has_str_key = false;
	for (uint16_t k = 0; k < req->num_prefix_keys; ++k)
	{
		const YaapPrefixKeyABI &kp = req->prefix_keys[k];
		const uint8_t vpos = static_cast<uint8_t>(kp.prefix_offset + (kp.has_null ? 1u : 0u));
		if (kp.prefix_offset < max_bytes && vpos < max_bytes && kp.value_bytes > 0 &&
			kp.col_kind == YAAP_TDC_COL_STRING_REF)
		{
			has_str_key = true;
		}
	}

	LLVMValueRef str_buf_arr = has_str_key
		? LLVMBuildAlloca(b, LLVMArrayType(i64, n_words), "row_str_buf")
		: nullptr;
	if (str_buf_arr != nullptr)
		LLVMSetAlignment(str_buf_arr, 8);
	LLVMValueRef str_buf_u64p = has_str_key ? LLVMBuildBitCast(b, str_buf_arr, ptr_i64, "") : nullptr;
	LLVMValueRef str_buf_i8p = has_str_key ? LLVMBuildBitCast(b, str_buf_arr, ptr_i8, "") : nullptr;

	LLVMTypeRef bswap_ty = LLVMFunctionType(i64, &i64, 1, 0);
	LLVMValueRef fn_bswap64 = nullptr;
	if (has_str_key)
	{
		fn_bswap64 = LLVMGetNamedFunction(mod, "llvm.bswap.i64");
		if (fn_bswap64 == nullptr)
			fn_bswap64 = LLVMAddFunction(mod, "llvm.bswap.i64", bswap_ty);
	}

	LLVMTypeRef pf_pt[4] = {ptr_i8, i32, i32, i32};
	LLVMTypeRef pf_ty = LLVMFunctionType(void_ty, pf_pt, 4, 0);
	LLVMValueRef fn_prefetch = LLVMGetNamedFunction(mod, "llvm.prefetch.p0");
	if (fn_prefetch == nullptr)
		fn_prefetch = LLVMAddFunction(mod, "llvm.prefetch.p0", pf_ty);

	LLVMBasicBlockRef bb_setup = LLVMAppendBasicBlockInContext(lc, fn, "setup");
	LLVMBasicBlockRef bb_cond = LLVMAppendBasicBlockInContext(lc, fn, "loop.cond");
	LLVMBasicBlockRef bb_body = LLVMAppendBasicBlockInContext(lc, fn, "loop.body");
	LLVMBasicBlockRef bb_pf_chk = LLVMAppendBasicBlockInContext(lc, fn, "loop.pf");
	LLVMBasicBlockRef bb_pf_idx = LLVMAppendBasicBlockInContext(lc, fn, "loop.pf_idx");
	LLVMBasicBlockRef bb_pf_do = LLVMAppendBasicBlockInContext(lc, fn, "loop.pf_do");
	LLVMBasicBlockRef bb_idx_ld = LLVMAppendBasicBlockInContext(lc, fn, "loop.idx_ld");
	LLVMBasicBlockRef bb_idx_ok = LLVMAppendBasicBlockInContext(lc, fn, "loop.idx_ok");
	LLVMBasicBlockRef bb_row = LLVMAppendBasicBlockInContext(lc, fn, "loop.row");
	LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(lc, fn, "exit");

	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, v_count32, LLVMConstInt(i32, 0, 0), ""),
					bb_exit, bb_setup);

	LLVMPositionBuilderAtEnd(b, bb_setup);
	LLVMValueRef v_has_idx = LLVMBuildICmp(b, LLVMIntNE, v_indices, LLVMConstPointerNull(ptr_i32), "has_idx");
	LLVMValueRef v_row_w64 = LLVMConstInt(i64, req->row_width, 0);
	LLVMValueRef v_entry_w64 = LLVMConstInt(i64, static_cast<uint64_t>(n_words + 1u) * 8ULL, 0);
	LLVMBuildBr(b, bb_cond);

	LLVMPositionBuilderAtEnd(b, bb_cond);
	LLVMValueRef v_i = LLVMBuildPhi(b, i32, "i");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_i, v_count32, ""), bb_body, bb_exit);

	LLVMPositionBuilderAtEnd(b, bb_body);
	LLVMBuildCondBr(b, v_has_idx, bb_idx_ld, bb_idx_ok);

	LLVMPositionBuilderAtEnd(b, bb_idx_ld);
	LLVMValueRef v_i64_for_idx = LLVMBuildZExt(b, v_i, i64, "");
	LLVMValueRef v_loaded_idx = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_indices, &v_i64_for_idx, 1, ""), "");
	LLVMBuildBr(b, bb_idx_ok);

	LLVMPositionBuilderAtEnd(b, bb_idx_ok);
	LLVMValueRef v_row_idx32 = LLVMBuildPhi(b, i32, "row_idx32");
	{
		LLVMValueRef rvs[2] = {v_i, v_loaded_idx};
		LLVMBasicBlockRef rbs[2] = {bb_body, bb_idx_ld};
		LLVMAddIncoming(v_row_idx32, rvs, rbs, 2);
	}

	/* Prefetch 16 rows ahead */
	LLVMValueRef v_pf_i = LLVMBuildAdd(b, v_i, LLVMConstInt(i32, 16, 0), "");
	LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, v_pf_i, v_count32, ""), bb_pf_chk, bb_row);

	LLVMPositionBuilderAtEnd(b, bb_pf_chk);
	LLVMBuildCondBr(b, v_has_idx, bb_pf_idx, bb_pf_do);

	LLVMPositionBuilderAtEnd(b, bb_pf_idx);
	LLVMValueRef v_pf_i64 = LLVMBuildZExt(b, v_pf_i, i64, "");
	LLVMValueRef v_pf_loaded = LLVMBuildLoad2(b, i32, LLVMBuildGEP2(b, i32, v_indices, &v_pf_i64, 1, ""), "");
	LLVMBuildBr(b, bb_pf_do);

	LLVMPositionBuilderAtEnd(b, bb_pf_do);
	{
		LLVMValueRef pf_idx = LLVMBuildPhi(b, i32, "");
		LLVMValueRef pvs[2] = {v_pf_i, v_pf_loaded};
		LLVMBasicBlockRef pbs[2] = {bb_pf_chk, bb_pf_idx};
		LLVMAddIncoming(pf_idx, pvs, pbs, 2);
		LLVMValueRef pf_off = LLVMBuildMul(b, LLVMBuildZExt(b, pf_idx, i64, ""), v_row_w64, "");
		LLVMValueRef pf_ptr = LLVMBuildGEP2(b, i8, v_rows_base, &pf_off, 1, "");
		LLVMValueRef pf_args[4] = {
			pf_ptr,
			LLVMConstInt(i32, 0, 0),
			LLVMConstInt(i32, 3, 0),
			LLVMConstInt(i32, 1, 0)
		};
		LLVMBuildCall2(b, pf_ty, fn_prefetch, pf_args, 4, "");
		LLVMBuildBr(b, bb_row);
	}

	LLVMPositionBuilderAtEnd(b, bb_row);
	LLVMValueRef v_row_off = LLVMBuildMul(b, LLVMBuildZExt(b, v_row_idx32, i64, ""), v_row_w64, "");
	LLVMValueRef v_row_ptr = LLVMBuildGEP2(b, i8, v_rows_base, &v_row_off, 1, "row_ptr");

	if (has_str_key)
	{
		for (uint8_t w = 0; w < n_words; ++w)
		{
			LLVMValueRef wi = LLVMConstInt(i64, w, 0);
			LLVMBuildStore(b, LLVMConstInt(i64, 0, 0), LLVMBuildGEP2(b, i64, str_buf_u64p, &wi, 1, ""));
		}
	}

	LLVMValueRef words[3] = {
		LLVMConstInt(i64, 0, 0),
		LLVMConstInt(i64, 0, 0),
		LLVMConstInt(i64, 0, 0)
	};

	/* Coalesce row validity byte loads */
	std::vector<std::pair<uint32_t, LLVMValueRef>> cached_vbytes;
	auto get_row_vbyte = [&](uint32_t byte_off) -> LLVMValueRef {
		for (const auto &kv : cached_vbytes)
		{
			if (kv.first == byte_off)
				return kv.second;
		}
		LLVMValueRef ld = LLVMBuildLoad2(b, i8, gep_byte_const(v_row_ptr, byte_off), "");
		cached_vbytes.emplace_back(byte_off, ld);
		return ld;
	};

	for (uint16_t k = 0; k < req->num_prefix_keys; ++k)
	{
		const YaapPrefixKeyABI &kp = req->prefix_keys[k];
		if (kp.prefix_offset >= max_bytes)
			continue;

		const bool check_null = (req->row_has_validity != 0 && kp.has_null != 0);
		LLVMValueRef is_null_i1 = nullptr;
		if (kp.has_null != 0)
		{
			const uint8_t tag_w = static_cast<uint8_t>(kp.prefix_offset >> 3);
			const uint32_t tag_sh = static_cast<uint32_t>(7u - (kp.prefix_offset & 7u)) * 8u;
			if (check_null)
			{
				const uint32_t vboff = req->row_validity_offset + (kp.null_bit_idx >> 3);
				const uint8_t vbmask = static_cast<uint8_t>(1u << (kp.null_bit_idx & 7u));
				LLVMValueRef vb = get_row_vbyte(vboff);
				is_null_i1 = LLVMBuildICmp(
					b, LLVMIntNE,
					LLVMBuildAnd(b, vb, LLVMConstInt(i8, vbmask, 0), ""),
					LLVMConstInt(i8, 0, 0), "");
				const uint64_t nl_tag = kp.nulls_first ? 0ULL : 1ULL;
				const uint64_t nn_tag = kp.nulls_first ? 1ULL : 0ULL;
				LLVMValueRef tag_u64 = LLVMBuildSelect(
					b, is_null_i1,
					LLVMConstInt(i64, nl_tag << tag_sh, 0),
					LLVMConstInt(i64, nn_tag << tag_sh, 0), "");
				words[tag_w] = LLVMBuildOr(b, words[tag_w], tag_u64, "");
			}
			else if (kp.nulls_first != 0)
			{
				words[tag_w] = LLVMBuildOr(b, words[tag_w], LLVMConstInt(i64, 1ULL << tag_sh, 0), "");
			}
		}

		const uint8_t vpos = static_cast<uint8_t>(kp.prefix_offset + (kp.has_null ? 1u : 0u));
		if (vpos >= max_bytes || kp.value_bytes == 0)
			continue;
		const uint8_t B = std::min<uint8_t>(kp.value_bytes, static_cast<uint8_t>(max_bytes - vpos));

		LLVMBasicBlockRef bb_pre_val = LLVMGetInsertBlock(b);
		LLVMBasicBlockRef bb_enc_val = l_bb_append_v(fn, "pe.k%u.ev", k);
		LLVMBasicBlockRef bb_after_val = l_bb_append_v(fn, "pe.k%u.av", k);
		LLVMValueRef w_before[3] = {words[0], words[1], words[2]};

		if (check_null)
			LLVMBuildCondBr(b, is_null_i1, bb_after_val, bb_enc_val);
		else
			LLVMBuildBr(b, bb_enc_val);

		LLVMPositionBuilderAtEnd(b, bb_enc_val);
		LLVMValueRef col_p = gep_byte_const(v_row_ptr, kp.row_offset);
		const bool asc = (kp.asc != 0);

		switch (static_cast<YaapTdcColKind>(kp.col_kind))
		{
			case YAAP_TDC_COL_UINT8:
			{
				LLVMValueRef u = LLVMBuildZExt(b, LLVMBuildLoad2(b, i8, col_p, ""), i64, "");
				emit_pack_scalar_be_words(b, lc, words, n_words, vpos, 1, B, asc, u);
				break;
			}
			case YAAP_TDC_COL_INT16:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, col_p, ptr_i16, ""), "");
				LLVMSetAlignment(ld, 1);
				LLVMValueRef u = LLVMBuildXor(b, LLVMBuildZExt(b, ld, i64, ""), LLVMConstInt(i64, 0x8000ULL, 0), "");
				emit_pack_scalar_be_words(b, lc, words, n_words, vpos, 2, B, asc, u);
				break;
			}
			case YAAP_TDC_COL_INT32:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, col_p, ptr_i32, ""), "");
				LLVMSetAlignment(ld, 1);
				LLVMValueRef u = LLVMBuildXor(b, LLVMBuildZExt(b, ld, i64, ""), LLVMConstInt(i64, 0x80000000ULL, 0), "");
				emit_pack_scalar_be_words(b, lc, words, n_words, vpos, 4, B, asc, u);
				break;
			}
			case YAAP_TDC_COL_UINT32:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, col_p, ptr_i32, ""), "");
				LLVMSetAlignment(ld, 1);
				LLVMValueRef u = LLVMBuildZExt(b, ld, i64, "");
				emit_pack_scalar_be_words(b, lc, words, n_words, vpos, 4, B, asc, u);
				break;
			}
			case YAAP_TDC_COL_INT64:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, col_p, ptr_i64, ""), "");
				LLVMSetAlignment(ld, 1);
				LLVMValueRef u = LLVMBuildXor(b, ld, LLVMConstInt(i64, 0x8000000000000000ULL, 0), "");
				emit_pack_scalar_be_words(b, lc, words, n_words, vpos, 8, B, asc, u);
				break;
			}
			case YAAP_TDC_COL_FLOAT32:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, col_p, ptr_i32, ""), "");
				LLVMSetAlignment(ld, 1);
				LLVMValueRef u = LLVMBuildZExt(b, emit_encode_f32_order_u32(b, lc, ld), i64, "");
				emit_pack_scalar_be_words(b, lc, words, n_words, vpos, 4, B, asc, u);
				break;
			}
			case YAAP_TDC_COL_FLOAT64:
			{
				LLVMValueRef ld = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, col_p, ptr_i64, ""), "");
				LLVMSetAlignment(ld, 1);
				LLVMValueRef u = emit_encode_f64_order_u64(b, lc, ld);
				emit_pack_scalar_be_words(b, lc, words, n_words, vpos, 8, B, asc, u);
				break;
			}
			case YAAP_TDC_COL_INT128:
			{
				LLVMValueRef p64 = LLVMBuildBitCast(b, col_p, ptr_i64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				LLVMValueRef lo = LLVMBuildLoad2(b, i64, p64, "");
				LLVMSetAlignment(lo, 1);
				LLVMValueRef hi_raw = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, p64, &c1, 1, ""), "");
				LLVMSetAlignment(hi_raw, 1);
				LLVMValueRef hi = LLVMBuildXor(b, hi_raw, LLVMConstInt(i64, 0x8000000000000000ULL, 0), "");
				const uint8_t b_hi = std::min<uint8_t>(B, 8u);
				emit_pack_scalar_be_words(b, lc, words, n_words, vpos, 8, b_hi, asc, hi);
				if (B > 8u && static_cast<uint8_t>(vpos + 8u) < max_bytes)
				{
					const uint8_t b_lo = std::min<uint8_t>(static_cast<uint8_t>(B - 8u), 8u);
					emit_pack_scalar_be_words(b, lc, words, n_words, static_cast<uint8_t>(vpos + 8u), 8, b_lo, asc, lo);
				}
				break;
			}
			case YAAP_TDC_COL_STRING_REF:
			default:
			{
				LLVMValueRef p64 = LLVMBuildBitCast(b, col_p, ptr_i64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				LLVMValueRef rw0 = LLVMBuildLoad2(b, i64, p64, "");
				LLVMSetAlignment(rw0, 1);
				LLVMValueRef rw1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, p64, &c1, 1, ""), "");
				LLVMSetAlignment(rw1, 1);
				LLVMValueRef slen = LLVMBuildTrunc(b, rw0, i32, "");
				LLVMValueRef off4 = LLVMConstInt(i64, 4, 0);
				LLVMValueRef inl_p = LLVMBuildGEP2(b, i8, col_p, &off4, 1, "");
				LLVMValueRef hoff64 = LLVMBuildZExt(b, LLVMBuildTrunc(b, rw1, i32, ""), i64, "");
				LLVMValueRef ext_raw = LLVMBuildGEP2(b, i8, v_heap_base, &hoff64, 1, "");
				LLVMValueRef ext_p = LLVMBuildSelect(
					b, LLVMBuildICmp(b, LLVMIntEQ, v_heap_base, LLVMConstPointerNull(ptr_i8), ""),
					LLVMConstPointerNull(ptr_i8), ext_raw, "");
				LLVMValueRef cptr = LLVMBuildSelect(
					b, LLVMBuildICmp(b, LLVMIntULE, slen, LLVMConstInt(i32, 12, 0), ""), inl_p, ext_p, "");
				emit_encode_string_into_buf(
					b, lc, mod, fn, 10000u + k, str_buf_i8p, vpos, B, asc,
					(kp.col_flags & YAAP_TDC_COL_FLAG_TRIM_SPACES) != 0, cptr, slen);
				break;
			}
		}

		LLVMBasicBlockRef bb_enc_end = LLVMGetInsertBlock(b);
		LLVMBuildBr(b, bb_after_val);

		LLVMPositionBuilderAtEnd(b, bb_after_val);
		if (check_null)
		{
			for (uint8_t w = 0; w < n_words; ++w)
			{
				LLVMValueRef wphi = LLVMBuildPhi(b, i64, "");
				LLVMValueRef wvs[2] = {w_before[w], words[w]};
				LLVMBasicBlockRef wbs[2] = {bb_pre_val, bb_enc_end};
				LLVMAddIncoming(wphi, wvs, wbs, 2);
				words[w] = wphi;
			}
		}
	}

	if (has_str_key)
	{
		for (uint8_t w = 0; w < n_words; ++w)
		{
			LLVMValueRef wi = LLVMConstInt(i64, w, 0);
			LLVMValueRef raw_s = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, str_buf_u64p, &wi, 1, ""), "");
			LLVMValueRef be_s = LLVMBuildCall2(b, bswap_ty, fn_bswap64, &raw_s, 1, "");
			words[w] = LLVMBuildOr(b, words[w], be_s, "");
		}
	}

	LLVMValueRef v_entry_off = LLVMBuildMul(b, LLVMBuildZExt(b, v_i, i64, ""), v_entry_w64, "");
	LLVMValueRef v_entry_i8p = LLVMBuildGEP2(b, i8, v_out_entries, &v_entry_off, 1, "");
	LLVMValueRef v_entry_u64p = LLVMBuildBitCast(b, v_entry_i8p, ptr_i64, "");
	for (uint8_t w = 0; w < n_words; ++w)
	{
		LLVMValueRef wi = LLVMConstInt(i64, w, 0);
		LLVMBuildStore(b, words[w], LLVMBuildGEP2(b, i64, v_entry_u64p, &wi, 1, ""));
	}
	LLVMValueRef v_ref_seg = LLVMBuildBitCast(b, gep_byte_const(v_entry_i8p, n_words * 8u), ptr_i32, "");
	LLVMValueRef v_ref_row = LLVMBuildBitCast(b, gep_byte_const(v_entry_i8p, n_words * 8u + 4u), ptr_i32, "");
	LLVMBuildStore(b, LLVMConstInt(i32, 0, 0), v_ref_seg);
	LLVMBuildStore(b, v_row_idx32, v_ref_row);

	LLVMValueRef v_next = LLVMBuildAdd(b, v_i, LLVMConstInt(i32, 1, 0), "");
	LLVMBasicBlockRef bb_latch_end = LLVMGetInsertBlock(b);
	LLVMBuildBr(b, bb_cond);
	{
		LLVMValueRef ivs[2] = {LLVMConstInt(i32, 0, 0), v_next};
		LLVMBasicBlockRef ibs[2] = {bb_setup, bb_latch_end};
		LLVMAddIncoming(v_i, ivs, ibs, 2);
	}

	LLVMPositionBuilderAtEnd(b, bb_exit);
	LLVMBuildRetVoid(b);

	LLVMDisposeBuilder(b);
	return fn;
}

static LLVMValueRef
build_sort_row_cmp_fn(LLVMModuleRef mod,
					  const YaapPrefixSortJitRequest *req,
					  const char *funcname)
{
	LLVMContextRef lc = LLVMGetModuleContext(mod);
	LLVMBuilderRef b = LLVMCreateBuilderInContext(lc);

	LLVMTypeRef i8 = LLVMInt8TypeInContext(lc);
	LLVMTypeRef i16 = LLVMInt16TypeInContext(lc);
	LLVMTypeRef i32 = LLVMInt32TypeInContext(lc);
	LLVMTypeRef i64 = LLVMInt64TypeInContext(lc);
	LLVMTypeRef ptr_i8 = LLVMPointerType(i8, 0);
	LLVMTypeRef ptr_i16 = LLVMPointerType(i16, 0);
	LLVMTypeRef ptr_i32 = LLVMPointerType(i32, 0);
	LLVMTypeRef ptr_i64 = LLVMPointerType(i64, 0);

	/* int32_t fn(lhs_row, lhs_heap, rhs_row, rhs_heap) */
	LLVMTypeRef pt[4] = {ptr_i8, ptr_i8, ptr_i8, ptr_i8};
	LLVMTypeRef fn_sig = LLVMFunctionType(i32, pt, 4, 0);
	LLVMValueRef fn = LLVMAddFunction(mod, funcname, fn_sig);

	LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(lc, fn, "entry");
	LLVMPositionBuilderAtEnd(b, bb_entry);

	if (req->emit_row_cmp == 0 || req->num_cmp_keys == 0 || req->cmp_keys == nullptr)
	{
		LLVMBuildRet(b, LLVMConstInt(i32, 0, 0));
		LLVMDisposeBuilder(b);
		return fn;
	}

	LLVMValueRef v_lhs_row = LLVMGetParam(fn, 0);
	LLVMValueRef v_lhs_heap = LLVMGetParam(fn, 1);
	LLVMValueRef v_rhs_row = LLVMGetParam(fn, 2);
	LLVMValueRef v_rhs_heap = LLVMGetParam(fn, 3);

	auto gep_byte_const = [&](LLVMValueRef base_i8p, uint32_t byte_off) {
		LLVMValueRef idx = LLVMConstInt(i64, byte_off, 0);
		return LLVMBuildGEP2(b, i8, base_i8p, &idx, 1, "");
	};

	LLVMTypeRef bswap_ty = LLVMFunctionType(i64, &i64, 1, 0);
	LLVMValueRef fn_bswap64 = nullptr;
	for (uint16_t k = 0; k < req->num_cmp_keys; ++k)
	{
		if (req->cmp_keys[k].col_kind == YAAP_TDC_COL_STRING_REF)
		{
			fn_bswap64 = LLVMGetNamedFunction(mod, "llvm.bswap.i64");
			if (fn_bswap64 == nullptr)
				fn_bswap64 = LLVMAddFunction(mod, "llvm.bswap.i64", bswap_ty);
			break;
		}
	}

	auto emit_resolve_tdc_str = [&](LLVMValueRef row_p, LLVMValueRef heap_p, uint32_t row_off,
									bool trim_spaces, uint32_t tag_id,
									LLVMValueRef *out_ptr, LLVMValueRef *out_len) {
		LLVMValueRef col_p = gep_byte_const(row_p, row_off);
		LLVMValueRef p64 = LLVMBuildBitCast(b, col_p, ptr_i64, "");
		LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
		LLVMValueRef w0 = LLVMBuildLoad2(b, i64, p64, "");
		LLVMSetAlignment(w0, 1);
		LLVMValueRef w1 = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, p64, &c1, 1, ""), "");
		LLVMSetAlignment(w1, 1);

		LLVMValueRef raw_len = LLVMBuildTrunc(b, w0, i32, "");
		LLVMValueRef off4 = LLVMConstInt(i64, 4, 0);
		LLVMValueRef inl_p = LLVMBuildGEP2(b, i8, col_p, &off4, 1, "");
		LLVMValueRef hoff64 = LLVMBuildZExt(b, LLVMBuildTrunc(b, w1, i32, ""), i64, "");
		LLVMValueRef ext_raw = LLVMBuildGEP2(b, i8, heap_p, &hoff64, 1, "");
		LLVMValueRef heap_null = LLVMBuildICmp(b, LLVMIntEQ, heap_p, LLVMConstPointerNull(ptr_i8), "");
		LLVMValueRef ext_p = LLVMBuildSelect(b, heap_null, LLVMConstPointerNull(ptr_i8), ext_raw, "");
		LLVMValueRef is_inl = LLVMBuildICmp(b, LLVMIntULE, raw_len, LLVMConstInt(i32, 12, 0), "");
		LLVMValueRef ptr = LLVMBuildSelect(b, is_inl, inl_p, ext_p, "");
		LLVMValueRef safe_len = LLVMBuildSelect(
			b, LLVMBuildICmp(b, LLVMIntEQ, ptr, LLVMConstPointerNull(ptr_i8), ""),
			LLVMConstInt(i32, 0, 0), raw_len, "");

		if (!trim_spaces)
		{
			*out_ptr = ptr;
			*out_len = safe_len;
			return;
		}

		LLVMBasicBlockRef bb_pre = LLVMGetInsertBlock(b);
		LLVMBasicBlockRef bb_cond = l_bb_append_v(fn, "sc.tr%u.c", tag_id);
		LLVMBasicBlockRef bb_chk = l_bb_append_v(fn, "sc.tr%u.k", tag_id);
		LLVMBasicBlockRef bb_end = l_bb_append_v(fn, "sc.tr%u.e", tag_id);
		LLVMBuildBr(b, bb_cond);

		LLVMPositionBuilderAtEnd(b, bb_cond);
		LLVMValueRef cur_len = LLVMBuildPhi(b, i32, "");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntUGT, cur_len, LLVMConstInt(i32, 0, 0), ""),
						bb_chk, bb_end);

		LLVMPositionBuilderAtEnd(b, bb_chk);
		LLVMValueRef prev_len = LLVMBuildSub(b, cur_len, LLVMConstInt(i32, 1, 0), "");
		LLVMValueRef prev64 = LLVMBuildZExt(b, prev_len, i64, "");
		LLVMValueRef ch = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, ptr, &prev64, 1, ""), "");
		LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, ch, LLVMConstInt(i8, 0x20, 0), ""),
						bb_cond, bb_end);
		{
			LLVMValueRef lvs[2] = {safe_len, prev_len};
			LLVMBasicBlockRef lbs[2] = {bb_pre, bb_chk};
			LLVMAddIncoming(cur_len, lvs, lbs, 2);
		}

		LLVMPositionBuilderAtEnd(b, bb_end);
		LLVMValueRef fin_len = LLVMBuildPhi(b, i32, "");
		{
			LLVMValueRef fvs[2] = {cur_len, cur_len};
			LLVMBasicBlockRef fbs[2] = {bb_cond, bb_chk};
			LLVMAddIncoming(fin_len, fvs, fbs, 2);
		}
		*out_ptr = ptr;
		*out_len = fin_len;
	};

	for (uint16_t k = 0; k < req->num_cmp_keys; ++k)
	{
		const YaapSortCmpKeyABI &ck = req->cmp_keys[k];
		LLVMBasicBlockRef bb_next_key = l_bb_append_v(fn, "sc.k%u.nxt", k);
		LLVMValueRef v_less = LLVMConstInt(i32, static_cast<uint64_t>(ck.asc ? -1 : 1), 1);
		LLVMValueRef v_greater = LLVMConstInt(i32, static_cast<uint64_t>(ck.asc ? 1 : -1), 1);

		if (req->row_has_validity != 0 && ck.has_null != 0)
		{
			const uint32_t vboff = req->row_validity_offset + (ck.null_bit_idx >> 3);
			const uint8_t vbmask = static_cast<uint8_t>(1u << (ck.null_bit_idx & 7u));
			LLVMValueRef lb = LLVMBuildLoad2(b, i8, gep_byte_const(v_lhs_row, vboff), "");
			LLVMValueRef rb = LLVMBuildLoad2(b, i8, gep_byte_const(v_rhs_row, vboff), "");
			LLVMValueRef l_null = LLVMBuildICmp(
				b, LLVMIntNE, LLVMBuildAnd(b, lb, LLVMConstInt(i8, vbmask, 0), ""), LLVMConstInt(i8, 0, 0), "");
			LLVMValueRef r_null = LLVMBuildICmp(
				b, LLVMIntNE, LLVMBuildAnd(b, rb, LLVMConstInt(i8, vbmask, 0), ""), LLVMConstInt(i8, 0, 0), "");

			LLVMBasicBlockRef bb_null_diff = l_bb_append_v(fn, "sc.k%u.nd", k);
			LLVMBasicBlockRef bb_null_same = l_bb_append_v(fn, "sc.k%u.ns", k);
			LLVMBasicBlockRef bb_val_cmp = l_bb_append_v(fn, "sc.k%u.vc", k);
			LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntNE, l_null, r_null, ""), bb_null_diff, bb_null_same);

			LLVMPositionBuilderAtEnd(b, bb_null_diff);
			LLVMValueRef l_is_null_ret = LLVMConstInt(i32, static_cast<uint64_t>(ck.nulls_first ? -1 : 1), 1);
			LLVMValueRef r_is_null_ret = LLVMConstInt(i32, static_cast<uint64_t>(ck.nulls_first ? 1 : -1), 1);
			LLVMBuildRet(b, LLVMBuildSelect(b, l_null, l_is_null_ret, r_is_null_ret, ""));

			LLVMPositionBuilderAtEnd(b, bb_null_same);
			LLVMBuildCondBr(b, l_null, bb_next_key, bb_val_cmp);

			LLVMPositionBuilderAtEnd(b, bb_val_cmp);
		}

		LLVMValueRef lp = gep_byte_const(v_lhs_row, ck.row_offset);
		LLVMValueRef rp = gep_byte_const(v_rhs_row, ck.row_offset);
		LLVMBasicBlockRef bb_diff = l_bb_append_v(fn, "sc.k%u.df", k);

		switch (static_cast<YaapTdcColKind>(ck.col_kind))
		{
			case YAAP_TDC_COL_UINT8:
			{
				LLVMValueRef lv = LLVMBuildLoad2(b, i8, lp, "");
				LLVMValueRef rv = LLVMBuildLoad2(b, i8, rp, "");
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lv, rv, ""), bb_next_key, bb_diff);
				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULT, lv, rv, ""), v_less, v_greater, ""));
				break;
			}
			case YAAP_TDC_COL_INT16:
			{
				LLVMValueRef lv = LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, lp, ptr_i16, ""), "");
				LLVMSetAlignment(lv, 1);
				LLVMValueRef rv = LLVMBuildLoad2(b, i16, LLVMBuildBitCast(b, rp, ptr_i16, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lv, rv, ""), bb_next_key, bb_diff);
				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntSLT, lv, rv, ""), v_less, v_greater, ""));
				break;
			}
			case YAAP_TDC_COL_INT32:
			{
				LLVMValueRef lv = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, lp, ptr_i32, ""), "");
				LLVMSetAlignment(lv, 1);
				LLVMValueRef rv = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, rp, ptr_i32, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lv, rv, ""), bb_next_key, bb_diff);
				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntSLT, lv, rv, ""), v_less, v_greater, ""));
				break;
			}
			case YAAP_TDC_COL_UINT32:
			{
				LLVMValueRef lv = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, lp, ptr_i32, ""), "");
				LLVMSetAlignment(lv, 1);
				LLVMValueRef rv = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, rp, ptr_i32, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lv, rv, ""), bb_next_key, bb_diff);
				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULT, lv, rv, ""), v_less, v_greater, ""));
				break;
			}
			case YAAP_TDC_COL_INT64:
			{
				LLVMValueRef lv = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, lp, ptr_i64, ""), "");
				LLVMSetAlignment(lv, 1);
				LLVMValueRef rv = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, rp, ptr_i64, ""), "");
				LLVMSetAlignment(rv, 1);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lv, rv, ""), bb_next_key, bb_diff);
				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntSLT, lv, rv, ""), v_less, v_greater, ""));
				break;
			}
			case YAAP_TDC_COL_FLOAT32:
			{
				LLVMValueRef lraw = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, lp, ptr_i32, ""), "");
				LLVMSetAlignment(lraw, 1);
				LLVMValueRef rraw = LLVMBuildLoad2(b, i32, LLVMBuildBitCast(b, rp, ptr_i32, ""), "");
				LLVMSetAlignment(rraw, 1);
				LLVMValueRef lv = emit_encode_f32_order_u32(b, lc, lraw);
				LLVMValueRef rv = emit_encode_f32_order_u32(b, lc, rraw);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lv, rv, ""), bb_next_key, bb_diff);
				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULT, lv, rv, ""), v_less, v_greater, ""));
				break;
			}
			case YAAP_TDC_COL_FLOAT64:
			{
				LLVMValueRef lraw = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, lp, ptr_i64, ""), "");
				LLVMSetAlignment(lraw, 1);
				LLVMValueRef rraw = LLVMBuildLoad2(b, i64, LLVMBuildBitCast(b, rp, ptr_i64, ""), "");
				LLVMSetAlignment(rraw, 1);
				LLVMValueRef lv = emit_encode_f64_order_u64(b, lc, lraw);
				LLVMValueRef rv = emit_encode_f64_order_u64(b, lc, rraw);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lv, rv, ""), bb_next_key, bb_diff);
				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULT, lv, rv, ""), v_less, v_greater, ""));
				break;
			}
			case YAAP_TDC_COL_INT128:
			{
				LLVMValueRef lp64 = LLVMBuildBitCast(b, lp, ptr_i64, "");
				LLVMValueRef rp64 = LLVMBuildBitCast(b, rp, ptr_i64, "");
				LLVMValueRef c1 = LLVMConstInt(i32, 1, 0);
				LLVMValueRef llo = LLVMBuildLoad2(b, i64, lp64, "");
				LLVMSetAlignment(llo, 1);
				LLVMValueRef lhi = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, lp64, &c1, 1, ""), "");
				LLVMSetAlignment(lhi, 1);
				LLVMValueRef rlo = LLVMBuildLoad2(b, i64, rp64, "");
				LLVMSetAlignment(rlo, 1);
				LLVMValueRef rhi = LLVMBuildLoad2(b, i64, LLVMBuildGEP2(b, i64, rp64, &c1, 1, ""), "");
				LLVMSetAlignment(rhi, 1);

				LLVMBasicBlockRef bb_hi_eq = l_bb_append_v(fn, "sc.k%u.heq", k);
				LLVMBasicBlockRef bb_lo_df = l_bb_append_v(fn, "sc.k%u.ldf", k);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lhi, rhi, ""), bb_hi_eq, bb_diff);

				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntSLT, lhi, rhi, ""), v_less, v_greater, ""));

				LLVMPositionBuilderAtEnd(b, bb_hi_eq);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, llo, rlo, ""), bb_next_key, bb_lo_df);

				LLVMPositionBuilderAtEnd(b, bb_lo_df);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULT, llo, rlo, ""), v_less, v_greater, ""));
				break;
			}
			case YAAP_TDC_COL_STRING_REF:
			default:
			{
				const bool trim = (ck.col_flags & YAAP_TDC_COL_FLAG_TRIM_SPACES) != 0;
				LLVMValueRef lptr = nullptr, llen = nullptr;
				LLVMValueRef rptr = nullptr, rlen = nullptr;
				emit_resolve_tdc_str(v_lhs_row, v_lhs_heap, ck.row_offset, trim, 11000u + k * 2u, &lptr, &llen);
				emit_resolve_tdc_str(v_rhs_row, v_rhs_heap, ck.row_offset, trim, 11001u + k * 2u, &rptr, &rlen);

				LLVMValueRef cmp_len32 = LLVMBuildSelect(
					b, LLVMBuildICmp(b, LLVMIntULT, llen, rlen, ""), llen, rlen, "");
				LLVMValueRef cmp_len64 = LLVMBuildZExt(b, cmp_len32, i64, "");

				LLVMBasicBlockRef bb_w8_pre = LLVMGetInsertBlock(b);
				LLVMBasicBlockRef bb_w8_cond = l_bb_append_v(fn, "sc.k%u.w8c", k);
				LLVMBasicBlockRef bb_w8_body = l_bb_append_v(fn, "sc.k%u.w8b", k);
				LLVMBasicBlockRef bb_w8_diff = l_bb_append_v(fn, "sc.k%u.w8d", k);
				LLVMBasicBlockRef bb_b1_cond = l_bb_append_v(fn, "sc.k%u.b1c", k);
				LLVMBasicBlockRef bb_b1_body = l_bb_append_v(fn, "sc.k%u.b1b", k);
				LLVMBasicBlockRef bb_b1_diff = l_bb_append_v(fn, "sc.k%u.b1d", k);
				LLVMBasicBlockRef bb_len_chk = l_bb_append_v(fn, "sc.k%u.lnk", k);

				LLVMBuildBr(b, bb_w8_cond);

				LLVMPositionBuilderAtEnd(b, bb_w8_cond);
				LLVMValueRef pos8 = LLVMBuildPhi(b, i64, "");
				LLVMValueRef next_pos8 = LLVMBuildAdd(b, pos8, LLVMConstInt(i64, 8, 0), "");
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULE, next_pos8, cmp_len64, ""),
								bb_w8_body, bb_b1_cond);

				LLVMPositionBuilderAtEnd(b, bb_w8_body);
				LLVMValueRef lw_raw = LLVMBuildLoad2(
					b, i64, LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, lptr, &pos8, 1, ""), ptr_i64, ""), "");
				LLVMSetAlignment(lw_raw, 1);
				LLVMValueRef rw_raw = LLVMBuildLoad2(
					b, i64, LLVMBuildBitCast(b, LLVMBuildGEP2(b, i8, rptr, &pos8, 1, ""), ptr_i64, ""), "");
				LLVMSetAlignment(rw_raw, 1);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lw_raw, rw_raw, ""), bb_w8_cond, bb_w8_diff);
				{
					LLVMValueRef p8vs[2] = {LLVMConstInt(i64, 0, 0), next_pos8};
					LLVMBasicBlockRef p8bs[2] = {bb_w8_pre, bb_w8_body};
					LLVMAddIncoming(pos8, p8vs, p8bs, 2);
				}

				LLVMPositionBuilderAtEnd(b, bb_w8_diff);
				LLVMValueRef lw_be = LLVMBuildCall2(b, bswap_ty, fn_bswap64, &lw_raw, 1, "");
				LLVMValueRef rw_be = LLVMBuildCall2(b, bswap_ty, fn_bswap64, &rw_raw, 1, "");
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULT, lw_be, rw_be, ""), v_less, v_greater, ""));

				LLVMPositionBuilderAtEnd(b, bb_b1_cond);
				LLVMValueRef pos1 = LLVMBuildPhi(b, i64, "");
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntULT, pos1, cmp_len64, ""),
								bb_b1_body, bb_len_chk);

				LLVMPositionBuilderAtEnd(b, bb_b1_body);
				LLVMValueRef lb1 = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, lptr, &pos1, 1, ""), "");
				LLVMValueRef rb1 = LLVMBuildLoad2(b, i8, LLVMBuildGEP2(b, i8, rptr, &pos1, 1, ""), "");
				LLVMValueRef next_pos1 = LLVMBuildAdd(b, pos1, LLVMConstInt(i64, 1, 0), "");
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, lb1, rb1, ""), bb_b1_cond, bb_b1_diff);
				{
					LLVMValueRef p1vs[2] = {pos8, next_pos1};
					LLVMBasicBlockRef p1bs[2] = {bb_w8_cond, bb_b1_body};
					LLVMAddIncoming(pos1, p1vs, p1bs, 2);
				}

				LLVMPositionBuilderAtEnd(b, bb_b1_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULT, lb1, rb1, ""), v_less, v_greater, ""));

				LLVMPositionBuilderAtEnd(b, bb_len_chk);
				LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntEQ, llen, rlen, ""), bb_next_key, bb_diff);

				LLVMPositionBuilderAtEnd(b, bb_diff);
				LLVMBuildRet(b, LLVMBuildSelect(b, LLVMBuildICmp(b, LLVMIntULT, llen, rlen, ""), v_less, v_greater, ""));
				break;
			}
		}

		LLVMPositionBuilderAtEnd(b, bb_next_key);
	}

	LLVMBuildRet(b, LLVMConstInt(i32, 0, 0));

	LLVMDisposeBuilder(b);
	return fn;
}

static bool
yaap_llvmjit_compile_prefix_sort_kernel(const YaapPrefixSortJitRequest *req,
										YaapPrefixSortCompileResult *out,
										char *err_buf,
										size_t err_buf_len)
{
	if (req == nullptr || out == nullptr ||
		(req->emit_topn_filter == 0 && req->emit_prefix_encode == 0 && req->emit_row_cmp == 0))
	{
		write_err(err_buf, err_buf_len, "invalid YaapPrefixSortJitRequest");
		return false;
	}
	if (req->abi_version != YAAP_JIT_RUNTIME_ABI_VERSION)
	{
		write_err(err_buf, err_buf_len, "YaapPrefixSortJitRequest ABI version mismatch");
		return false;
	}

	std::memset(out, 0, sizeof(*out));
	const auto t_start = std::chrono::steady_clock::now();

	std::lock_guard<std::mutex> lock(g_engine_mu);
	std::string llvm_err;
	uint64_t init_ns = 0;
	if (!ensure_singleton_engine_locked(&init_ns, &llvm_err))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const bool use_obj_cache = (g_obj_cache_cbs.lookup != nullptr);
	const uint64_t key_hash = use_obj_cache ? yaap_jit_hash_prefix_sort_request(req) : 0ULL;
	char topn_name[128];
	char enc_name[128];
	char cmp_name[128];
	if (use_obj_cache)
	{
		std::snprintf(topn_name, sizeof(topn_name), "yaap_ps_%016llx_t",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(enc_name, sizeof(enc_name), "yaap_ps_%016llx_e",
					  static_cast<unsigned long long>(key_hash));
		std::snprintf(cmp_name, sizeof(cmp_name), "yaap_ps_%016llx_c",
					  static_cast<unsigned long long>(key_hash));
		uint64_t t_addr = 0, e_addr = 0, c_addr = 0, link_ns = 0;
		YaapOrcModuleHandle *hit_handle = nullptr;
		int hit = try_load_from_obj_cache_locked(
			key_hash, YAAP_JIT_OBJ_PREFIX_SORT,
			topn_name, &t_addr, enc_name, &e_addr,
			&hit_handle, &link_ns, &llvm_err,
			cmp_name, &c_addr);
		if (hit == 1)
		{
			const auto t_end = std::chrono::steady_clock::now();
			out->context = hit_handle;
			out->topn_filter_encode_fn = req->emit_topn_filter
				? reinterpret_cast<YaapCompiledTopNFilterEncodeFn>(static_cast<uintptr_t>(t_addr))
				: nullptr;
			out->prefix_encode_rows_fn = req->emit_prefix_encode
				? reinterpret_cast<YaapCompiledPrefixEncodeRowsFn>(static_cast<uintptr_t>(e_addr))
				: nullptr;
			out->sort_row_cmp_fn = req->emit_row_cmp
				? reinterpret_cast<YaapCompiledSortRowCmpFn>(static_cast<uintptr_t>(c_addr))
				: nullptr;
			out->compile_ns = static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
			out->engine_init_ns = init_ns;
			out->codegen_link_ns = link_ns;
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
		std::snprintf(topn_name, sizeof(topn_name), "pg_yaap_ps_topn_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(enc_name, sizeof(enc_name), "pg_yaap_ps_enc_%llu",
					  static_cast<unsigned long long>(serial));
		std::snprintf(cmp_name, sizeof(cmp_name), "pg_yaap_ps_cmp_%llu",
					  static_cast<unsigned long long>(serial));
	}

	const auto t_ir_start = std::chrono::steady_clock::now();
	LLVMOrcThreadSafeContextRef tsc = nullptr;
	LLVMContextRef lc = nullptr;
	if (!allocate_thread_safe_llvm_context(&tsc, &lc))
	{
		abort_obj_cache_compile_if_active(key_hash, use_obj_cache ? YAAP_JIT_OBJ_PREFIX_SORT : 0u);
		write_err(err_buf, err_buf_len, "failed to allocate Orc ThreadSafeContext");
		return false;
	}

	LLVMModuleRef mod = LLVMModuleCreateWithNameInContext("pg_yaap_prefix_sort_jit", lc);
	LLVMSetTarget(mod, LLVMOrcLLJITGetTripleString(g_engine.lljit));
	LLVMSetDataLayout(mod, LLVMOrcLLJITGetDataLayoutStr(g_engine.lljit));

	if (build_topn_filter_encode_fn(mod, req, topn_name) == nullptr ||
		build_prefix_encode_rows_fn(mod, req, enc_name) == nullptr ||
		build_sort_row_cmp_fn(mod, req, cmp_name) == nullptr)
	{
		LLVMDisposeModule(mod);
		LLVMOrcDisposeThreadSafeContext(tsc);
		abort_obj_cache_compile_if_active(key_hash, use_obj_cache ? YAAP_JIT_OBJ_PREFIX_SORT : 0u);
		write_err(err_buf, err_buf_len, "failed to build prefix sort JIT IR");
		return false;
	}

	const auto t_ir_end = std::chrono::steady_clock::now();
	const uint64_t ir_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_ir_end - t_ir_start).count());

	uint64_t t_addr = 0, e_addr = 0, c_addr = 0;
	uint64_t opt_ns = 0, codegen_ns = 0;
	YaapOrcModuleHandle *handle = nullptr;

	if (!optimize_and_link_module_locked(mod, tsc, req->opt_tier,
										 topn_name, &t_addr,
										 enc_name, &e_addr,
										 &handle, &opt_ns, &codegen_ns, &llvm_err,
										 key_hash, use_obj_cache ? YAAP_JIT_OBJ_PREFIX_SORT : 0u,
										 cmp_name, &c_addr))
	{
		write_err(err_buf, err_buf_len, llvm_err.c_str());
		return false;
	}

	const auto t_end = std::chrono::steady_clock::now();
	out->context = handle;
	out->topn_filter_encode_fn = req->emit_topn_filter
		? reinterpret_cast<YaapCompiledTopNFilterEncodeFn>(static_cast<uintptr_t>(t_addr))
		: nullptr;
	out->prefix_encode_rows_fn = req->emit_prefix_encode
		? reinterpret_cast<YaapCompiledPrefixEncodeRowsFn>(static_cast<uintptr_t>(e_addr))
		: nullptr;
	out->sort_row_cmp_fn = req->emit_row_cmp
		? reinterpret_cast<YaapCompiledSortRowCmpFn>(static_cast<uintptr_t>(c_addr))
		: nullptr;
	out->compile_ns = static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
	out->engine_init_ns = init_ns;
	out->ir_build_ns = ir_ns;
	out->opt_pass_ns = opt_ns;
	out->codegen_link_ns = codegen_ns;
	return true;
}
