/*
 * Comprehensive Unit & Benchmark Suite for pg_yaap Phases 1, 2, 3, and 4:
 *   - Phase 1: PG-free ExprProgram lowering + Fused Filter -> Projection PIC JIT
 *   - Phase 2: TupleDataLayout-specialized unrolled Aggregation JIT (192-bit Decimal + Int64)
 *   - Phase 3: Composite-Key (INT32, INT64, INT16) + Residual-Predicate Hash Join Probe JIT
 *   - Phase 4: Adaptive tiering, compile latency breakdown, and ResourceTracker eviction
 */

#include "expression/expr_executor.hpp"
#include "functions/kernels/agg_state_kernels.hpp"
#include "jit/expr_jit_lowering.hpp"
#include "jit/yaap_jit_abi.h"
#include "jit/yaap_jit_abi_bridge.hpp"
#include "vector/string_view.hpp"
#include "vector/yaap_jit_provider.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

using namespace yaap::core;
using namespace yaap::core::jit;

namespace {

static uint64_t
NowNs() noexcept
{
	return static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now().time_since_epoch())
			.count());
}

static void
Check(bool cond, const char *msg)
{
	if (!cond)
	{
		std::fprintf(stderr, "FAIL: %s\n", msg);
		std::exit(1);
	}
}

/* Reference Mix64 + HashStart + HashCombine matching tuple_data_ops_hash_cmp.cpp 1:1 */
static inline uint64_t
RefMix64(uint64_t v) noexcept
{
	v ^= v >> 30;
	v *= 0xbf58476d1ce4e5b9ULL;
	v ^= v >> 27;
	v *= 0x94d049bb133111ebULL;
	v ^= v >> 31;
	return v;
}

static inline uint64_t
RefHashCombine(uint64_t h, uint64_t val, uint16_t col_idx) noexcept
{
	const uint64_t lane = val + (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(col_idx + 1u));
	return RefMix64(h ^ RefMix64(lane));
}

/* ============================================================================
 * Phase 1: ExprProgram Lowering + Fused Filter -> Projection Test & Benchmark
 * ============================================================================ */
static void
RunPhase1TestAndBench(const YaapJitProviderVTable &vt, bool bench_mode)
{
	/* Build a real yaap::core::ExprProgram pair (TPC-H Q6-like):
	 *   Filter: col0 (DATE32/INT32) >= 100 AND col0 < 500 AND col1 (DEC64 s=2) >= 5 AND col1 <= 7
	 *   Proj:   col3 (DEC64 s=2) = col2 (DEC64 s=2) * col1 (DEC64 s=2) / 100
	 */
	ExprProgram flt_prog;
	const LogicalType t_i32 = LogicalType::Integer();
	const LogicalType t_dec2 = LogicalType::Decimal(15, 2);
	const LogicalType t_bool = LogicalType::Boolean();

	auto add_native = [&](ExprProgram &prog, NativeKernelId id, LogicalType ret) -> uint16_t {
		BoundFunction bf;
		bf.provider = FunctionProviderKind::NATIVE;
		bf.native_kernel_id = id;
		bf.kernel_hash = static_cast<uint64_t>(id) + 1u;
		bf.signature.return_type = ret;
		return prog.AddFuncBinding(bf);
	};

	const uint16_t fn_cmp_i32 = add_native(flt_prog, NativeKernelId::kCmpI32, t_bool);
	const uint16_t fn_cmp_dec = add_native(flt_prog, NativeKernelId::kCmpDec, t_bool);
	const uint16_t fn_and = add_native(flt_prog, NativeKernelId::kBoolAnd, t_bool);

	/* Scratch slots */
	const uint16_t S0 = kExprScratchSlotBase + 0;
	const uint16_t S1 = kExprScratchSlotBase + 1;
	const uint16_t S2 = kExprScratchSlotBase + 2;
	const uint16_t S3 = kExprScratchSlotBase + 3;
	const uint16_t S4 = kExprScratchSlotBase + 4;
	const uint16_t S5 = kExprScratchSlotBase + 5;
	const uint16_t S6 = kExprScratchSlotBase + 6;
	const uint16_t S7 = kExprScratchSlotBase + 7;
	const uint16_t S8 = kExprScratchSlotBase + 8;
	const uint16_t S9 = kExprScratchSlotBase + 9;
	const uint16_t S10 = kExprScratchSlotBase + 10;

	/* Filter steps */
	{
		SerializedExprStep st{};
		st.kind = StepKind::CONST_INT32; st.imm_u64 = 100; st.out = MakeStepOperand(S0, t_i32);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp_i32; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i32); st.inline_args[1] = MakeStepOperand(S0, t_i32);
		st.bind_data = KernelBindData::Cmp(CmpKind::GE); st.out = MakeStepOperand(S1, t_bool);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_INT32; st.imm_u64 = 500; st.out = MakeStepOperand(S2, t_i32);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp_i32; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i32); st.inline_args[1] = MakeStepOperand(S2, t_i32);
		st.bind_data = KernelBindData::Cmp(CmpKind::LT); st.out = MakeStepOperand(S3, t_bool);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_and; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S1, t_bool); st.inline_args[1] = MakeStepOperand(S3, t_bool);
		st.out = MakeStepOperand(S4, t_bool);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 5; st.out = MakeStepOperand(S5, t_dec2);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp_dec; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(1, t_dec2); st.inline_args[1] = MakeStepOperand(S5, t_dec2);
		st.bind_data = KernelBindData::Cmp(CmpKind::GE); st.out = MakeStepOperand(S6, t_bool);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 7; st.out = MakeStepOperand(S7, t_dec2);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp_dec; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(1, t_dec2); st.inline_args[1] = MakeStepOperand(S7, t_dec2);
		st.bind_data = KernelBindData::Cmp(CmpKind::LE); st.out = MakeStepOperand(S8, t_bool);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_and; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S6, t_bool); st.inline_args[1] = MakeStepOperand(S8, t_bool);
		st.out = MakeStepOperand(S9, t_bool);
		flt_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_and; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S4, t_bool); st.inline_args[1] = MakeStepOperand(S9, t_bool);
		st.out = MakeStepOperand(S10, t_bool);
		flt_prog.AppendStep(st);

		flt_prog.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(flt_prog.steps.size()), S10, 0, 0});
	}

	/* Projection program: col3 = col2 * col1 (DEC64 s=2 * s=2 -> s=2, divisor 100) */
	ExprProgram prj_prog;
	const uint16_t fn_mul_dec = add_native(prj_prog, NativeKernelId::kMulDec, t_dec2);
	{
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_mul_dec; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(2, t_dec2); st.inline_args[1] = MakeStepOperand(1, t_dec2);
		st.out = MakeStepOperand(3, t_dec2);
		prj_prog.AppendStep(st);
		prj_prog.exprs.push_back(BoundExprDesc{0, 1, 3, 2, 0});
	}

	LoweredExprJitPlan plan = LowerFusedFilterProjForJit(flt_prog, prj_prog, /*compact_output=*/true);
	Check(plan.eligible && plan.has_filter && plan.uses_decimal, "Phase 1 fused plan must be eligible");
	Check(plan.in_chunk_slots.size() == 3 && plan.out_slots.size() == 1, "Phase 1 slot counts");

	YaapPicMicroProgramRequest req_t0 = plan.MakeRequest(YAAP_JIT_OPT_BASELINE_FAST);
	YaapPicMicroProgramRequest req_t1 = plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
	YaapPicMicroCompileResult res_t0{}, res_t1{};
	char err[256] = {0};
	Check(vt.compile_pic_micro_kernel(&req_t0, &res_t0, err, sizeof(err)), "Phase 1 Tier 0 compile");
	Check(vt.compile_pic_micro_kernel(&req_t1, &res_t1, err, sizeof(err)), "Phase 1 Tier 1 compile");

	/* Prepare 2048-row test chunk */
	constexpr uint16_t N = 2048;
	std::vector<int32_t> col0(N);
	std::vector<int64_t> col1(N), col2(N), out_jit(N, 0), out_ref(N, 0);
	std::vector<uint16_t> sel_jit(N, 0), sel_ref(N, 0);
	for (uint16_t i = 0; i < N; ++i)
	{
		col0[i] = static_cast<int32_t>((i * 7) % 800);
		col1[i] = static_cast<int64_t>(2 + (i % 10));
		col2[i] = static_cast<int64_t>(10000 + i * 37);
	}

	/* Reference 2-pass unfused C++ */
	auto run_ref = [&]() -> uint16_t {
		uint16_t m = 0;
		for (uint16_t i = 0; i < N; ++i)
		{
			if (col0[i] >= 100 && col0[i] < 500 && col1[i] >= 5 && col1[i] <= 7)
				sel_ref[m++] = i;
		}
		for (uint16_t j = 0; j < m; ++j)
		{
			const uint16_t r = sel_ref[j];
			out_ref[j] = static_cast<int64_t>((static_cast<__int128>(col2[r]) * col1[r]) / 100);
		}
		return m;
	};
	const uint16_t ref_cnt = run_ref();

	YaapColumnSliceABI in_slices[3]{};
	in_slices[0].data = reinterpret_cast<uint8_t *>(col0.data());
	in_slices[0].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
	in_slices[1].data = reinterpret_cast<uint8_t *>(col1.data());
	in_slices[1].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
	in_slices[2].data = reinterpret_cast<uint8_t *>(col2.data());
	in_slices[2].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;

	YaapColumnSliceABI out_slices[1]{};
	out_slices[0].data = reinterpret_cast<uint8_t *>(out_jit.data());
	out_slices[0].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;

	YaapJitErrorSlotABI err_slot{};
	YaapJitRuntimeContext jctx{};
	jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
	jctx.error_slot = &err_slot;

	uint16_t jit_cnt = 0;
	Check(res_t1.dense_nonnull_fn(&jctx, in_slices, out_slices, nullptr, sel_jit.data(), N, &jit_cnt) == YAAP_JIT_STATUS_OK,
		  "Phase 1 dense_nonnull_fn status");
	Check(jit_cnt == ref_cnt, "Phase 1 matched row count parity");
	for (uint16_t j = 0; j < ref_cnt; ++j)
	{
		Check(sel_jit[j] == sel_ref[j], "Phase 1 selection row parity");
		Check(out_jit[j] == out_ref[j], "Phase 1 decimal projection parity");
	}

	/* Verify general_fn with NULLs (mark every 5th row of col1 NULL) */
	uint64_t val_words[32];
	std::memset(val_words, 0xFF, sizeof(val_words));
	for (uint16_t i = 0; i < N; i += 5)
		val_words[i >> 6] &= ~(1ULL << (i & 63));
	in_slices[1].validity_words = val_words;
	in_slices[1].flags = YAAP_COL_SLICE_FLAG_FLAT;
	uint16_t gen_cnt = 0;
	Check(res_t1.general_fn(&jctx, in_slices, out_slices, nullptr, sel_jit.data(), N, &gen_cnt) == YAAP_JIT_STATUS_OK,
		  "Phase 1 general_fn NULL status");
	uint16_t expected_gen = 0;
	for (uint16_t i = 0; i < N; ++i)
		if ((i % 5) != 0 && col0[i] >= 100 && col0[i] < 500 && col1[i] >= 5 && col1[i] <= 7)
			++expected_gen;
	Check(gen_cnt == expected_gen, "Phase 1 general_fn NULL filtering parity");
	in_slices[1].validity_words = nullptr;
	in_slices[1].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;

	if (bench_mode)
	{
		constexpr int kChunks = 5000; /* 10.24M rows */
		uint64_t sink = 0;
		const uint64_t t0 = NowNs();
		for (int c = 0; c < kChunks; ++c) { sink += run_ref(); sink += static_cast<uint64_t>(out_ref[0]); }
		const uint64_t ref_ns = NowNs() - t0;

		const uint64_t t1 = NowNs();
		for (int c = 0; c < kChunks; ++c)
		{
			res_t0.dense_nonnull_fn(&jctx, in_slices, out_slices, nullptr, sel_jit.data(), N, &jit_cnt);
			sink += jit_cnt + static_cast<uint64_t>(out_jit[0]);
		}
		const uint64_t jit0_ns = NowNs() - t1;

		const uint64_t t2 = NowNs();
		for (int c = 0; c < kChunks; ++c)
		{
			res_t1.dense_nonnull_fn(&jctx, in_slices, out_slices, nullptr, sel_jit.data(), N, &jit_cnt);
			sink += jit_cnt + static_cast<uint64_t>(out_jit[0]);
		}
		const uint64_t jit1_ns = NowNs() - t2;

		const double rows = static_cast<double>(kChunks) * N;
		std::printf("[Phase 1] Fused Q6 Filter+Proj (%.1fM rows, sink=%llu):\n", rows / 1e6,
					static_cast<unsigned long long>(sink & 0xFFFF));
		std::printf("  Compile: BaselineFast=%.3f ms | LightO1=%.3f ms (ir=%.3f opt=%.3f cg=%.3f)\n",
					res_t0.compile_ns / 1e6, res_t1.compile_ns / 1e6,
					res_t1.ir_build_ns / 1e6, res_t1.opt_pass_ns / 1e6, res_t1.codegen_link_ns / 1e6);
		std::printf("  Exec:    Unfused C++ 2-pass = %.3f ns/row (%.1f Mrows/s)\n",
					ref_ns / rows, rows / (ref_ns / 1e3));
		std::printf("           JIT BaselineFast   = %.3f ns/row (%.1f Mrows/s, %.2fx)\n",
					jit0_ns / rows, rows / (jit0_ns / 1e3), static_cast<double>(ref_ns) / jit0_ns);
		std::printf("           JIT LightO1        = %.3f ns/row (%.1f Mrows/s, %.2fx)\n",
					jit1_ns / rows, rows / (jit1_ns / 1e3), static_cast<double>(ref_ns) / jit1_ns);
	}

	vt.release_context(res_t0.context);
	vt.release_context(res_t1.context);
}

/* ============================================================================
 * Phase 2: TupleDataLayout-Specialized Compiled Aggregation Test & Benchmark
 * ============================================================================ */
static void
RunPhase2TestAndBench(const YaapJitProviderVTable &vt, bool bench_mode)
{
	/* TPC-H Q1-style 8-aggregate layout:
	 *   0: SUM_NUMERIC (off 0, 32B)   col0
	 *   1: SUM_NUMERIC (off 32, 32B)  col1
	 *   2: SUM_NUMERIC (off 64, 32B)  col2
	 *   3: SUM_NUMERIC (off 96, 32B)  col3
	 *   4: AVG_NUMERIC (off 128, 32B) col0
	 *   5: AVG_NUMERIC (off 160, 32B) col1
	 *   6: AVG_NUMERIC (off 192, 32B) col4
	 *   7: COUNT_STAR  (off 224, 8B)  -
	 *   row_width = 232 bytes
	 */
	constexpr uint32_t kRowWidth = 232;
	constexpr uint32_t kNumGroups = 8;
	YaapAggJitDescABI aggs[8] = {
		{YAAP_AGG_JIT_SUM_NUMERIC, YAAP_AGG_IN_INT64, 0, 0},
		{YAAP_AGG_JIT_SUM_NUMERIC, YAAP_AGG_IN_INT64, 1, 32},
		{YAAP_AGG_JIT_SUM_NUMERIC, YAAP_AGG_IN_INT64, 2, 64},
		{YAAP_AGG_JIT_SUM_NUMERIC, YAAP_AGG_IN_INT64, 3, 96},
		{YAAP_AGG_JIT_AVG_NUMERIC, YAAP_AGG_IN_INT64, 0, 128},
		{YAAP_AGG_JIT_AVG_NUMERIC, YAAP_AGG_IN_INT64, 1, 160},
		{YAAP_AGG_JIT_AVG_NUMERIC, YAAP_AGG_IN_INT64, 4, 192},
		{YAAP_AGG_JIT_COUNT_STAR,  YAAP_AGG_IN_INT64, 0, 224}
	};

	YaapAggJitRequest req_t0{YAAP_JIT_RUNTIME_ABI_VERSION, YAAP_JIT_OPT_BASELINE_FAST, {0,0,0}, kRowWidth, 8, 5, aggs};
	YaapAggJitRequest req_t1{YAAP_JIT_RUNTIME_ABI_VERSION, YAAP_JIT_OPT_LIGHT_O1, {0,0,0}, kRowWidth, 8, 5, aggs};
	YaapAggJitCompileResult res_t0{}, res_t1{};
	char err[256] = {0};
	Check(vt.compile_agg_kernel(&req_t0, &res_t0, err, sizeof(err)), "Phase 2 Tier 0 compile");
	Check(vt.compile_agg_kernel(&req_t1, &res_t1, err, sizeof(err)), "Phase 2 Tier 1 compile");

	constexpr uint16_t N = 2048;
	std::vector<int64_t> cols[5];
	for (int c = 0; c < 5; ++c)
	{
		cols[c].resize(N);
		for (uint16_t i = 0; i < N; ++i)
			cols[c][i] = (c == 3 && (i & 1)) ? -(1000000LL + i * 17LL) : (100000LL * (c + 1) + i * 13LL);
	}
	std::vector<uint32_t> canon_idx(N);
	std::vector<uint16_t> row_idx(N);
	for (uint16_t i = 0; i < N; ++i)
	{
		canon_idx[i] = i & (kNumGroups - 1);
		row_idx[i] = i;
	}

	std::vector<uint8_t> tdc_ref(kNumGroups * kRowWidth, 0);
	std::vector<uint8_t> tdc_jit(kNumGroups * kRowWidth, 0);

	/* Reference generic switch(agg.kind) loop */
	auto run_ref = [&](uint8_t *base) {
		for (uint16_t i = 0; i < N; ++i)
		{
			uint8_t *rp = base + static_cast<size_t>(canon_idx[i]) * kRowWidth;
			const uint16_t r = row_idx[i];
			for (int a = 0; a < 8; ++a)
			{
				const auto &ad = aggs[a];
				switch (ad.kind)
				{
					case YAAP_AGG_JIT_SUM_NUMERIC:
					case YAAP_AGG_JIT_AVG_NUMERIC:
						agg_kernels::DecimalSumStateOps::AddFinite(
							rp + ad.state_offset, WideIntFromInt64(cols[ad.src_col_idx][r]), 1);
						break;
					case YAAP_AGG_JIT_COUNT_STAR:
					{
						int64_t cnt = 0;
						std::memcpy(&cnt, rp + ad.state_offset, 8);
						cnt += 1;
						std::memcpy(rp + ad.state_offset, &cnt, 8);
						break;
					}
					default: break;
				}
			}
		}
	};

	YaapColumnSliceABI in_slices[5]{};
	for (int c = 0; c < 5; ++c)
	{
		in_slices[c].data = reinterpret_cast<uint8_t *>(cols[c].data());
		in_slices[c].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
	}
	YaapJitRuntimeContext jctx{};
	jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;

	run_ref(tdc_ref.data());
	Check(res_t1.gather_fn(&jctx, tdc_jit.data(), canon_idx.data(), in_slices, row_idx.data(), N) == YAAP_JIT_STATUS_OK,
		  "Phase 2 gather_fn status");
	Check(std::memcmp(tdc_ref.data(), tdc_jit.data(), tdc_ref.size()) == 0,
		  "Phase 2 bit-exact 192-bit DecimalAccum192 + COUNT_STAR parity");

	if (bench_mode)
	{
		constexpr int kChunks = 2500; /* 5.12M rows × 8 aggs = 41M agg updates */
		std::fill(tdc_ref.begin(), tdc_ref.end(), 0);
		const uint64_t t0 = NowNs();
		for (int c = 0; c < kChunks; ++c) run_ref(tdc_ref.data());
		const uint64_t ref_ns = NowNs() - t0;

		std::fill(tdc_jit.begin(), tdc_jit.end(), 0);
		const uint64_t t1 = NowNs();
		for (int c = 0; c < kChunks; ++c)
			res_t0.gather_fn(&jctx, tdc_jit.data(), canon_idx.data(), in_slices, row_idx.data(), N);
		const uint64_t jit0_ns = NowNs() - t1;
		Check(std::memcmp(tdc_ref.data(), tdc_jit.data(), tdc_ref.size()) == 0, "Phase 2 Tier 0 multi-chunk parity");

		std::fill(tdc_jit.begin(), tdc_jit.end(), 0);
		const uint64_t t2 = NowNs();
		for (int c = 0; c < kChunks; ++c)
			res_t1.gather_fn(&jctx, tdc_jit.data(), canon_idx.data(), in_slices, row_idx.data(), N);
		const uint64_t jit1_ns = NowNs() - t2;
		Check(std::memcmp(tdc_ref.data(), tdc_jit.data(), tdc_ref.size()) == 0, "Phase 2 Tier 1 multi-chunk parity");

		const double rows = static_cast<double>(kChunks) * N;
		std::printf("[Phase 2] TPC-H Q1 8-Aggregate Update (%.1fM rows, 192-bit DecimalAccum192):\n", rows / 1e6);
		std::printf("  Compile: BaselineFast=%.3f ms | LightO1=%.3f ms (ir=%.3f opt=%.3f cg=%.3f)\n",
					res_t0.compile_ns / 1e6, res_t1.compile_ns / 1e6,
					res_t1.ir_build_ns / 1e6, res_t1.opt_pass_ns / 1e6, res_t1.codegen_link_ns / 1e6);
		std::printf("  Exec:    Generic C++ switch  = %.3f ns/row (%.1f Mrows/s)\n",
					ref_ns / rows, rows / (ref_ns / 1e3));
		std::printf("           JIT BaselineFast    = %.3f ns/row (%.1f Mrows/s, %.2fx)\n",
					jit0_ns / rows, rows / (jit0_ns / 1e3), static_cast<double>(ref_ns) / jit0_ns);
		std::printf("           JIT LightO1         = %.3f ns/row (%.1f Mrows/s, %.2fx)\n",
					jit1_ns / rows, rows / (jit1_ns / 1e3), static_cast<double>(ref_ns) / jit1_ns);
	}

	vt.release_context(res_t0.context);
	vt.release_context(res_t1.context);
}

/* ============================================================================
 * Phase 3: Composite-Key + Residual-Predicate Hash Join Probe Test & Benchmark
 * ============================================================================ */
static void
RunPhase3TestAndBench(const YaapJitProviderVTable &vt, bool bench_mode)
{
	/* 3-column mixed composite key: (INT32 @0, INT64 @8, INT16 @16) + residual filter (f64 @24) */
	YaapJoinKeyColABI keys[3] = {
		{YAAP_JOIN_COL_INT32, 0, 0, 0, 0, 0},
		{YAAP_JOIN_COL_INT64, 0, 1, 1, 0, 8},
		{YAAP_JOIN_COL_INT16, 0, 2, 2, 0, 16}
	};
	YaapJoinResidualFilterABI filters[1] = {
		{YAAP_MICRO_CMP_LT, YAAP_JOIN_COL_FLOAT64, 3, 3, 0, 24}
	};

	YaapJoinProbeJitRequest req_t1{};
	req_t1.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
	req_t1.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
	req_t1.build_key_has_validity = 1;
	req_t1.build_row_has_validity = 1;
	req_t1.build_key_validity_offset = 32;
	req_t1.build_row_validity_offset = 32;
	req_t1.num_keys = 3;
	req_t1.num_filters = 1;
	req_t1.num_probe_cols = 4;
	req_t1.keys = keys;
	req_t1.filters = filters;

	YaapJoinProbeJitCompileResult res_t1{};
	char err[256] = {0};
	Check(vt.compile_join_probe_kernel(&req_t1, &res_t1, err, sizeof(err)), "Phase 3 LightO1 compile");

	constexpr uint16_t N = 64;
	std::vector<int32_t> p0(N);
	std::vector<int64_t> p1(N);
	std::vector<int16_t> p2(N);
	std::vector<double>  p3(N);
	std::vector<uint16_t> phys(N);
	for (uint16_t i = 0; i < N; ++i)
	{
		p0[i] = static_cast<int32_t>(1000 - i * 3);
		p1[i] = static_cast<int64_t>(1000000000LL + i * 97);
		p2[i] = static_cast<int16_t>(-50 + i);
		p3[i] = static_cast<double>(i) * 1.5;
		phys[i] = i;
	}

	YaapColumnSliceABI probe_slices[4]{};
	probe_slices[0].data = reinterpret_cast<uint8_t *>(p0.data()); probe_slices[0].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
	probe_slices[1].data = reinterpret_cast<uint8_t *>(p1.data()); probe_slices[1].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
	probe_slices[2].data = reinterpret_cast<uint8_t *>(p2.data()); probe_slices[2].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
	probe_slices[3].data = reinterpret_cast<uint8_t *>(p3.data()); probe_slices[3].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;

	uint64_t jit_hashes[N]{}, ref_hashes[N]{};
	uint8_t jit_valid[N]{};
	res_t1.hash_batch_fn(probe_slices, phys.data(), N, jit_hashes, jit_valid);

	for (uint16_t i = 0; i < N; ++i)
	{
		uint64_t h = 0x9ae16a3b2f90404fULL;
		h = RefHashCombine(h, static_cast<uint64_t>(static_cast<uint32_t>(p0[i])), 0);
		h = RefHashCombine(h, static_cast<uint64_t>(p1[i]), 1);
		h = RefHashCombine(h, static_cast<uint64_t>(static_cast<uint16_t>(p2[i])), 2);
		ref_hashes[i] = RefMix64(h ^ 3ULL);
		Check(jit_valid[i] == 1 && jit_hashes[i] == ref_hashes[i], "Phase 3 bit-exact composite hash parity");
	}

	/* Build candidate row matching row 7 with build_f64 = p3[7] + 1.0 */
	uint8_t build_row[40]{};
	std::memcpy(build_row + 0, &p0[7], 4);
	std::memcpy(build_row + 8, &p1[7], 8);
	std::memcpy(build_row + 16, &p2[7], 2);
	double bf_pass = p3[7] + 1.0;
	double bf_fail = p3[7] - 1.0;
	std::memcpy(build_row + 24, &bf_pass, 8);
	Check(res_t1.match_key_fn(probe_slices, 7, build_row, build_row) == 1u, "Phase 3 match + residual pass");
	Check(res_t1.match_key_fn(probe_slices, 8, build_row, build_row) == 0u, "Phase 3 mismatch key rejected");
	std::memcpy(build_row + 24, &bf_fail, 8);
	Check(res_t1.match_key_fn(probe_slices, 7, build_row, build_row) == 0u, "Phase 3 residual filter rejected");
	std::memcpy(build_row + 24, &bf_pass, 8);
	build_row[32] = 0x04; /* mark key col 2 NULL in build validity bitmap */
	Check(res_t1.match_key_fn(probe_slices, 7, build_row, build_row) == 0u, "Phase 3 build NULL rejected");
	build_row[32] = 0x00;

	if (bench_mode)
	{
		/* True runtime-dynamic generic switch reference (noinline so Clang cannot constant-fold keys[]) */
		struct GenericRefRunner {
			__attribute__((noinline)) static uint64_t Run(
				const YaapColumnSliceABI *slices,
				const uint16_t *phys_arr,
				uint16_t n,
				const YaapJoinKeyColABI *kdesc,
				uint16_t nk,
				const YaapJoinResidualFilterABI *fdesc,
				uint16_t nf,
				const uint8_t *brow,
				uint64_t *out_h)
			{
				uint64_t sum = 0;
				for (uint16_t i = 0; i < n; ++i)
				{
					const uint16_t r = phys_arr[i];
					uint64_t h = 0x9ae16a3b2f90404fULL;
					for (uint16_t k = 0; k < nk; ++k)
					{
						uint64_t v = 0;
						const uint8_t *dp = slices[kdesc[k].probe_col_idx].data;
						switch (kdesc[k].col_kind)
						{
							case YAAP_JOIN_COL_UINT8:  v = dp[r]; break;
							case YAAP_JOIN_COL_INT16:  v = static_cast<uint16_t>(reinterpret_cast<const int16_t *>(dp)[r]); break;
							case YAAP_JOIN_COL_INT32:  v = static_cast<uint32_t>(reinterpret_cast<const int32_t *>(dp)[r]); break;
							case YAAP_JOIN_COL_UINT32: v = reinterpret_cast<const uint32_t *>(dp)[r]; break;
							case YAAP_JOIN_COL_INT64:  v = static_cast<uint64_t>(reinterpret_cast<const int64_t *>(dp)[r]); break;
							default: break;
						}
						h = RefHashCombine(h, v, k);
					}
					out_h[i] = RefMix64(h ^ static_cast<uint64_t>(nk));

					bool ok = true;
					for (uint16_t k = 0; k < nk; ++k)
					{
						const uint8_t *dp = slices[kdesc[k].probe_col_idx].data;
						const uint8_t *bp = brow + kdesc[k].build_key_offset;
						switch (kdesc[k].col_kind)
						{
							case YAAP_JOIN_COL_INT16:
							{
								int16_t bv; std::memcpy(&bv, bp, 2);
								ok = (reinterpret_cast<const int16_t *>(dp)[r] == bv);
								break;
							}
							case YAAP_JOIN_COL_INT32:
							{
								int32_t bv; std::memcpy(&bv, bp, 4);
								ok = (reinterpret_cast<const int32_t *>(dp)[r] == bv);
								break;
							}
							case YAAP_JOIN_COL_INT64:
							{
								int64_t bv; std::memcpy(&bv, bp, 8);
								ok = (reinterpret_cast<const int64_t *>(dp)[r] == bv);
								break;
							}
							default: ok = false; break;
						}
						if (!ok) break;
					}
					if (ok && (brow[32] & 0x07u) != 0)
						ok = false;
					if (ok && nf > 0)
					{
						double bv; std::memcpy(&bv, brow + fdesc[0].build_col_offset, 8);
						double pv = reinterpret_cast<const double *>(slices[fdesc[0].probe_col_idx].data)[r];
						ok = (pv < bv) && ((brow[32] & 0x08u) == 0);
					}
					sum += ok ? 1u : 0u;
				}
				return sum + (out_h[0] & 1u);
			}
		};

		constexpr int kIters = 100000; /* 6.4M probe rows */
		uint64_t sink = 0;
		const uint64_t t0 = NowNs();
		for (int it = 0; it < kIters; ++it)
			sink += GenericRefRunner::Run(probe_slices, phys.data(), N, keys, 3, filters, 1, build_row, ref_hashes);
		const uint64_t ref_ns = NowNs() - t0;

		const uint64_t t1 = NowNs();
		for (int it = 0; it < kIters; ++it)
		{
			res_t1.hash_batch_fn(probe_slices, phys.data(), N, jit_hashes, jit_valid);
			sink += (jit_hashes[0] & 1u);
		}
		const uint64_t jit_hash_ns = NowNs() - t1;

		const uint64_t t2 = NowNs();
		for (int it = 0; it < kIters; ++it)
		{
			for (uint16_t i = 0; i < N; ++i)
				sink += res_t1.match_key_fn(probe_slices, phys[i], build_row, build_row);
		}
		const uint64_t jit_match_ns = NowNs() - t2;

		const uint64_t jit_ns = jit_hash_ns + jit_match_ns;
		const double rows = static_cast<double>(kIters) * N;
		std::printf("[Phase 3] 3-Col Mixed Key (I32,I64,I16) + Residual Filter Probe (%.1fM rows, sink=%llu):\n",
					rows / 1e6, static_cast<unsigned long long>(sink & 0xFFFF));
		std::printf("  Compile: LightO1=%.3f ms (ir=%.3f opt=%.3f cg=%.3f)\n",
					res_t1.compile_ns / 1e6, res_t1.ir_build_ns / 1e6,
					res_t1.opt_pass_ns / 1e6, res_t1.codegen_link_ns / 1e6);
		std::printf("  Exec:    Generic C++ switch  = %.3f ns/row (%.1f Mrows/s)\n",
					ref_ns / rows, rows / (ref_ns / 1e3));
		std::printf("           JIT LightO1 (total) = %.3f ns/row (%.1f Mrows/s, %.2fx) [hash=%.3f + match=%.3f ns/row]\n",
					jit_ns / rows, rows / (jit_ns / 1e3), static_cast<double>(ref_ns) / jit_ns,
					jit_hash_ns / rows, jit_match_ns / rows);
	}

	vt.release_context(res_t1.context);

	/* ---- Phase 3B: Fused 3-Stage Batch Hash Table Probe (0 per-row calls) ---- */
	{
		YaapJoinProbeJitRequest req_fused{};
		req_fused.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req_fused.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req_fused.build_key_has_validity = 1;
		req_fused.build_row_has_validity = 0;
		req_fused.build_key_validity_offset = 24;
		req_fused.num_keys = 3;
		req_fused.num_filters = 0;
		req_fused.num_probe_cols = 3;
		req_fused.keys = keys;
		req_fused.filters = nullptr;

		YaapJoinProbeJitCompileResult res_f{};
		Check(vt.compile_join_probe_kernel(&req_fused, &res_f, err, sizeof(err)), "Phase 3B fused probe compile");
		Check(res_f.probe_batch_fn != nullptr, "Phase 3B probe_batch_fn populated");

		/* Build a real 1024-row resident partitioned hash table (row stride 32 bytes) */
		constexpr uint32_t kBuildRows = 1024;
		constexpr uint32_t kBuckets = 2048;
		constexpr uint32_t kRowStride = 32;
		std::vector<uint8_t> seg_buf(kBuildRows * kRowStride, 0);
		std::vector<uint32_t> heads(kBuckets, UINT32_MAX);
		std::vector<uint32_t> links(kBuildRows, UINT32_MAX);
		std::vector<uint16_t> salts(kBuildRows, 0);
		std::vector<uint64_t> key_refs(kBuildRows, 0);

		for (uint32_t r = 0; r < kBuildRows; ++r)
		{
			/* Put every 4th probe row's exact key into the build table so ~25% match */
			const uint16_t src = static_cast<uint16_t>((r * 4) % N);
			int32_t k0 = (r < 16) ? p0[src] : static_cast<int32_t>(50000 + r);
			int64_t k1 = (r < 16) ? p1[src] : static_cast<int64_t>(9000000000LL + r);
			int16_t k2 = (r < 16) ? p2[src] : static_cast<int16_t>(r & 0x7FFF);
			uint8_t *rp = seg_buf.data() + static_cast<size_t>(r) * kRowStride;
			std::memcpy(rp + 0, &k0, 4);
			std::memcpy(rp + 8, &k1, 8);
			std::memcpy(rp + 16, &k2, 2);
			rp[24] = 0; /* all 3 keys non-null */

			uint64_t h = 0x9ae16a3b2f90404fULL;
			h = RefHashCombine(h, static_cast<uint64_t>(static_cast<uint32_t>(k0)), 0);
			h = RefHashCombine(h, static_cast<uint64_t>(k1), 1);
			h = RefHashCombine(h, static_cast<uint64_t>(static_cast<uint16_t>(k2)), 2);
			h = RefMix64(h ^ 3ULL);
			const uint32_t bkt = static_cast<uint32_t>(h) & (kBuckets - 1u);
			salts[r] = static_cast<uint16_t>(h >> 48);
			links[r] = heads[bkt];
			heads[bkt] = r;
			key_refs[r] = (static_cast<uint64_t>(r * kRowStride) << 32) | 0ULL;
		}
		const uint8_t *seg_bases[1] = {seg_buf.data()};
		const uint32_t bkt_offsets[1] = {0};
		const uint32_t bkt_masks[1] = {kBuckets - 1u};
		YaapJoinHashTableABI ht{};
		ht.bucket_offsets = bkt_offsets;
		ht.bucket_masks = bkt_masks;
		ht.batch_heads = heads.data();
		ht.salts = salts.data();
		ht.links = links.data();
		ht.key_refs_u64 = key_refs.data();
		ht.segment_bases = seg_bases;
		ht.partition_mask = 1ULL;
		ht.partition_shift = 63u;
		ht.partition_mask32 = 0u;
		ht.batch_row_count = kBuildRows;
		ht.segment_count = 1u;

		/* Correctness parity check (full batch + mid-chain suspension at max_matches=5) */
		uint16_t out_p[128]{};
		uint32_t out_b[128]{};
		uint16_t consumed = 0, res_salt = 0;
		uint32_t res_idx = UINT32_MAX;
		int32_t nm = res_f.probe_batch_fn(
			probe_slices, phys.data(), N, &ht, 128,
			out_p, out_b, &consumed, &res_idx, &res_salt);
		Check(nm == 16 && consumed == N && res_idx == UINT32_MAX, "Phase 3B fused probe exact match count");

		uint16_t out_p2[128]{};
		uint32_t out_b2[128]{};
		int32_t nm_part = res_f.probe_batch_fn(
			probe_slices, phys.data(), N, &ht, 5,
			out_p2, out_b2, &consumed, &res_idx, &res_salt);
		Check(nm_part == 5 && consumed < N, "Phase 3B fused probe max_matches suspension");

		if (bench_mode)
		{
			/* Generic C++ 3-stage probe reference (dynamic keys[]) */
			struct GenericHtProbe {
				__attribute__((noinline)) static int32_t Run(
					const YaapColumnSliceABI *slices, const uint16_t *phys_arr, uint16_t n,
					const YaapJoinKeyColABI *kdesc, uint16_t nk, const YaapJoinHashTableABI *htp,
					uint16_t *op, uint32_t *ob)
				{
					uint32_t bkt_a[64];
					uint16_t salt_a[64];
					uint32_t head_a[64];
					for (uint16_t i = 0; i < n; ++i)
					{
						const uint16_t r = phys_arr[i];
						uint64_t h = 0x9ae16a3b2f90404fULL;
						for (uint16_t k = 0; k < nk; ++k)
						{
							uint64_t v = 0;
							const uint8_t *dp = slices[kdesc[k].probe_col_idx].data;
							switch (kdesc[k].col_kind)
							{
								case YAAP_JOIN_COL_UINT8:  v = dp[r]; break;
								case YAAP_JOIN_COL_INT16:  v = static_cast<uint16_t>(reinterpret_cast<const int16_t *>(dp)[r]); break;
								case YAAP_JOIN_COL_INT32:  v = static_cast<uint32_t>(reinterpret_cast<const int32_t *>(dp)[r]); break;
								case YAAP_JOIN_COL_UINT32: v = reinterpret_cast<const uint32_t *>(dp)[r]; break;
								case YAAP_JOIN_COL_INT64:  v = static_cast<uint64_t>(reinterpret_cast<const int64_t *>(dp)[r]); break;
								default: break;
							}
							h = RefHashCombine(h, v, k);
						}
						h = RefMix64(h ^ static_cast<uint64_t>(nk));
						const uint32_t part = static_cast<uint32_t>(h >> htp->partition_shift) & htp->partition_mask32;
						bkt_a[i] = htp->bucket_offsets[part] + (static_cast<uint32_t>(h) & htp->bucket_masks[part]);
						salt_a[i] = static_cast<uint16_t>(h >> 48);
						__builtin_prefetch(&htp->batch_heads[bkt_a[i]], 0, 1);
					}
					for (uint16_t i = 0; i < n; ++i)
					{
						const uint32_t c = htp->batch_heads[bkt_a[i]];
						head_a[i] = c;
						if (c != UINT32_MAX)
						{
							__builtin_prefetch(&htp->salts[c], 0, 1);
							__builtin_prefetch(&htp->links[c], 0, 1);
						}
					}
					int32_t m = 0;
					for (uint16_t i = 0; i < n; ++i)
					{
						uint32_t cur = head_a[i];
						const uint16_t s = salt_a[i];
						const uint16_t r = phys_arr[i];
						while (cur != UINT32_MAX)
						{
							const uint32_t next = htp->links[cur];
							if (htp->salts[cur] == s)
							{
								const uint64_t ref = htp->key_refs_u64[cur];
								const uint8_t *kp = htp->segment_bases[ref & 0xFFFFFFFFu] + (ref >> 32);
								bool ok = true;
								for (uint16_t k = 0; k < nk; ++k)
								{
									const uint8_t *dp = slices[kdesc[k].probe_col_idx].data;
									const uint8_t *bp = kp + kdesc[k].build_key_offset;
									switch (kdesc[k].col_kind)
									{
										case YAAP_JOIN_COL_INT16: { int16_t bv; std::memcpy(&bv, bp, 2); ok = (reinterpret_cast<const int16_t *>(dp)[r] == bv); break; }
										case YAAP_JOIN_COL_INT32: { int32_t bv; std::memcpy(&bv, bp, 4); ok = (reinterpret_cast<const int32_t *>(dp)[r] == bv); break; }
										case YAAP_JOIN_COL_INT64: { int64_t bv; std::memcpy(&bv, bp, 8); ok = (reinterpret_cast<const int64_t *>(dp)[r] == bv); break; }
										default: ok = false; break;
									}
									if (!ok) break;
								}
								if (ok && (kp[24] & 0x07u) == 0)
								{
									op[m] = r;
									ob[m] = cur;
									++m;
								}
							}
							cur = next;
						}
					}
					return m;
				}
			};

			constexpr int kIters = 100000;
			uint64_t sink_f = 0;
			const uint64_t tf0 = NowNs();
			for (int it = 0; it < kIters; ++it)
				sink_f += static_cast<uint64_t>(GenericHtProbe::Run(probe_slices, phys.data(), N, keys, 3, &ht, out_p, out_b));
			const uint64_t ref_f_ns = NowNs() - tf0;

			const uint64_t tf1 = NowNs();
			for (int it = 0; it < kIters; ++it)
				sink_f += static_cast<uint64_t>(res_f.probe_batch_fn(
					probe_slices, phys.data(), N, &ht, 128, out_p, out_b, &consumed, &res_idx, &res_salt));
			const uint64_t jit_f_ns = NowNs() - tf1;

			const double rows = static_cast<double>(kIters) * N;
			std::printf("[Phase 3B] Fused 3-Stage Batch Hash Table Probe (%.1fM rows, 25%% hit, sink=%llu):\n",
						rows / 1e6, static_cast<unsigned long long>(sink_f & 0xFFFF));
			std::printf("  Exec:    Generic C++ 3-stage = %.3f ns/row (%.1f Mrows/s)\n",
						ref_f_ns / rows, rows / (ref_f_ns / 1e3));
			std::printf("           JIT Fused 3-stage   = %.3f ns/row (%.1f Mrows/s, %.2fx)\n",
						jit_f_ns / rows, rows / (jit_f_ns / 1e3), static_cast<double>(ref_f_ns) / jit_f_ns);
		}
		vt.release_context(res_f.context);
	}
}

}  // namespace


/* ============================================================================
 * Phase 5: Cross-Process PIC Relocatable Object (.o) Cache Microbenchmark
 * ============================================================================ */
struct MemObjCache {
	struct Entry {
		uint64_t key_hash;
		uint32_t kind_tag;
		std::vector<uint8_t> bytes;
	};
	std::vector<Entry> entries;
	uint64_t hits = 0;
	uint64_t stores = 0;
};

static int
MemObjCacheLookup(void *ctx, uint64_t key_hash, uint32_t kind_tag,
				  const void **out_bytes, size_t *out_len, void **out_lease)
{
	auto *c = static_cast<MemObjCache *>(ctx);
	for (const auto &e : c->entries)
	{
		if (e.key_hash == key_hash && e.kind_tag == kind_tag)
		{
			++c->hits;
			*out_bytes = e.bytes.data();
			*out_len = e.bytes.size();
			*out_lease = nullptr;
			return 1;
		}
	}
	return 0;
}

static void
MemObjCacheStore(void *ctx, uint64_t key_hash, uint32_t kind_tag,
				 const void *bytes, size_t len)
{
	auto *c = static_cast<MemObjCache *>(ctx);
	MemObjCache::Entry e;
	e.key_hash = key_hash;
	e.kind_tag = kind_tag;
	e.bytes.assign(static_cast<const uint8_t *>(bytes),
				   static_cast<const uint8_t *>(bytes) + len);
	c->entries.push_back(std::move(e));
	++c->stores;
}

static void
TestPhase5PicObjectCache(const YaapJitProviderVTable &vt, bool run_bench)
{
	Check(vt.set_object_cache_callbacks != nullptr, "Phase 5 set_object_cache_callbacks present");
	MemObjCache cache;
	YaapJitObjCacheCallbacks cbs{};
	cbs.user_ctx = &cache;
	cbs.lookup = MemObjCacheLookup;
	cbs.store = MemObjCacheStore;
	cbs.abort_compile = nullptr;
	cbs.release = nullptr;
	vt.set_object_cache_callbacks(&cbs);

	YaapAggJitDescABI aggs[4]{};
	aggs[0] = {YAAP_AGG_JIT_SUM_INT64, YAAP_AGG_IN_INT64, 0, 0};
	aggs[1] = {YAAP_AGG_JIT_COUNT_STAR, YAAP_AGG_IN_INT64, 0, 16};
	aggs[2] = {YAAP_AGG_JIT_SUM_NUMERIC, YAAP_AGG_IN_INT64, 1, 24};
	aggs[3] = {YAAP_AGG_JIT_MIN_INT64, YAAP_AGG_IN_INT64, 0, 56};

	YaapAggJitRequest req{};
	req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
	req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
	req.row_width = 72;
	req.agg_count = 4;
	req.num_in_cols = 2;
	req.aggs = aggs;

	char err[256]{};
	YaapAggJitCompileResult cold{};
	Check(vt.compile_agg_kernel(&req, &cold, err, sizeof(err)), "Phase 5 cold compile");
	Check(cache.stores == 1 && cache.hits == 0, "Phase 5 cold miss stored .o");
	const size_t obj_bytes = cache.entries[0].bytes.size();
	vt.release_context(cold.context);

	YaapAggJitCompileResult warm{};
	Check(vt.compile_agg_kernel(&req, &warm, err, sizeof(err)), "Phase 5 warm .o reload");
	Check(cache.hits == 1 && warm.ir_build_ns == 0 && warm.opt_pass_ns == 0,
		  "Phase 5 warm hit skipped IR+opt+codegen");

	constexpr uint16_t N = 16;
	int64_t c0[N], c1[N];
	uint16_t rows[N];
	alignas(8) uint8_t state[72]{};
	uint8_t *ptrs[N];
	int64_t ref_sum0 = 0, ref_min0 = INT64_MAX;
	for (uint16_t i = 0; i < N; ++i)
	{
		c0[i] = 100 + i * 3;
		c1[i] = 500 - i * 7;
		rows[i] = i;
		ptrs[i] = state;
		ref_sum0 += c0[i];
		if (c0[i] < ref_min0) ref_min0 = c0[i];
	}
	YaapColumnSliceABI slices[2]{};
	slices[0].data = reinterpret_cast<uint8_t *>(c0);
	slices[0].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
	slices[1].data = reinterpret_cast<uint8_t *>(c1);
	slices[1].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;

	YaapJitRuntimeContext rt{};
	rt.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
	warm.batch_ptrs_fn(&rt, ptrs, slices, rows, N);
	int64_t got_sum0 = 0, got_cnt = 0, got_min0 = 0;
	std::memcpy(&got_sum0, state + 0, 8);
	std::memcpy(&got_cnt, state + 16, 8);
	std::memcpy(&got_min0, state + 56, 8);
	Check(got_sum0 == ref_sum0 && got_cnt == N && got_min0 == ref_min0,
		  "Phase 5 reloaded PIC .o bit-exact execution");
	vt.release_context(warm.context);
	vt.set_object_cache_callbacks(nullptr);

	if (run_bench)
	{
		const double cold_ms = static_cast<double>(cold.compile_ns) / 1e6;
		const double warm_ms = static_cast<double>(warm.compile_ns) / 1e6;
		std::printf("[Phase 5] PIC Object (.o) Cache (obj_size=%zu bytes):\n", obj_bytes);
		std::printf("  Cold LLVM Compile (LightO1) = %.3f ms\n", cold_ms);
		std::printf("  Warm .o Reload (JITLink)    = %.3f ms (%.1fx faster)\n",
					warm_ms, warm_ms > 0.0 ? cold_ms / warm_ms : 0.0);
	}
}

/* ============================================================================
 * Step 1 Hardening Verification:
 *   1. Trap-safe short-circuit AND / OR (division-by-zero guarded + 3VL NULLs)
 *   2. Trap-safe CASE WHEN + unary negation + COALESCE
 *   3. 100% PIC inline German-String predicates (LIKE 'PROMO%', VARCHAR =, BPCHAR =)
 *   4. INT16 checked arithmetic + overflow trap reporting
 *   5. 100% Pure PIC Deform .o relocation across distinct C helper function tables
 * ============================================================================ */
namespace {

static int g_deform_helper_a_calls = 0;
static int g_deform_helper_b_calls = 0;

static void DummyNumFastA(const char *, int64_t *d) { ++g_deform_helper_a_calls; *d = 111; }
static void DummyNumFastB(const char *, int64_t *d) { ++g_deform_helper_b_calls; *d = 222; }
static void DummyNumScaled(const char *, int64_t *d, int32_t, int32_t) { *d = 0; }
static void DummyNum128Scaled(const char *, void *, int32_t) {}
static void DummyStrOwnedA(const char *p, void *dst, void *)
{
	++g_deform_helper_a_calls;
	const uint32_t len = static_cast<uint32_t>(static_cast<uint8_t>(p[0]) >> 1) - 1u;
	YaapStringView sv = (len <= 12)
		? YaapStringView::MakeInline(p + 1, len)
		: YaapStringView::MakeExternal(p + 1, len);
	std::memcpy(dst, &sv, sizeof(sv));
}
static void DummyStrOwnedB(const char *p, void *dst, void *)
{
	++g_deform_helper_b_calls;
	const uint32_t len = static_cast<uint32_t>(static_cast<uint8_t>(p[0]) >> 1) - 1u;
	YaapStringView sv = (len <= 12)
		? YaapStringView::MakeInline(p + 1, len)
		: YaapStringView::MakeExternal(p + 1, len);
	std::memcpy(dst, &sv, sizeof(sv));
}
static void DummyNameOwned(const char *, void *, void *) {}
static void DummyFixedBytes(const char *, void *, void *, uint32_t) {}
static void DummyBpchar1(const char *p, uint8_t *d) { *d = static_cast<uint8_t>(p[1]); }
static size_t DummyVarsizeAny(const void *p)
{
	const uint8_t b0 = *static_cast<const uint8_t *>(p);
	return (b0 & 1u) ? static_cast<size_t>(b0 >> 1) : 4u;
}

static void
TestStep1HardeningSuite(const YaapJitProviderVTable &vt)
{
	auto add_native = [](ExprProgram &prog, NativeKernelId id, LogicalType ret) -> uint16_t {
		BoundFunction bf;
		bf.provider = FunctionProviderKind::NATIVE;
		bf.native_kernel_id = id;
		bf.kernel_hash = static_cast<uint64_t>(id) + 1u;
		bf.signature.return_type = ret;
		return prog.AddFuncBinding(bf);
	};

	const LogicalType t_i64 = LogicalType::Bigint();
	const LogicalType t_i16 = LogicalType::Smallint();
	const LogicalType t_bool = LogicalType::Boolean();
	const LogicalType t_vchar = LogicalType::Varchar();
	const LogicalType t_bpchar15 = LogicalType::Bpchar(15);

	const uint16_t S0 = kExprScratchSlotBase + 0;
	const uint16_t S1 = kExprScratchSlotBase + 1;
	const uint16_t S2 = kExprScratchSlotBase + 2;
	const uint16_t S3 = kExprScratchSlotBase + 3;
	const uint16_t S4 = kExprScratchSlotBase + 4;
	const uint16_t S5 = kExprScratchSlotBase + 5;
	const uint16_t S6 = kExprScratchSlotBase + 6;
	const uint16_t S7 = kExprScratchSlotBase + 7;
	char err[256] = {0};

	/* ---- 1. Trap-safe short-circuit AND & OR ---- */
	{
		/* Filter: col0 <> 0 AND (100 / col0) > 5 */
		ExprProgram and_prog;
		const uint16_t fn_cmp = add_native(and_prog, NativeKernelId::kCmpI64, t_bool);
		const uint16_t fn_div = add_native(and_prog, NativeKernelId::kDivI64Checked, t_i64);

		SerializedExprStep st{};
		st.kind = StepKind::MASK_BOOL_BEGIN; st.imm_u64 = 0; /* AND */
		st.out = MakeStepOperand(S0, t_bool);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 0; st.out = MakeStepOperand(S1, t_i64);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i64); st.inline_args[1] = MakeStepOperand(S1, t_i64);
		st.bind_data = KernelBindData::Cmp(CmpKind::NE); st.out = MakeStepOperand(S2, t_bool);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::MASK_BOOL_STEP; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S2, t_bool); st.out = MakeStepOperand(S0, t_bool);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 100; st.out = MakeStepOperand(S3, t_i64);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_div; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S3, t_i64); st.inline_args[1] = MakeStepOperand(0, t_i64);
		st.out = MakeStepOperand(S4, t_i64);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 5; st.out = MakeStepOperand(S5, t_i64);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S4, t_i64); st.inline_args[1] = MakeStepOperand(S5, t_i64);
		st.bind_data = KernelBindData::Cmp(CmpKind::GT); st.out = MakeStepOperand(S6, t_bool);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::MASK_BOOL_STEP; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S6, t_bool); st.out = MakeStepOperand(S0, t_bool);
		and_prog.AppendStep(st);

		st = {}; st.kind = StepKind::MASK_CASE_END; st.out = MakeStepOperand(S0, t_bool);
		and_prog.AppendStep(st);

		and_prog.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(and_prog.steps.size()), S0, 0, 0});

		LoweredExprJitPlan plan = LowerExprProgramForJit(and_prog, /*is_select=*/true);
		Check(plan.eligible, "Step 1 short-circuit AND plan eligible");
		YaapPicMicroProgramRequest req = plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
		YaapPicMicroCompileResult res{};
		Check(vt.compile_pic_micro_kernel(&req, &res, err, sizeof(err)), "Step 1 short-circuit AND compile");

		/* Rows: [0, 10, 20, 0, -5, 4, 0] (row 6 marked NULL in general_fn) */
		int64_t xs[7] = {0, 10, 20, 0, -5, 4, 0};
		uint16_t sel[7]{};
		uint16_t cnt = 0;
		YaapColumnSliceABI in_s{};
		in_s.data = reinterpret_cast<uint8_t *>(xs);
		in_s.flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
		YaapJitErrorSlotABI es{};
		YaapJitRuntimeContext jctx{};
		jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jctx.error_slot = &es;

		Check(res.dense_nonnull_fn(&jctx, &in_s, nullptr, nullptr, sel, 7, &cnt) == YAAP_JIT_STATUS_OK,
			  "Step 1 short-circuit AND dense_nonnull must not divide by zero on x=0");
		Check(cnt == 2 && sel[0] == 1 && sel[1] == 5, "Step 1 short-circuit AND selected rows [1,5]");

		uint64_t vmask = 0x3FULL; /* rows 0..5 valid, row 6 NULL (even with x=0!) */
		in_s.validity_words = &vmask;
		in_s.flags = YAAP_COL_SLICE_FLAG_FLAT;
		cnt = 0;
		Check(res.general_fn(&jctx, &in_s, nullptr, nullptr, sel, 7, &cnt) == YAAP_JIT_STATUS_OK,
			  "Step 1 short-circuit AND general_fn NULL + zero safety");
		Check(cnt == 2 && sel[0] == 1 && sel[1] == 5, "Step 1 short-circuit AND general_fn parity");
		vt.release_context(res.context);

		/* Also verify short-circuit OR: col0 = 0 OR (100 / col0) > 5 */
		and_prog.steps[0].imm_u64 = 1; /* OR */
		and_prog.steps[2].bind_data = KernelBindData::Cmp(CmpKind::EQ);
		LoweredExprJitPlan or_plan = LowerExprProgramForJit(and_prog, /*is_select=*/true);
		Check(or_plan.eligible, "Step 1 short-circuit OR plan eligible");
		YaapPicMicroProgramRequest or_req = or_plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
		YaapPicMicroCompileResult or_res{};
		Check(vt.compile_pic_micro_kernel(&or_req, &or_res, err, sizeof(err)), "Step 1 short-circuit OR compile");
		cnt = 0;
		Check(or_res.general_fn(&jctx, &in_s, nullptr, nullptr, sel, 7, &cnt) == YAAP_JIT_STATUS_OK,
			  "Step 1 short-circuit OR must short-circuit TRUE on x=0 without dividing");
		/* Valid rows: 0(x=0->T), 1(x=10->T), 2(x=20->F), 3(x=0->T), 4(x=-5->F), 5(x=4->T), 6(NULL->NULL/F) */
		Check(cnt == 4 && sel[0] == 0 && sel[1] == 1 && sel[2] == 3 && sel[3] == 5,
			  "Step 1 short-circuit OR exact 3VL parity");
		vt.release_context(or_res.context);
	}

	/* ---- 2. Trap-safe CASE WHEN + NEG_CHECKED_I64 + COALESCE ---- */
	{
		/* Proj 0 (slot 2): CASE WHEN col0 > 0 THEN 1000 / col0 WHEN col0 < 0 THEN -col0 ELSE 777 END
		 * Proj 1 (slot 3): COALESCE(col0, col1, 42)
		 */
		ExprProgram prj;
		const uint16_t fn_cmp = add_native(prj, NativeKernelId::kCmpI64, t_bool);
		const uint16_t fn_div = add_native(prj, NativeKernelId::kDivI64Checked, t_i64);
		const uint16_t fn_neg = add_native(prj, NativeKernelId::kNegI64Checked, t_i64);

		/* Expr 0: CASE WHEN */
		SerializedExprStep st{};
		st.kind = StepKind::MASK_CASE_BEGIN; st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 0; st.out = MakeStepOperand(S1, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i64); st.inline_args[1] = MakeStepOperand(S1, t_i64);
		st.bind_data = KernelBindData::Cmp(CmpKind::GT); st.out = MakeStepOperand(S2, t_bool);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_THEN; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S2, t_bool); st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 1000; st.out = MakeStepOperand(S3, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_div; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S3, t_i64); st.inline_args[1] = MakeStepOperand(0, t_i64);
		st.out = MakeStepOperand(S4, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_COMMIT_BRANCH; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S4, t_i64); st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i64); st.inline_args[1] = MakeStepOperand(S1, t_i64);
		st.bind_data = KernelBindData::Cmp(CmpKind::LT); st.out = MakeStepOperand(S5, t_bool);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_THEN; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S5, t_bool); st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_neg; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(0, t_i64); st.out = MakeStepOperand(S6, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_COMMIT_BRANCH; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S6, t_i64); st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 777; st.out = MakeStepOperand(S7, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::COPY_SLOT; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S7, t_i64); st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_END; st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::COPY_SLOT; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S0, t_i64); st.out = MakeStepOperand(2, t_i64);
		prj.AppendStep(st);
		const uint16_t e0_steps = static_cast<uint16_t>(prj.steps.size());
		prj.exprs.push_back(BoundExprDesc{0, e0_steps, 2, 0, 0});

		/* Expr 1: COALESCE(col0, col1, 42) -> slot 3 */
		st = {}; st.kind = StepKind::MASK_CASE_BEGIN; st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_COALESCE_COMMIT; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(0, t_i64); st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_COALESCE_COMMIT; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(1, t_i64); st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::CONST_INT64; st.imm_u64 = 42; st.out = MakeStepOperand(S1, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_COALESCE_COMMIT; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S1, t_i64); st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_END; st.out = MakeStepOperand(S0, t_i64);
		prj.AppendStep(st);
		st = {}; st.kind = StepKind::COPY_SLOT; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S0, t_i64); st.out = MakeStepOperand(3, t_i64);
		prj.AppendStep(st);
		prj.exprs.push_back(BoundExprDesc{e0_steps, static_cast<uint16_t>(prj.steps.size() - e0_steps), 3, 0, 0});

		LoweredExprJitPlan plan = LowerExprProgramForJit(prj, /*is_select=*/false);
		Check(plan.eligible && plan.out_slots.size() == 2, "Step 1 CASE WHEN + COALESCE plan eligible");
		YaapPicMicroProgramRequest req = plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
		YaapPicMicroCompileResult res{};
		Check(vt.compile_pic_micro_kernel(&req, &res, err, sizeof(err)), "Step 1 CASE WHEN + COALESCE compile");

		/* 5 rows:
		 *   row 0: col0=25,   col1=100  -> case=40,  coalesce=25
		 *   row 1: col0=-19,  col1=100  -> case=19,  coalesce=-19
		 *   row 2: col0=0,    col1=100  -> case=777, coalesce=0 (no div-by-zero!)
		 *   row 3: col0=NULL, col1=88   -> case=777, coalesce=88
		 *   row 4: col0=NULL, col1=NULL -> case=777, coalesce=42
		 */
		int64_t c0[5] = {25, -19, 0, 0, 0};
		int64_t c1[5] = {100, 100, 100, 88, 999};
		uint64_t vm0 = 0x07ULL; /* rows 0,1,2 valid; 3,4 NULL */
		uint64_t vm1 = 0x0FULL; /* rows 0,1,2,3 valid; 4 NULL */
		int64_t out_case[5]{}, out_coal[5]{};
		uint64_t out_vm0 = 0x1FULL, out_vm1 = 0x1FULL;

		YaapColumnSliceABI ins[2]{};
		ins[0].data = reinterpret_cast<uint8_t *>(c0); ins[0].validity_words = &vm0; ins[0].flags = YAAP_COL_SLICE_FLAG_FLAT;
		ins[1].data = reinterpret_cast<uint8_t *>(c1); ins[1].validity_words = &vm1; ins[1].flags = YAAP_COL_SLICE_FLAG_FLAT;
		YaapColumnSliceABI outs[2]{};
		outs[0].data = reinterpret_cast<uint8_t *>(out_case); outs[0].validity_words = &out_vm0;
		outs[1].data = reinterpret_cast<uint8_t *>(out_coal); outs[1].validity_words = &out_vm1;

		YaapJitErrorSlotABI es{};
		YaapJitRuntimeContext jctx{};
		jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jctx.error_slot = &es;
		uint16_t cnt = 0;
		Check(res.general_fn(&jctx, ins, outs, nullptr, nullptr, 5, &cnt) == YAAP_JIT_STATUS_OK,
			  "Step 1 CASE WHEN + COALESCE execution");
		const int64_t exp_case[5] = {40, 19, 777, 777, 777};
		const int64_t exp_coal[5] = {25, -19, 0, 88, 42};
		for (int i = 0; i < 5; ++i)
		{
			Check(out_case[i] == exp_case[i], "Step 1 CASE WHEN row value parity");
			Check(out_coal[i] == exp_coal[i], "Step 1 COALESCE row value parity");
		}
		Check((out_vm0 & 0x1FULL) == 0x1FULL && (out_vm1 & 0x1FULL) == 0x1FULL,
			  "Step 1 CASE WHEN + COALESCE output validity");
		vt.release_context(res.context);
	}

	/* ---- 3. 100% PIC Inline German-String Predicates (LIKE prefix, VARCHAR =, BPCHAR =) ---- */
	{
		/* Filter: col0 (VARCHAR) LIKE 'PROMO%' AND col1 (VARCHAR) = 'GERMANY' AND col2 (BPCHAR(15)) = '1-URGENT' */
		ExprProgram sprog;
		const uint16_t fn_pfx = add_native(sprog, NativeKernelId::kStrPrefixLike, t_bool);
		const uint16_t fn_seq = add_native(sprog, NativeKernelId::kCmpStrEqNe, t_bool);
		const uint16_t fn_and = add_native(sprog, NativeKernelId::kBoolAnd, t_bool);

		const uint32_t off_promo = sprog.AppendConstBytes("PROMO", 5);
		const uint32_t off_germ  = sprog.AppendConstBytes("GERMANY", 7);
		const uint32_t off_urg   = sprog.AppendConstBytes("1-URGENT       ", 15);

		SerializedExprStep st{};
		st.kind = StepKind::CONST_BYTES; st.const_offset = off_promo; st.const_len = 5;
		st.out = MakeStepOperand(S0, t_vchar);
		sprog.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_pfx; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_vchar); st.inline_args[1] = MakeStepOperand(S0, t_vchar);
		st.out = MakeStepOperand(S1, t_bool);
		sprog.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_BYTES; st.const_offset = off_germ; st.const_len = 7;
		st.out = MakeStepOperand(S2, t_vchar);
		sprog.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_seq; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(1, t_vchar); st.inline_args[1] = MakeStepOperand(S2, t_vchar);
		st.bind_data = KernelBindData::Cmp(CmpKind::EQ); st.out = MakeStepOperand(S3, t_bool);
		sprog.AppendStep(st);

		st = {}; st.kind = StepKind::CONST_BYTES; st.const_offset = off_urg; st.const_len = 15;
		st.out = MakeStepOperand(S4, t_bpchar15);
		sprog.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_seq; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(2, t_bpchar15); st.inline_args[1] = MakeStepOperand(S4, t_bpchar15);
		st.bind_data = KernelBindData::Cmp(CmpKind::EQ); st.out = MakeStepOperand(S5, t_bool);
		sprog.AppendStep(st);

		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_and; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S1, t_bool); st.inline_args[1] = MakeStepOperand(S3, t_bool);
		st.out = MakeStepOperand(S6, t_bool);
		sprog.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_and; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S6, t_bool); st.inline_args[1] = MakeStepOperand(S5, t_bool);
		st.out = MakeStepOperand(S7, t_bool);
		sprog.AppendStep(st);
		sprog.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(sprog.steps.size()), S7, 0, 0});

		LoweredExprJitPlan plan = LowerExprProgramForJit(sprog, /*is_select=*/true);
		Check(plan.eligible, "Step 1 inline German-String predicate plan eligible");
		YaapPicMicroProgramRequest req = plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
		YaapPicMicroCompileResult res{};
		Check(vt.compile_pic_micro_kernel(&req, &res, err, sizeof(err)), "Step 1 inline German-String compile");

		auto mk_sv = [](const char *s) -> YaapStringView {
			const uint32_t l = static_cast<uint32_t>(std::strlen(s));
			return (l <= 12) ? YaapStringView::MakeInline(s, l) : YaapStringView::MakeExternal(s, l);
		};

		/* 7 test rows covering inline <=12B, external >12B, VARCHAR trailing space rejection, and BPCHAR space trim */
		YaapStringView col0[7] = {
			mk_sv("PROMO"),                    /* 0: exact 5B match -> T */
			mk_sv("PROMO-SUMMER-2026-LONG"),   /* 1: >12B external match -> T */
			mk_sv("PROMX-SUMMER"),             /* 2: 5th char mismatch -> F */
			mk_sv("PRO"),                      /* 3: <5B -> F */
			mk_sv("PROMO-GOLD"),               /* 4: VARCHAR trailing space on col1 -> F */
			mk_sv("PROMO-GOLD"),               /* 5: BPCHAR non-space tail on col2 -> F */
			mk_sv("PROMO-OK")                  /* 6: exact BPCHAR unpadded -> T */
		};
		YaapStringView col1[7] = {
			mk_sv("GERMANY"),
			mk_sv("GERMANY"),
			mk_sv("GERMANY"),
			mk_sv("GERMANY"),
			mk_sv("GERMANY "),                 /* VARCHAR does NOT trim trailing space -> F! */
			mk_sv("GERMANY"),
			mk_sv("GERMANY")
		};
		YaapStringView col2[7] = {
			mk_sv("1-URGENT       "),          /* 15B BPCHAR space-padded -> T! */
			mk_sv("1-URGENT       "),          /* 15B BPCHAR space-padded -> T! */
			mk_sv("1-URGENT       "),
			mk_sv("1-URGENT       "),
			mk_sv("1-URGENT       "),
			mk_sv("1-URGENT   X   "),          /* non-space byte in tail -> F! */
			mk_sv("1-URGENT")                  /* 8B exact -> T! */
		};

		YaapColumnSliceABI ins[3]{};
		ins[0].data = reinterpret_cast<uint8_t *>(col0); ins[0].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
		ins[1].data = reinterpret_cast<uint8_t *>(col1); ins[1].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
		ins[2].data = reinterpret_cast<uint8_t *>(col2); ins[2].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;

		YaapJitErrorSlotABI es{};
		YaapJitRuntimeContext jctx{};
		jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jctx.error_slot = &es;
		uint16_t sel[7]{};
		uint16_t cnt = 0;
		Check(res.dense_nonnull_fn(&jctx, ins, nullptr, nullptr, sel, 7, &cnt) == YAAP_JIT_STATUS_OK,
			  "Step 1 inline German-String dense_nonnull_fn");
		Check(cnt == 3 && sel[0] == 0 && sel[1] == 1 && sel[2] == 6,
			  "Step 1 inline German-String exact row parity [0,1,6]");
		vt.release_context(res.context);
	}

	/* ---- 4. INT16 checked arithmetic + overflow trap ---- */
	{
		ExprProgram i16_prog;
		const uint16_t fn_add16 = add_native(i16_prog, NativeKernelId::kAddI16Checked, t_i16);
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_add16; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i16); st.inline_args[1] = MakeStepOperand(1, t_i16);
		st.out = MakeStepOperand(2, t_i16);
		i16_prog.AppendStep(st);
		i16_prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});

		LoweredExprJitPlan plan = LowerExprProgramForJit(i16_prog, /*is_select=*/false);
		Check(plan.eligible, "Step 1 INT16 checked plan eligible");
		YaapPicMicroProgramRequest req = plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
		YaapPicMicroCompileResult res{};
		Check(vt.compile_pic_micro_kernel(&req, &res, err, sizeof(err)), "Step 1 INT16 checked compile");

		int16_t a[3] = {100, -250, 32000};
		int16_t b[3] = {23,  50,   767};
		int16_t out[3]{};
		YaapColumnSliceABI ins[2]{
			{reinterpret_cast<uint8_t *>(a), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0},
			{reinterpret_cast<uint8_t *>(b), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0}
		};
		YaapColumnSliceABI outs[1]{
			{reinterpret_cast<uint8_t *>(out), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0}
		};
		YaapJitErrorSlotABI es{};
		YaapJitRuntimeContext jctx{};
		jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jctx.error_slot = &es;
		uint16_t cnt = 0;
		Check(res.dense_nonnull_fn(&jctx, ins, outs, nullptr, nullptr, 3, &cnt) == YAAP_JIT_STATUS_OK,
			  "Step 1 INT16 non-overflow execution");
		Check(out[0] == 123 && out[1] == -200 && out[2] == 32767, "Step 1 INT16 exact sum parity");

		b[2] = 768; /* 32000 + 768 = 32768 -> INT16 overflow! */
		Check(res.dense_nonnull_fn(&jctx, ins, outs, nullptr, nullptr, 3, &cnt) == YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE &&
			  es.failing_row == 2,
			  "Step 1 INT16 overflow trap caught at exact row 2");
		vt.release_context(res.context);
	}

	/* ---- 5. 100% Pure PIC Deform .o Relocation Across Rebound C Helper Tables ---- */
	{
		MemObjCache cache;
		YaapJitObjCacheCallbacks cbs{&cache, MemObjCacheLookup, MemObjCacheStore, nullptr, nullptr};
		vt.set_object_cache_callbacks(&cbs);

		const YaapJitRuntimeHelpers helpers_a = {
			DummyNumFastA, DummyNumScaled, DummyNum128Scaled, DummyStrOwnedA,
			DummyNameOwned, DummyFixedBytes, DummyBpchar1, DummyVarsizeAny
		};
		const YaapJitRuntimeHelpers helpers_b = {
			DummyNumFastB, DummyNumScaled, DummyNum128Scaled, DummyStrOwnedB,
			DummyNameOwned, DummyFixedBytes, DummyBpchar1, DummyVarsizeAny
		};
		const YaapJitLayoutInfo layout = {
			sizeof(void *), 12, 18, 20, 22, 23, 0x0001u, 0x07FFu, 256, 2, false
		};
		const YaapJitAttMeta atts[2] = {
			{4, 4, 0, 0},
			{-1, 4, 0, 0}
		};
		const YaapJitTargetMeta targets[2] = {
			{0, 0, YAAP_JIT_DECODE_INT32, 0, 0, 0, 0},
			{1, 1, YAAP_JIT_DECODE_STRING_REF, 0, 0, 0, 0}
		};

		YaapJitCompileRequest req_a{
			YAAP_JIT_PROVIDER_ABI_VERSION, &layout, &helpers_a,
			atts, 2, targets, 2, 1, false, YAAP_JIT_OPT_LIGHT_O1
		};
		YaapJitCompileRequest req_b = req_a;
		req_b.helpers = &helpers_b;

		Check(yaap_jit_hash_deform_request(&req_a) == yaap_jit_hash_deform_request(&req_b),
			  "Step 1 Deform request hash is 100% ASLR/helper-pointer independent");

		YaapJitCompileResult cold{};
		Check(vt.compile_deform(&req_a, &cold, err, sizeof(err)), "Step 1 Deform cold PIC compile");
		Check(cache.stores == 1 && cache.hits == 0, "Step 1 Deform cold .o stored");
		vt.release_context(cold.context);

		YaapJitCompileResult warm{};
		Check(vt.compile_deform(&req_b, &warm, err, sizeof(err)), "Step 1 Deform warm PIC .o reload");
		Check(cache.hits == 1 && warm.ir_build_ns == 0, "Step 1 Deform warm hit skipped LLVM IR/CodeGen");

		/* Construct a minimal 2-attribute PG HeapTupleHeader (hoff=24, int32=12345, short varlena "HELLO") */
		alignas(8) uint8_t tup[40]{};
		uint16_t infomask2 = 2u;
		uint16_t infomask = 0u;
		std::memcpy(tup + 18, &infomask2, 2);
		std::memcpy(tup + 20, &infomask, 2);
		tup[22] = 24u; /* t_hoff = 24 */
		int32_t v_i32 = 12345;
		std::memcpy(tup + 24, &v_i32, 4);
		tup[28] = static_cast<uint8_t>((6u << 1) | 1u); /* 1-byte header short varlena: total 6B (1 hdr + 5 payload) */
		std::memcpy(tup + 29, "HELLO", 5);

		int32_t out_c0[1]{};
		YaapStringView out_c1[1]{};
		alignas(8) uint8_t val0[264]{}, val1[264]{};
		uint8_t *col_data[2] = {reinterpret_cast<uint8_t *>(out_c0), reinterpret_cast<uint8_t *>(out_c1)};
		uint8_t *col_val[2] = {val0, val1};

		g_deform_helper_a_calls = 0;
		g_deform_helper_b_calls = 0;
		using ScalarDeformFn = void (*)(const void *, uint8_t **, uint8_t **, int32_t, void *);
		reinterpret_cast<ScalarDeformFn>(warm.scalar_fn)(tup, col_data, col_val, 0, nullptr);

		Check(g_deform_helper_a_calls == 0 && g_deform_helper_b_calls == 0,
			  "Step 3A Inline <=12B German-String Deform executed with ZERO C helper calls");
		Check(out_c0[0] == 12345 && out_c1[0].size() == 5 && std::memcmp(out_c1[0].data(), "HELLO", 5) == 0,
			  "Step 1/3A Reloaded PIC Deform .o decoded exact <=12B tuple payload inline");

		/* Now test >12B short varlena ("HELLO-WORLD-123", 15B) to verify external helper relocation to helpers_b */
		alignas(8) uint8_t tup_long[48]{};
		std::memcpy(tup_long, tup, 28);
		tup_long[28] = static_cast<uint8_t>((16u << 1) | 1u); /* 1 hdr + 15 payload = 16B */
		std::memcpy(tup_long + 29, "HELLO-WORLD-123", 15);
		reinterpret_cast<ScalarDeformFn>(warm.scalar_fn)(tup_long, col_data, col_val, 0, nullptr);
		Check(g_deform_helper_a_calls == 0 && g_deform_helper_b_calls == 1,
			  "Step 1 Reloaded PIC Deform .o resolved >12B external helper symbol to helpers_b");
		Check(out_c1[0].size() == 15 && std::memcmp(out_c1[0].data(), "HELLO-WORLD-123", 15) == 0,
			  "Step 1 Reloaded PIC Deform .o decoded >12B tuple payload");

		vt.release_context(warm.context);
		vt.set_object_cache_callbacks(nullptr);
	}
}

/* ============================================================================
 * Step 2 Cross-Operator Fused [Filter?] -> [Projection?] -> L1 Pre-Agg Suite:
 *   1. YAAP_PREAGG_SINGLE_STATE: Register-resident Q6/Q14-style 0-writeback agg
 *   2. YAAP_PREAGG_PERFECT_HASH: Q1-style 2-col UINT8 cold-miss resume + 0-writeback
 *   3. YAAP_PREAGG_L1_HASH_TABLE: Q12-style (STRING_INLINE12, INT32) L1 cache hit/miss
 *      + PIC .o cache round-trip + throughput microbenchmark
 * ============================================================================ */
static void
TestStep2FusedPreAggSuite(const YaapJitProviderVTable &vt, bool bench_mode)
{
	Check(vt.compile_fused_preagg_kernel != nullptr, "Step 2 compile_fused_preagg_kernel present");

	auto add_native = [](ExprProgram &prog, NativeKernelId id, LogicalType ret) -> uint16_t {
		BoundFunction bf;
		bf.provider = FunctionProviderKind::NATIVE;
		bf.native_kernel_id = id;
		bf.kernel_hash = static_cast<uint64_t>(id) + 1u;
		bf.signature.return_type = ret;
		return prog.AddFuncBinding(bf);
	};

	const LogicalType t_i32 = LogicalType::Integer();
	const LogicalType t_dec2 = LogicalType::Decimal(15, 2);
	const LogicalType t_bool = LogicalType::Boolean();
	const LogicalType t_vchar = LogicalType::Varchar();
	const uint16_t S0 = kExprScratchSlotBase + 0;
	const uint16_t S1 = kExprScratchSlotBase + 1;
	const uint16_t S2 = kExprScratchSlotBase + 2;
	const uint16_t S3 = kExprScratchSlotBase + 3;
	const uint16_t S4 = kExprScratchSlotBase + 4;
	char err[256] = {0};

	/* ---- 1. YAAP_PREAGG_SINGLE_STATE (Q6-like Filter -> Proj -> Register-Resident Agg) ---- */
	{
		/* Filter: col0 (INT32) >= 100 AND col0 < 500
		 * Proj:   slot 3 = col2 (DEC64 s=2) * col1 (DEC64 s=2) / 100  (ZERO column stores!)
		 * Aggs:   SUM_NUMERIC(slot 3) @0, COUNT_STAR @32, MIN_NUMERIC(slot 3) @40, MAX_NUMERIC(slot 3) @48
		 */
		ExprProgram flt;
		const uint16_t fn_cmp32 = add_native(flt, NativeKernelId::kCmpI32, t_bool);
		const uint16_t fn_and = add_native(flt, NativeKernelId::kBoolAnd, t_bool);
		SerializedExprStep st{};
		st.kind = StepKind::CONST_INT32; st.imm_u64 = 100; st.out = MakeStepOperand(S0, t_i32); flt.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp32; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i32); st.inline_args[1] = MakeStepOperand(S0, t_i32);
		st.bind_data = KernelBindData::Cmp(CmpKind::GE); st.out = MakeStepOperand(S1, t_bool); flt.AppendStep(st);
		st = {}; st.kind = StepKind::CONST_INT32; st.imm_u64 = 500; st.out = MakeStepOperand(S2, t_i32); flt.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp32; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i32); st.inline_args[1] = MakeStepOperand(S2, t_i32);
		st.bind_data = KernelBindData::Cmp(CmpKind::LT); st.out = MakeStepOperand(S3, t_bool); flt.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_and; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(S1, t_bool); st.inline_args[1] = MakeStepOperand(S3, t_bool);
		st.out = MakeStepOperand(S4, t_bool); flt.AppendStep(st);
		flt.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(flt.steps.size()), S4, 0, 0});

		ExprProgram prj;
		const uint16_t fn_mul_dec = add_native(prj, NativeKernelId::kMulDec, t_dec2);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_mul_dec; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(2, t_dec2); st.inline_args[1] = MakeStepOperand(1, t_dec2);
		st.out = MakeStepOperand(3, t_dec2); prj.AppendStep(st);
		prj.exprs.push_back(BoundExprDesc{0, 1, 3, 2, 0});

		LoweredExprJitPlan plan = LowerFusedPreAggPrefixForJit(&flt, &prj, /*emit_proj_col_stores=*/false);
		Check(plan.eligible && plan.out_slots.size() == 1, "Step 2 SINGLE_STATE prefix plan eligible");
		const uint16_t proj_reg = plan.out_slots[0].src_reg;

		YaapFusedAggSlotABI aggs[4] = {
			{YAAP_AGG_JIT_SUM_NUMERIC, YAAP_AGG_IN_INT64, 1, 0, proj_reg, 0, 0},
			{YAAP_AGG_JIT_COUNT_STAR,  YAAP_AGG_IN_INT64, 0, 0, 0,        0, 32},
			{YAAP_AGG_JIT_MIN_NUMERIC, YAAP_AGG_IN_INT64, 1, 0, proj_reg, 0, 40},
			{YAAP_AGG_JIT_MAX_NUMERIC, YAAP_AGG_IN_INT64, 1, 0, proj_reg, 0, 48}
		};

		YaapFusedPreAggJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.mode = YAAP_PREAGG_SINGLE_STATE;
		req.row_width = 56;
		req.num_regs = plan.num_regs;
		req.num_in_cols = static_cast<uint16_t>(plan.in_chunk_slots.size());
		req.num_out_cols = 0; /* ZERO output columns! */
		req.num_aggs = 4;
		req.num_insts = static_cast<uint32_t>(plan.insts.size());
		req.insts = plan.insts.data();
		req.aggs = aggs;

		YaapFusedPreAggCompileResult res{};
		Check(vt.compile_fused_preagg_kernel(&req, &res, err, sizeof(err)), "Step 2 SINGLE_STATE compile");

		constexpr uint16_t N = 2048;
		std::vector<int32_t> c0(N);
		std::vector<int64_t> c1(N), c2(N);
		for (uint16_t i = 0; i < N; ++i)
		{
			c0[i] = static_cast<int32_t>((i * 7) % 800);
			c1[i] = static_cast<int64_t>(2 + (i % 10));
			c2[i] = static_cast<int64_t>(10000 + i * 37);
		}

		alignas(8) uint8_t state_jit[56]{}, state_ref[56]{};
		const int64_t min_init = INT64_MAX, max_init = INT64_MIN;
		std::memcpy(state_jit + 40, &min_init, 8); std::memcpy(state_jit + 48, &max_init, 8);
		std::memcpy(state_ref + 40, &min_init, 8); std::memcpy(state_ref + 48, &max_init, 8);

		auto run_ref = [&](uint8_t *st_ptr) -> uint32_t {
			uint32_t m = 0;
			int64_t cur_min, cur_max, cur_cnt;
			std::memcpy(&cur_cnt, st_ptr + 32, 8);
			std::memcpy(&cur_min, st_ptr + 40, 8);
			std::memcpy(&cur_max, st_ptr + 48, 8);
			for (uint16_t i = 0; i < N; ++i)
			{
				if (c0[i] >= 100 && c0[i] < 500)
				{
					const int64_t p = static_cast<int64_t>((static_cast<__int128>(c2[i]) * c1[i]) / 100);
					agg_kernels::DecimalSumStateOps::AddFinite(st_ptr + 0, WideIntFromInt64(p), 1);
					++cur_cnt;
					if (cur_min == INT64_MAX || p < cur_min) cur_min = p;
					if (cur_max == INT64_MIN || p > cur_max) cur_max = p;
					++m;
				}
			}
			std::memcpy(st_ptr + 32, &cur_cnt, 8);
			std::memcpy(st_ptr + 40, &cur_min, 8);
			std::memcpy(st_ptr + 48, &cur_max, 8);
			return m;
		};
		const uint32_t ref_matched = run_ref(state_ref);

		YaapColumnSliceABI ins[3]{};
		/* Map plan.in_chunk_slots order */
		for (size_t i = 0; i < plan.in_chunk_slots.size(); ++i)
		{
			const uint16_t cs = plan.in_chunk_slots[i];
			ins[i].data = (cs == 0) ? reinterpret_cast<uint8_t *>(c0.data())
						: (cs == 1) ? reinterpret_cast<uint8_t *>(c1.data())
									: reinterpret_cast<uint8_t *>(c2.data());
			ins[i].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
		}

		YaapJitErrorSlotABI es{};
		YaapJitRuntimeContext jctx{};
		jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jctx.error_slot = &es;
		YaapFusedPreAggRuntimeArgsABI aargs{};
		aargs.tdc_rows_base = state_jit;

		Check(res.dense_nonnull_fn(&jctx, ins, nullptr, nullptr, N, &aargs) == YAAP_JIT_STATUS_OK,
			  "Step 2 SINGLE_STATE dense_nonnull_fn");
		Check(aargs.out_matched_rows == ref_matched && std::memcmp(state_jit, state_ref, 56) == 0,
			  "Step 2 SINGLE_STATE 0-writeback bit-exact 192-bit Decimal + MIN/MAX/COUNT parity");

		if (bench_mode)
		{
			constexpr int kChunks = 5000; /* 10.24M rows */
			std::memset(state_ref, 0, 56);
			std::memcpy(state_ref + 40, &min_init, 8); std::memcpy(state_ref + 48, &max_init, 8);
			const uint64_t t0 = NowNs();
			for (int c = 0; c < kChunks; ++c) run_ref(state_ref);
			const uint64_t ref_ns = NowNs() - t0;

			std::memset(state_jit, 0, 56);
			std::memcpy(state_jit + 40, &min_init, 8); std::memcpy(state_jit + 48, &max_init, 8);
			aargs.out_matched_rows = 0;
			const uint64_t t1 = NowNs();
			for (int c = 0; c < kChunks; ++c)
				res.dense_nonnull_fn(&jctx, ins, nullptr, nullptr, N, &aargs);
			const uint64_t jit_ns = NowNs() - t1;
			Check(std::memcmp(state_jit, state_ref, 56) == 0, "Step 2 SINGLE_STATE multi-chunk parity");

			const double rows = static_cast<double>(kChunks) * N;
			std::printf("[Step 2A] Fused Q6 Filter->Proj->SingleState Pre-Agg (%.1fM rows, 0 writeback):\n", rows / 1e6);
			std::printf("  Compile: LightO1=%.3f ms | Exec: C++=%.3f ns/row vs Fused JIT=%.3f ns/row (%.1f Mrows/s, %.2fx)\n",
						res.compile_ns / 1e6, ref_ns / rows, jit_ns / rows,
						rows / (jit_ns / 1e3), static_cast<double>(ref_ns) / jit_ns);
		}
		vt.release_context(res.context);
	}

	/* ---- 2. YAAP_PREAGG_PERFECT_HASH (Q1-like 2-col UINT8 cold-miss resume + 0-writeback) ---- */
	{
		/* Filter: col0 (INT32) <= 600
		 * Proj:   slot 4 = col1 * col2 / 100 (DEC64 s=2)
		 * Group:  (col3 [UINT8], col5 [UINT8]) -> 4 distinct groups, starting COLD (UINT32_MAX)
		 * Aggs:   SUM_NUMERIC(slot 4) @8, SUM_INT64(col1) @40, COUNT_STAR @56 (row_width = 64)
		 */
		ExprProgram flt;
		const uint16_t fn_cmp32 = add_native(flt, NativeKernelId::kCmpI32, t_bool);
		SerializedExprStep st{};
		st.kind = StepKind::CONST_INT32; st.imm_u64 = 600; st.out = MakeStepOperand(S0, t_i32); flt.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_cmp32; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, t_i32); st.inline_args[1] = MakeStepOperand(S0, t_i32);
		st.bind_data = KernelBindData::Cmp(CmpKind::LE); st.out = MakeStepOperand(S1, t_bool); flt.AppendStep(st);
		flt.exprs.push_back(BoundExprDesc{0, 2, S1, 0, 0});

		ExprProgram prj;
		const uint16_t fn_mul_dec = add_native(prj, NativeKernelId::kMulDec, t_dec2);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_mul_dec; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(1, t_dec2); st.inline_args[1] = MakeStepOperand(2, t_dec2);
		st.out = MakeStepOperand(4, t_dec2); prj.AppendStep(st);
		prj.exprs.push_back(BoundExprDesc{0, 1, 4, 2, 0});

		LoweredExprJitPlan plan = LowerFusedPreAggPrefixForJit(&flt, &prj, /*emit_proj_col_stores=*/false);
		Check(plan.eligible, "Step 2 PERFECT_HASH prefix plan eligible");
		/* Append group key slots 3 and 5 to in_chunk_slots */
		auto ensure_in = [&](uint16_t cs) -> uint16_t {
			for (uint16_t i = 0; i < plan.in_chunk_slots.size(); ++i)
				if (plan.in_chunk_slots[i] == cs) return i;
			const uint16_t idx = static_cast<uint16_t>(plan.in_chunk_slots.size());
			plan.in_chunk_slots.push_back(cs);
			return idx;
		};
		const uint16_t in_c1 = ensure_in(1);
		const uint16_t in_k0 = ensure_in(3);
		const uint16_t in_k1 = ensure_in(5);
		const uint16_t proj_reg = plan.out_slots[0].src_reg;

		YaapFusedGroupKeyABI gkeys[2] = {
			{YAAP_PREAGG_KEY_UINT8, 0, in_k0, 0, 0, 0},
			{YAAP_PREAGG_KEY_UINT8, 0, in_k1, 1, 0, 1}
		};
		YaapFusedAggSlotABI aggs[3] = {
			{YAAP_AGG_JIT_SUM_NUMERIC, YAAP_AGG_IN_INT64, 1, 0, proj_reg, 0, 8},
			{YAAP_AGG_JIT_SUM_INT64,   YAAP_AGG_IN_INT64, 0, 0, in_c1,    0, 40},
			{YAAP_AGG_JIT_COUNT_STAR,  YAAP_AGG_IN_INT64, 0, 0, 0,        0, 56}
		};

		YaapFusedPreAggJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.mode = YAAP_PREAGG_PERFECT_HASH;
		req.check_perfect_key_nulls = 1;
		req.row_width = 64;
		req.num_regs = plan.num_regs;
		req.num_in_cols = static_cast<uint16_t>(plan.in_chunk_slots.size());
		req.num_out_cols = 0;
		req.num_group_keys = 2;
		req.num_aggs = 3;
		req.num_insts = static_cast<uint32_t>(plan.insts.size());
		req.insts = plan.insts.data();
		req.group_keys = gkeys;
		req.aggs = aggs;

		YaapFusedPreAggCompileResult res{};
		Check(vt.compile_fused_preagg_kernel(&req, &res, err, sizeof(err)), "Step 2 PERFECT_HASH compile");

		constexpr uint16_t N = 2048;
		std::vector<int32_t> c0(N);
		std::vector<int64_t> c1(N), c2(N);
		std::vector<uint8_t> k0(N), k1(N);
		const uint8_t flags_a[4] = {'A', 'N', 'R', 'N'};
		const uint8_t flags_b[4] = {'F', 'F', 'F', 'O'};
		for (uint16_t i = 0; i < N; ++i)
		{
			c0[i] = static_cast<int32_t>((i * 11) % 800);
			c1[i] = static_cast<int64_t>(5000 + i * 19);
			c2[i] = static_cast<int64_t>(90 + (i % 10));
			k0[i] = flags_a[i & 3];
			k1[i] = flags_b[i & 3];
		}

		std::vector<uint32_t> pf_tbl(66049, UINT32_MAX);
		std::vector<uint8_t> tdc_jit(4 * 64, 0), tdc_ref(4 * 64, 0);
		uint32_t next_grp = 0, cold_misses = 0;

		YaapColumnSliceABI ins[5]{};
		for (size_t i = 0; i < plan.in_chunk_slots.size(); ++i)
		{
			const uint16_t cs = plan.in_chunk_slots[i];
			ins[i].data = (cs == 0) ? reinterpret_cast<uint8_t *>(c0.data())
						: (cs == 1) ? reinterpret_cast<uint8_t *>(c1.data())
						: (cs == 2) ? reinterpret_cast<uint8_t *>(c2.data())
						: (cs == 3) ? k0.data() : k1.data();
			ins[i].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
		}

		YaapJitErrorSlotABI es{};
		YaapJitRuntimeContext jctx{};
		jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jctx.error_slot = &es;
		YaapFusedPreAggRuntimeArgsABI aargs{};
		aargs.tdc_rows_base = tdc_jit.data();
		aargs.perfect_table = pf_tbl.data();
		aargs.perfect_capacity = 66049;
		aargs.start_idx = 0;

		while (aargs.start_idx < N)
		{
			int32_t st_code = res.dense_nonnull_fn(&jctx, ins, nullptr, nullptr, N, &aargs);
			if (st_code == YAAP_JIT_STATUS_OK)
				break;
			Check(st_code == YAAP_JIT_STATUS_PREAGG_GROUP_MISS, "Step 2 PERFECT_HASH cold miss status");
			++cold_misses;
			const uint16_t r = aargs.out_resume_or_misses;
			const uint32_t key = static_cast<uint32_t>(k0[r]) * 257u + static_cast<uint32_t>(k1[r]);
			const uint32_t g = next_grp++;
			tdc_jit[g * 64 + 0] = k0[r];
			tdc_jit[g * 64 + 1] = k1[r];
			pf_tbl[key] = g;
			aargs.start_idx = r;
		}
		Check(cold_misses == 4 && next_grp == 4, "Step 2 PERFECT_HASH triggered exact 4 cold misses");

		/* Reference calculation */
		std::vector<uint32_t> ref_tbl(66049, UINT32_MAX);
		uint32_t ref_grp = 0, ref_matched = 0;
		for (uint16_t i = 0; i < N; ++i)
		{
			if (c0[i] <= 600)
			{
				++ref_matched;
				const uint32_t key = static_cast<uint32_t>(k0[i]) * 257u + static_cast<uint32_t>(k1[i]);
				uint32_t g = ref_tbl[key];
				if (g == UINT32_MAX)
				{
					g = ref_grp++;
					tdc_ref[g * 64 + 0] = k0[i];
					tdc_ref[g * 64 + 1] = k1[i];
					ref_tbl[key] = g;
				}
				uint8_t *rp = tdc_ref.data() + g * 64;
				const int64_t dp = static_cast<int64_t>((static_cast<__int128>(c1[i]) * c2[i]) / 100);
				agg_kernels::DecimalSumStateOps::AddFinite(rp + 8, WideIntFromInt64(dp), 1);
				int64_t s1, cnt1, cnt_star;
				std::memcpy(&s1, rp + 40, 8); std::memcpy(&cnt1, rp + 48, 8); std::memcpy(&cnt_star, rp + 56, 8);
				s1 += c1[i]; cnt1 += 1; cnt_star += 1;
				std::memcpy(rp + 40, &s1, 8); std::memcpy(rp + 48, &cnt1, 8); std::memcpy(rp + 56, &cnt_star, 8);
			}
		}
		Check(aargs.out_matched_rows == ref_matched &&
			  std::memcmp(tdc_jit.data(), tdc_ref.data(), tdc_ref.size()) == 0,
			  "Step 2 PERFECT_HASH bit-exact resume + aggregation parity");
		vt.release_context(res.context);
	}

	/* ---- 3. YAAP_PREAGG_L1_HASH_TABLE + PIC .o Cache Round-Trip (Q12-like) ---- */
	{
		MemObjCache cache;
		YaapJitObjCacheCallbacks cbs{&cache, MemObjCacheLookup, MemObjCacheStore, nullptr, nullptr};
		vt.set_object_cache_callbacks(&cbs);

		/* Proj: slot 3 (INT32) = CASE WHEN col1 (VARCHAR) = '1-URGENT' THEN 1 ELSE 0 END
		 * Group: (col0 [STRING_INLINE12], col2 [INT32])
		 * Aggs:  SUM_INT64(slot 3 [INT32]) @24, COUNT_STAR @40 (row_width = 48, validity_off = 48? row_has_validity = 0)
		 */
		ExprProgram prj;
		const uint16_t fn_seq = add_native(prj, NativeKernelId::kCmpStrEqNe, t_bool);
		const uint32_t off_urg = prj.AppendConstBytes("1-URGENT", 8);

		SerializedExprStep st{};
		st.kind = StepKind::MASK_CASE_BEGIN; st.out = MakeStepOperand(S0, t_i32); prj.AppendStep(st);
		st = {}; st.kind = StepKind::CONST_BYTES; st.const_offset = off_urg; st.const_len = 8;
		st.out = MakeStepOperand(S1, t_vchar); prj.AppendStep(st);
		st = {}; st.kind = StepKind::CALL_SCALAR; st.func_binding_idx = fn_seq; st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(1, t_vchar); st.inline_args[1] = MakeStepOperand(S1, t_vchar);
		st.bind_data = KernelBindData::Cmp(CmpKind::EQ); st.out = MakeStepOperand(S2, t_bool); prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_THEN; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S2, t_bool); st.out = MakeStepOperand(S0, t_i32); prj.AppendStep(st);
		st = {}; st.kind = StepKind::CONST_INT32; st.imm_u64 = 1; st.out = MakeStepOperand(S3, t_i32); prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_COMMIT_BRANCH; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S3, t_i32); st.out = MakeStepOperand(S0, t_i32); prj.AppendStep(st);
		st = {}; st.kind = StepKind::CONST_INT32; st.imm_u64 = 0; st.out = MakeStepOperand(S4, t_i32); prj.AppendStep(st);
		st = {}; st.kind = StepKind::COPY_SLOT; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S4, t_i32); st.out = MakeStepOperand(S0, t_i32); prj.AppendStep(st);
		st = {}; st.kind = StepKind::MASK_CASE_END; st.out = MakeStepOperand(S0, t_i32); prj.AppendStep(st);
		st = {}; st.kind = StepKind::COPY_SLOT; st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(S0, t_i32); st.out = MakeStepOperand(3, t_i32); prj.AppendStep(st);
		prj.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(prj.steps.size()), 3, 0, 0});

		LoweredExprJitPlan plan = LowerFusedPreAggPrefixForJit(nullptr, &prj, /*emit_proj_col_stores=*/true);
		Check(plan.eligible && plan.out_slots.size() == 1, "Step 2 L1_HASH_TABLE prefix plan eligible");
		auto ensure_in = [&](uint16_t cs) -> uint16_t {
			for (uint16_t i = 0; i < plan.in_chunk_slots.size(); ++i)
				if (plan.in_chunk_slots[i] == cs) return i;
			const uint16_t idx = static_cast<uint16_t>(plan.in_chunk_slots.size());
			plan.in_chunk_slots.push_back(cs);
			return idx;
		};
		const uint16_t in_ship = ensure_in(0);
		const uint16_t in_yr   = ensure_in(2);
		const uint16_t proj_reg = plan.out_slots[0].src_reg;

		YaapFusedGroupKeyABI gkeys[2] = {
			{YAAP_PREAGG_KEY_STRING_INLINE12, 0, in_ship, 0, 0, 0},
			{YAAP_PREAGG_KEY_INT32,           0, in_yr,   1, 0, 16}
		};
		YaapFusedAggSlotABI aggs[2] = {
			{YAAP_AGG_JIT_SUM_INT64,  YAAP_AGG_IN_INT32, 1, 0, proj_reg, 0, 24},
			{YAAP_AGG_JIT_COUNT_STAR, YAAP_AGG_IN_INT64, 0, 0, 0,        0, 40}
		};

		YaapFusedPreAggJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.mode = YAAP_PREAGG_L1_HASH_TABLE;
		req.row_has_validity = 0;
		req.row_width = 48;
		req.num_regs = plan.num_regs;
		req.num_in_cols = static_cast<uint16_t>(plan.in_chunk_slots.size());
		req.num_out_cols = 1;
		req.num_group_keys = 2;
		req.num_aggs = 2;
		req.num_insts = static_cast<uint32_t>(plan.insts.size());
		req.insts = plan.insts.data();
		req.group_keys = gkeys;
		req.aggs = aggs;

		YaapFusedPreAggCompileResult cold{}, warm{};
		Check(vt.compile_fused_preagg_kernel(&req, &cold, err, sizeof(err)), "Step 2 L1_HASH_TABLE cold compile");
		Check(cache.stores == 1 && cache.hits == 0, "Step 2 L1_HASH_TABLE .o stored in cache");
		vt.release_context(cold.context);

		Check(vt.compile_fused_preagg_kernel(&req, &warm, err, sizeof(err)), "Step 2 L1_HASH_TABLE warm .o reload");
		Check(cache.hits == 1 && warm.ir_build_ns == 0, "Step 2 L1_HASH_TABLE warm hit skipped LLVM CodeGen");

		/* 6 rows: 2 groups ('MAIL', 1995) and ('SHIP', 1996) + 1 external >12B string row ('REG-AIR-EXPRESS', 1995) */
		auto mk_sv = [](const char *s) -> YaapStringView {
			const uint32_t l = static_cast<uint32_t>(std::strlen(s));
			return (l <= 12) ? YaapStringView::MakeInline(s, l) : YaapStringView::MakeExternal(s, l);
		};
		YaapStringView c_ship[6] = {
			mk_sv("MAIL"), mk_sv("SHIP"), mk_sv("MAIL"),
			mk_sv("SHIP"), mk_sv("REG-AIR-EXPRESS"), mk_sv("MAIL")
		};
		YaapStringView c_prio[6] = {
			mk_sv("1-URGENT"), mk_sv("3-MEDIUM"), mk_sv("1-URGENT"),
			mk_sv("1-URGENT"), mk_sv("1-URGENT"), mk_sv("2-HIGH")
		};
		int32_t c_yr[6] = {1995, 1996, 1995, 1996, 1995, 1995};
		int32_t out_proj[6] = {-99, -99, -99, -99, -99, -99};

		YaapColumnSliceABI ins[3]{};
		for (size_t i = 0; i < plan.in_chunk_slots.size(); ++i)
		{
			const uint16_t cs = plan.in_chunk_slots[i];
			ins[i].data = (cs == 0) ? reinterpret_cast<uint8_t *>(c_ship)
						: (cs == 1) ? reinterpret_cast<uint8_t *>(c_prio)
									: reinterpret_cast<uint8_t *>(c_yr);
			ins[i].flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
		}
		YaapColumnSliceABI outs[1]{
			{reinterpret_cast<uint8_t *>(out_proj), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0}
		};

		std::vector<YaapPreAggL1SlotABI> l1_tbl(64, YaapPreAggL1SlotABI{0, nullptr});
		uint16_t miss_sel[6]{};
		uint64_t miss_tags[6]{};
		YaapJitErrorSlotABI es{};
		YaapJitRuntimeContext jctx{};
		jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jctx.error_slot = &es;
		YaapFusedPreAggRuntimeArgsABI aargs{};
		aargs.l1_table = l1_tbl.data();
		aargs.l1_mask = 63u;
		aargs.miss_sel_out = miss_sel;
		aargs.miss_tag_hashes_out = miss_tags;

		/* Cold pass: all 6 rows miss L1; rows 0..3,5 have non-zero miss_tags, row 4 (>12B) has miss_tags[4] == 0 */
		Check(warm.dense_nonnull_fn(&jctx, ins, outs, nullptr, 6, &aargs) == YAAP_JIT_STATUS_OK,
			  "Step 2 L1_HASH_TABLE cold pass");
		Check(aargs.out_matched_rows == 6 && aargs.out_resume_or_misses == 6,
			  "Step 2 L1_HASH_TABLE cold pass 6 misses");
		Check(miss_tags[0] != 0 && miss_tags[1] != 0 && miss_tags[4] == 0,
			  "Step 2 L1_HASH_TABLE >12B string marked uncacheable (tag=0)");
		Check(out_proj[0] == 1 && out_proj[1] == 0 && out_proj[4] == 1 && out_proj[5] == 0,
			  "Step 2 L1_HASH_TABLE materialized projected values on L1 misses");

		/* Seed the 2 inline groups ('MAIL', 1995) and ('SHIP', 1996) into L1 table */
		alignas(8) uint8_t row_mail[48]{}, row_ship[48]{};
		std::memcpy(row_mail + 0, &c_ship[0], 16);
		std::memcpy(row_mail + 16, &c_yr[0], 4);
		std::memcpy(row_ship + 0, &c_ship[1], 16);
		std::memcpy(row_ship + 16, &c_yr[1], 4);
		l1_tbl[miss_tags[0] & 63u] = {miss_tags[0], row_mail};
		l1_tbl[miss_tags[1] & 63u] = {miss_tags[1], row_ship};

		/* Reset out_proj to sentinel -77 to prove L1 HIT rows perform ZERO output stores! */
		for (int i = 0; i < 6; ++i) out_proj[i] = -77;
		aargs.out_matched_rows = 0;
		aargs.out_resume_or_misses = 0;

		Check(warm.dense_nonnull_fn(&jctx, ins, outs, nullptr, 6, &aargs) == YAAP_JIT_STATUS_OK,
			  "Step 2 L1_HASH_TABLE warm pass");
		Check(aargs.out_matched_rows == 6 && aargs.out_resume_or_misses == 1 && miss_sel[0] == 4,
			  "Step 2 L1_HASH_TABLE warm pass: 5 inline rows hit L1, only row 4 (>12B) missed");
		Check(out_proj[0] == -77 && out_proj[1] == -77 && out_proj[2] == -77 &&
			  out_proj[3] == -77 && out_proj[5] == -77 && out_proj[4] == 1,
			  "Step 2 L1_HASH_TABLE warm pass: ZERO DataChunk column stores on L1 hits!");

		int64_t mail_sum = 0, mail_cnt = 0, ship_sum = 0, ship_cnt = 0;
		std::memcpy(&mail_sum, row_mail + 24, 8); std::memcpy(&mail_cnt, row_mail + 40, 8);
		std::memcpy(&ship_sum, row_ship + 24, 8); std::memcpy(&ship_cnt, row_ship + 40, 8);
		/* MAIL rows (0: URGENT=1, 2: URGENT=1, 5: HIGH=0) -> sum=2, cnt=3
		 * SHIP rows (1: MEDIUM=0, 3: URGENT=1) -> sum=1, cnt=2
		 */
		Check(mail_sum == 2 && mail_cnt == 3 && ship_sum == 1 && ship_cnt == 2,
			  "Step 2 L1_HASH_TABLE exact group aggregate totals");

		vt.release_context(warm.context);
		vt.set_object_cache_callbacks(nullptr);
	}
}

/* ============================================================================
 * Step 3 Suite:
 *   1. Step 3A: Inline 0..12B German-String Deform + 4B varlena walk (zero varsize_any)
 *   2. Step 3B: Bit-identical 9-kind TdcGroup HashBatch + Match + ScatterInit + .o reload
 *   3. Step 3C: Single-pass row-major JoinRightGather + FLOAT64 (-0.0/NaN) Join Probe
 * ============================================================================ */
static uint64_t g_varsize_any_calls = 0;
static size_t CountingVarsizeAny(const void *p)
{
	++g_varsize_any_calls;
	const uint8_t b0 = *static_cast<const uint8_t *>(p);
	if ((b0 & 1u) != 0)
		return static_cast<size_t>(b0 >> 1);
	uint32_t h32 = 0;
	std::memcpy(&h32, p, 4);
	return static_cast<size_t>(h32 >> 2);
}

static uint64_t
RefHashStringBytes(const char *ptr, uint32_t len, bool trim_spaces) noexcept
{
	if (trim_spaces)
	{
		while (len > 0 && ptr[len - 1] == ' ')
			--len;
	}
	const uint64_t len_tag = static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL;
	if (len == 0)
		return RefMix64(0);
	if (len <= 8)
	{
		uint64_t w = 0;
		std::memcpy(&w, ptr, len);
		return RefMix64(w ^ len_tag);
	}
	uint64_t h = 0x9ae16a3b2f90404fULL ^ len_tag;
	uint32_t pos = 0;
	while (pos + 8 <= len)
	{
		uint64_t w = 0;
		std::memcpy(&w, ptr + pos, 8);
		h = (h ^ w) * 0xbf58476d1ce4e5b9ULL;
		h ^= h >> 29;
		pos += 8;
	}
	if (pos < len)
	{
		uint64_t tail = 0;
		std::memcpy(&tail, ptr + pos, len - pos);
		h = (h ^ tail) * 0xbf58476d1ce4e5b9ULL;
		h ^= h >> 29;
	}
	return RefMix64(h);
}

static void
TestStep3DeformTdcAndJoinGatherSuite(const YaapJitProviderVTable &vt, bool bench_mode)
{
	Check(vt.compile_tdc_group_kernel != nullptr &&
		  vt.compile_join_right_gather_kernel != nullptr,
		  "Step 3 VTable hooks populated");
	char err[256] = {0};

	/* ---- 1. Step 3A: All 0..12B inline lengths + 4B varlena advance (0 varsize_any calls!) ---- */
	{
		const YaapJitRuntimeHelpers helpers = {
			DummyNumFastA, DummyNumScaled, DummyNum128Scaled, DummyStrOwnedA,
			DummyNameOwned, DummyFixedBytes, DummyBpchar1, CountingVarsizeAny
		};
		const YaapJitLayoutInfo layout = {
			sizeof(void *), 12, 18, 20, 22, 23, 0x0001u, 0x07FFu, 256, 2, false
		};
		/* att 0: skipped 4B-header varlena, att 1: target short varlena, att 2: target int32 */
		const YaapJitAttMeta atts[3] = {
			{-1, 4, 0, 0},
			{-1, 4, 0, 0},
			{ 4, 4, 0, 0}
		};
		const YaapJitTargetMeta targets[2] = {
			{1, 0, YAAP_JIT_DECODE_STRING_REF, 0, 0, 0, 0},
			{2, 1, YAAP_JIT_DECODE_INT32,      0, 0, 0, 0}
		};
		YaapJitCompileRequest req{
			YAAP_JIT_PROVIDER_ABI_VERSION, &layout, &helpers,
			atts, 3, targets, 2, 2, true, YAAP_JIT_OPT_LIGHT_O1
		};
		YaapJitCompileResult res{};
		Check(vt.compile_deform(&req, &res, err, sizeof(err)), "Step 3A Deform batch compile");

		const char *alphabet = "ABCDEFGHIJKL";
		alignas(8) uint8_t tuples[13][64]{};
		const void *tup_ptrs[13]{};
		for (uint32_t len = 0; len <= 12; ++len)
		{
			uint8_t *t = tuples[len];
			uint16_t im2 = 3u, im = 0u;
			std::memcpy(t + 18, &im2, 2);
			std::memcpy(t + 20, &im, 2);
			t[22] = 24u;
			/* att 0 at off 24: 4-byte uncompressed varlena header (total size = 12 bytes -> hdr32 = 12 << 2) */
			uint32_t hdr4b = (12u << 2);
			std::memcpy(t + 24, &hdr4b, 4);
			std::memcpy(t + 28, "SKIP4B!!", 8);
			/* att 1 at off 36: 1-byte short varlena of length `len` (total = len + 1) */
			t[36] = static_cast<uint8_t>(((len + 1u) << 1) | 1u);
			if (len > 0)
				std::memcpy(t + 37, alphabet, len);
			/* att 2: int4 aligned after 36 + (len + 1) */
			uint32_t off2 = (36u + len + 1u + 3u) & ~3u;
			int32_t v2 = static_cast<int32_t>(1000 + len);
			std::memcpy(t + off2, &v2, 4);
			tup_ptrs[len] = t;
		}

		YaapStringView out_str[13]{};
		int32_t out_i32[13]{};
		alignas(8) uint8_t vm0[264]{}, vm1[264]{};
		std::memset(vm0, 0xFF, 256); vm0[256] = 1;
		std::memset(vm1, 0xFF, 256); vm1[256] = 1;
		uint8_t *col_data[2] = {reinterpret_cast<uint8_t *>(out_str), reinterpret_cast<uint8_t *>(out_i32)};
		uint8_t *col_val[2] = {vm0, vm1};

		g_deform_helper_a_calls = 0;
		g_varsize_any_calls = 0;
		using BatchDeformFn = void (*)(const void *const *, int32_t, uint8_t **, uint8_t **, int32_t, void *);
		reinterpret_cast<BatchDeformFn>(res.batch_fn)(tup_ptrs, 13, col_data, col_val, 0, nullptr);

		Check(g_deform_helper_a_calls == 0 && g_varsize_any_calls == 0,
			  "Step 3A 0..12B inline German-String + 4B varlena skip made ZERO C helper calls!");
		for (uint32_t len = 0; len <= 12; ++len)
		{
			YaapStringView exp = YaapStringView::MakeInline(alphabet, len);
			Check(out_str[len].word0() == exp.word0() && out_str[len].word1() == exp.word1(),
				  "Step 3A exact 16B zero-padded YaapStringView parity across lengths 0..12");
			Check(out_i32[len] == static_cast<int32_t>(1000 + len),
				  "Step 3A exact post-varlena INT32 attribute offset & value parity");
		}
		vt.release_context(res.context);
	}

	/* ---- 2. Step 3B: All 9 YaapTdcColKinds Bit-Identical Hash + Match + ScatterInit + .o Cache ---- */
	{
		MemObjCache cache;
		YaapJitObjCacheCallbacks cbs{&cache, MemObjCacheLookup, MemObjCacheStore, nullptr, nullptr};
		vt.set_object_cache_callbacks(&cbs);

		/* 9 group columns covering every YaapTdcColKind 0..8 (col 8 = BPCHAR trim_spaces, plus col 9 = raw VARCHAR) */
		YaapTdcGroupColABI gcols[10] = {
			{YAAP_TDC_COL_UINT8,      YAAP_TDC_COL_FLAG_NONE,        0, 0, 0,   0},
			{YAAP_TDC_COL_INT16,      YAAP_TDC_COL_FLAG_NONE,        1, 1, 0,   2},
			{YAAP_TDC_COL_INT32,      YAAP_TDC_COL_FLAG_NONE,        2, 2, 0,   4},
			{YAAP_TDC_COL_UINT32,     YAAP_TDC_COL_FLAG_NONE,        3, 3, 0,   8},
			{YAAP_TDC_COL_INT64,      YAAP_TDC_COL_FLAG_NONE,        4, 4, 0,  16},
			{YAAP_TDC_COL_INT128,     YAAP_TDC_COL_FLAG_NONE,        5, 5, 0,  24},
			{YAAP_TDC_COL_FLOAT32,    YAAP_TDC_COL_FLAG_NONE,        6, 6, 0,  40},
			{YAAP_TDC_COL_FLOAT64,    YAAP_TDC_COL_FLAG_NONE,        7, 7, 0,  48},
			{YAAP_TDC_COL_STRING_REF, YAAP_TDC_COL_FLAG_TRIM_SPACES, 8, 8, 0,  56},
			{YAAP_TDC_COL_STRING_REF, YAAP_TDC_COL_FLAG_NONE,        9, 9, 0,  72}
		};
		/* Agg sentinels at 88 (MIN_NUMERIC=INT64_MAX), 96 (MAX_NUMERIC=INT64_MIN), 104..119 (MIN_STRING);
		 * validity bitmap (2 bytes for 10 cols) at 120..121; row_width = 128. */
		YaapTdcAggInitABI ainits[3] = {
			{ 88, 0, static_cast<uint64_t>(INT64_MAX)},
			{ 96, 0, static_cast<uint64_t>(INT64_MIN)},
			{112, 0, static_cast<uint64_t>(TdcStringRef::kUninitializedAggTag) << 32}
		};
		YaapTdcGroupJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.row_has_validity = 1;
		req.can_scatter_init = 1;
		req.row_width = 128;
		req.row_validity_offset = 120;
		req.num_cols = 10;
		req.num_in_cols = 10;
		req.num_agg_inits = 3;
		req.cols = gcols;
		req.agg_inits = ainits;

		YaapTdcGroupCompileResult cold{}, warm{};
		Check(vt.compile_tdc_group_kernel(&req, &cold, err, sizeof(err)), "Step 3B TdcGroup cold compile");
		Check(cache.stores == 1 && cache.hits == 0, "Step 3B TdcGroup .o stored");
		vt.release_context(cold.context);

		Check(vt.compile_tdc_group_kernel(&req, &warm, err, sizeof(err)), "Step 3B TdcGroup warm .o reload");
		Check(cache.hits == 1 && warm.ir_build_ns == 0 && warm.scatter_init_fn != nullptr,
			  "Step 3B TdcGroup warm .o reload succeeded");

		auto mk_sv = [](const char *s) -> YaapStringView {
			const uint32_t l = static_cast<uint32_t>(std::strlen(s));
			return (l <= 12) ? YaapStringView::MakeInline(s, l) : YaapStringView::MakeExternal(s, l);
		};

		/* 4 test rows covering:
		 *  row 0: standard inline values + -0.0f / -0.0 + BPCHAR "MAIL      " (10B) + VARCHAR "SHORT"
		 *  row 1: wide 128-bit (> INT64_MAX) + quiet/signaling NaNs + BPCHAR "MAIL  " (6B, matches row 0 BPCHAR!) + >12B VARCHAR
		 *  row 2: NULL on col 4 (INT64) and col 9 (VARCHAR) + negative INT16/INT32 + empty string ""
		 *  row 3: +0.0f / +0.0 + 11B inline VARCHAR "ELEVEN_BYTE"
		 */
		const float nan_f1 = std::nanf("1"), nan_f2 = -std::nanf("2");
		const double nan_d1 = std::nan("1"), nan_d2 = -std::nan("2");
		uint8_t c0[4] = {0xAB, 0x01, 0xFF, 0xAB};
		int16_t c1[4] = {-12345, 30000, -1, -12345};
		int32_t c2[4] = {-987654321, 42, -77, -987654321};
		uint32_t c3[4] = {0xDEADBEEFu, 7u, 0u, 0xDEADBEEFu};
		int64_t c4[4] = {-999999999999LL, 123456789LL, 777LL /*NULL*/, -999999999999LL};
		NumericWideInt c5[4] = {
			WideIntFromInt64(-5555555LL),
			MakeWideIntBits(0x123456789ABCDEF0ULL, 0x0000000000000042ULL),
			MakeWideIntBits(0xCAFEBABE00000001ULL, static_cast<uint64_t>(-5LL)),
			WideIntFromInt64(-5555555LL)
		};
		float c6[4] = {-0.0f, nan_f1, 3.25f, +0.0f};
		double c7[4] = {-0.0, nan_d1, -128.5, +0.0};
		YaapStringView c8[4] = {
			mk_sv("MAIL      "),
			mk_sv("FRANCE                   "), /* 25B BPCHAR with trailing spaces */
			mk_sv("   "),                        /* trims to "" (len=0) */
			mk_sv("MAIL")                        /* 4B exact: must hash & match identical to row 0 "MAIL      "! */
		};
		YaapStringView c9[4] = {
			mk_sv("SHORT"),
			mk_sv("EXTERNAL_LONG_VARCHAR_PAYLOAD_12345"),
			mk_sv("IGNORED_NULL"),
			mk_sv("SHORT")
		};
		/* Row 0 and Row 3 have identical logical values across ALL 10 columns (-0.0 == +0.0, "MAIL      " == "MAIL")! */
		uint64_t vm4[1] = {~(uint64_t{1} << 2)}; /* row 2 NULL on col 4 */
		uint64_t vm9[1] = {~(uint64_t{1} << 2)}; /* row 2 NULL on col 9 */

		YaapColumnSliceABI slices[10]{};
		auto bind_flat = [&](int idx, void *ptr, uint64_t *vm) {
			slices[idx].data = reinterpret_cast<uint8_t *>(ptr);
			slices[idx].validity_words = vm;
			slices[idx].flags = (vm == nullptr) ? YAAP_COL_SLICE_FLAG_ALL_VALID : YAAP_COL_SLICE_FLAG_FLAT;
		};
		bind_flat(0, c0, nullptr); bind_flat(1, c1, nullptr);
		bind_flat(2, c2, nullptr); bind_flat(3, c3, nullptr);
		bind_flat(4, c4, vm4);     bind_flat(5, c5, nullptr);
		bind_flat(6, c6, nullptr); bind_flat(7, c7, nullptr);
		bind_flat(8, c8, nullptr); bind_flat(9, c9, vm9);

		/* Compute exact reference hashes */
		uint64_t ref_h[4]{};
		for (int r = 0; r < 4; ++r)
		{
			uint64_t h = 0x9ae16a3b2f90404fULL;
			h = RefHashCombine(h, static_cast<uint64_t>(c0[r]), 0);
			h = RefHashCombine(h, static_cast<uint16_t>(c1[r]), 1);
			h = RefHashCombine(h, static_cast<uint32_t>(c2[r]), 2);
			h = RefHashCombine(h, static_cast<uint64_t>(c3[r]), 3);
			h = RefHashCombine(h, (r == 2) ? 0x9e3779b97f4a7c15ULL : static_cast<uint64_t>(c4[r]), 4);
			const uint64_t w5 = WideIntFitsInt64(c5[r])
				? static_cast<uint64_t>(static_cast<int64_t>(WideIntLow64(c5[r])))
				: RefMix64(WideIntLow64(c5[r]) ^ RefMix64(static_cast<uint64_t>(WideIntHigh64(c5[r]))));
			h = RefHashCombine(h, w5, 5);
			uint32_t b32 = 0; std::memcpy(&b32, &c6[r], 4);
			const uint64_t hf32 = std::isnan(c6[r]) ? 0x7fc00000ULL : (((b32 & 0x7FFFFFFFu) == 0) ? 0ULL : b32);
			h = RefHashCombine(h, hf32, 6);
			uint64_t b64 = 0; std::memcpy(&b64, &c7[r], 8);
			const uint64_t hf64 = std::isnan(c7[r]) ? 0x7ff8000000000000ULL : (((b64 & 0x7FFFFFFFFFFFFFFFULL) == 0) ? 0ULL : b64);
			h = RefHashCombine(h, hf64, 7);
			h = RefHashCombine(h, RefHashStringBytes(c8[r].data(), c8[r].size(), /*trim=*/true), 8);
			h = RefHashCombine(h, (r == 2) ? 0x9e3779b97f4a7c15ULL
										   : RefHashStringBytes(c9[r].data(), c9[r].size(), /*trim=*/false), 9);
			ref_h[r] = RefMix64(h ^ 10ULL);
		}
		Check(ref_h[0] == ref_h[3], "Step 3B reference sanity: row 0 (-0.0, 'MAIL      ') == row 3 (+0.0, 'MAIL')");

		uint64_t jit_h_dense[4]{};
		warm.hash_batch_fn(slices, nullptr, 4, jit_h_dense, nullptr, nullptr, 0, 0, 0);
		for (int r = 0; r < 4; ++r)
			Check(jit_h_dense[r] == ref_h[r], "Step 3B 10-col all-9-kinds bit-identical hash parity");

		/* Test physical selection + inline radix partitioning */
		const uint16_t sel[3] = {3, 1, 2};
		uint64_t jit_h_phys[4]{};
		uint32_t jit_parts[4]{};
		uint16_t part_cnts[8]{};
		warm.hash_batch_fn(slices, sel, 3, jit_h_phys, jit_parts, part_cnts, 61, 7u, /*out_physical=*/1);
		uint16_t sum_cnts = 0;
		for (int p = 0; p < 8; ++p) sum_cnts += part_cnts[p];
		Check(sum_cnts == 3 &&
			  jit_h_phys[3] == ref_h[3] && jit_h_phys[1] == ref_h[1] && jit_h_phys[2] == ref_h[2] &&
			  jit_parts[1] == (static_cast<uint32_t>(ref_h[1] >> 61) & 7u),
			  "Step 3B selection + single-pass radix partition scatter parity");

		/* Test scatter_init_fn + match_fn */
		alignas(8) uint8_t row0_buf[128], row2_buf[128], row1_untouched[128];
		std::memset(row0_buf, 0xCC, 128);
		std::memset(row2_buf, 0xCC, 128);
		std::memset(row1_untouched, 0xAA, 128);

		Check(warm.scatter_init_fn(slices, 0, row0_buf) == 1, "Step 3B scatter_init_fn row 0 inline success");
		Check(warm.scatter_init_fn(slices, 2, row2_buf) == 1, "Step 3B scatter_init_fn row 2 nullable inline success");
		/* Row 1 has >12B strings -> must return -1 WITHOUT modifying row1_untouched! */
		Check(warm.scatter_init_fn(slices, 1, row1_untouched) == -1, "Step 3B scatter_init_fn >12B bailout (-1)");
		for (int b = 0; b < 128; ++b)
			Check(row1_untouched[b] == 0xAA, "Step 3B scatter_init_fn >12B bailout left dst_row_ptr untouched");

		/* Verify aggregate sentinels & validity bits in row0_buf and row2_buf */
		int64_t s_min = 0, s_max = 0;
		TdcStringRef s_str{};
		std::memcpy(&s_min, row0_buf + 88, 8);
		std::memcpy(&s_max, row0_buf + 96, 8);
		std::memcpy(&s_str, row0_buf + 104, 16);
		Check(s_min == INT64_MAX && s_max == INT64_MIN && IsUninitializedTdcStringAgg(s_str),
			  "Step 3B scatter_init_fn initialized MIN/MAX numeric & string aggregate sentinels");
		Check(row0_buf[120] == 0 && row0_buf[121] == 0, "Step 3B row 0 validity bits all valid");
		Check(row2_buf[120] == (1u << 4) && row2_buf[121] == (1u << (9 - 8)),
			  "Step 3B row 2 validity bits marked col 4 and col 9 NULL");

		/* Match row0_buf against row 0 (exact) and row 3 (-0.0 == +0.0 & BPCHAR 'MAIL      ' == 'MAIL')! */
		Check(warm.match_fn(slices, 0, row0_buf) == 1, "Step 3B match_fn row 0 == row0_buf");
		Check(warm.match_fn(slices, 3, row0_buf) == 1, "Step 3B match_fn row 3 (+0.0, 'MAIL') == row0_buf (-0.0, 'MAIL      ')");
		Check(warm.match_fn(slices, 2, row0_buf) == 0, "Step 3B match_fn row 2 != row0_buf");
		Check(warm.match_fn(slices, 2, row2_buf) == 1, "Step 3B match_fn NULL == NULL on row 2");

		/* Construct row1_buf with different signaling NaNs (nan_f2, nan_d2) and >12B TdcStringRef to test NaN==NaN & -1 return */
		alignas(8) uint8_t row1_buf[128]{};
		std::memcpy(row1_buf + 0,  &c0[1], 1);
		std::memcpy(row1_buf + 2,  &c1[1], 2);
		std::memcpy(row1_buf + 4,  &c2[1], 4);
		std::memcpy(row1_buf + 8,  &c3[1], 4);
		std::memcpy(row1_buf + 16, &c4[1], 8);
		std::memcpy(row1_buf + 24, &c5[1], 16);
		std::memcpy(row1_buf + 40, &nan_f2, 4); /* different NaN payload! */
		std::memcpy(row1_buf + 48, &nan_d2, 8); /* different NaN payload! */
		TdcStringRef r1_s8 = TdcStringRef::MakeHeap("FRANCE                   ", 25, 100);
		TdcStringRef r1_s9 = TdcStringRef::MakeHeap("EXTERNAL_LONG_VARCHAR_PAYLOAD_12345", 35, 200);
		std::memcpy(row1_buf + 56, &r1_s8, 16);
		std::memcpy(row1_buf + 72, &r1_s9, 16);
		Check(warm.match_fn(slices, 1, row1_buf) == -1,
			  "Step 3B match_fn matched NaN==NaN + wide INT128 + >12B prefix/len and requested host heap check (-1)");
		/* Mutate prefix of >12B string in row1_buf -> match_fn must reject inline with 0! */
		row1_buf[72 + 4] = 'Z';
		Check(warm.match_fn(slices, 1, row1_buf) == 0,
			  "Step 3B match_fn rejected >12B 4-byte prefix mismatch inline (0)");

		vt.release_context(warm.context);
		vt.set_object_cache_callbacks(nullptr);
	}

	/* ---- 3. Step 3C: Single-Pass Row-Major JoinRightGather + FLOAT64 Join Probe ---- */
	{
		MemObjCache cache;
		YaapJitObjCacheCallbacks cbs{&cache, MemObjCacheLookup, MemObjCacheStore, nullptr, nullptr};
		vt.set_object_cache_callbacks(&cbs);

		/* Build row layout (48B):
		 *   off 0:  INT32
		 *   off 8:  FLOAT64
		 *   off 16: STRING_REF (<=12B inline OR >12B heap)
		 *   off 32: INT128
		 *   off 48: validity byte 0
		 */
		YaapJoinRightGatherColABI gcols[4] = {
			{YAAP_TDC_COL_INT32,      1, (1u << 0), 0, 0, 0,  0, 48},
			{YAAP_TDC_COL_FLOAT64,    1, (1u << 1), 0, 1, 0,  8, 48},
			{YAAP_TDC_COL_STRING_REF, 1, (1u << 2), 0, 2, 0, 16, 48},
			{YAAP_TDC_COL_INT128,     1, (1u << 3), 0, 3, 0, 32, 48}
		};
		YaapJoinRightGatherJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.num_cols = 4;
		req.cols = gcols;

		YaapJoinRightGatherCompileResult cold{}, warm{};
		Check(vt.compile_join_right_gather_kernel(&req, &cold, err, sizeof(err)), "Step 3C JoinRightGather cold compile");
		Check(cache.stores == 1 && cache.hits == 0, "Step 3C JoinRightGather .o stored");
		vt.release_context(cold.context);

		Check(vt.compile_join_right_gather_kernel(&req, &warm, err, sizeof(err)), "Step 3C JoinRightGather warm .o reload");
		Check(cache.hits == 1 && warm.ir_build_ns == 0 && warm.gather_fn != nullptr,
			  "Step 3C JoinRightGather warm .o reload succeeded");

		alignas(8) uint8_t brow0[56]{}, brow1[56]{}, brow2[56]{};
		/* brow0: all valid, inline 8B string "GERMANY!" */
		int32_t b0_i32 = 42; double b0_f64 = 99.5;
		TdcStringRef b0_str = TdcStringRef::MakeInline("GERMANY!", 8);
		NumericWideInt b0_w = MakeWideIntBits(0x1122334455667788ULL, 5ULL);
		std::memcpy(brow0 + 0, &b0_i32, 4); std::memcpy(brow0 + 8, &b0_f64, 8);
		std::memcpy(brow0 + 16, &b0_str, 16); std::memcpy(brow0 + 32, &b0_w, 16);
		brow0[48] = 0u;

		/* brow1: >12B heap string (len=20, offset=64), col 0 NULL (bit 0 set) */
		int32_t b1_i32 = 999; double b1_f64 = -12.25;
		TdcStringRef b1_str = TdcStringRef::MakeHeap("LONG_BUILD_HEAP_STR!", 20, 64);
		NumericWideInt b1_w = WideIntFromInt64(-777);
		std::memcpy(brow1 + 0, &b1_i32, 4); std::memcpy(brow1 + 8, &b1_f64, 8);
		std::memcpy(brow1 + 16, &b1_str, 16); std::memcpy(brow1 + 32, &b1_w, 16);
		brow1[48] = (1u << 0);

		/* brow2: >12B string bytes in slot BUT marked NULL (bit 2 set) -> must NOT appear in out_ext_str_rows! */
		std::memcpy(brow2, brow1, 56);
		brow2[48] = (1u << 2);

		/* Batch of 4 rows written starting at out_row_base = 2:
		 *   b=0: brow0 (inline string)
		 *   b=1: nullptr (unmatched LEFT JOIN row -> all 4 cols NULL!)
		 *   b=2: brow1 (col 0 NULL, col 2 >12B heap string -> ext_str_rows = [2]!)
		 *   b=3: brow2 (col 2 NULL -> NOT in ext_str_rows!)
		 */
		const uint8_t *right_rows[4] = {brow0, nullptr, brow1, brow2};

		int32_t out_c0[8]{};
		double out_c1[8]{};
		YaapStringView out_c2[8]{};
		NumericWideInt out_c3[8]{};
		EvalValidityMask vm[4]; /* starts with all_valid == true! */

		YaapColumnSliceABI outs[4]{};
		outs[0].data = reinterpret_cast<uint8_t *>(out_c0); outs[0].validity_words = vm[0].words;
		outs[1].data = reinterpret_cast<uint8_t *>(out_c1); outs[1].validity_words = vm[1].words;
		outs[2].data = reinterpret_cast<uint8_t *>(out_c2); outs[2].validity_words = vm[2].words;
		outs[3].data = reinterpret_cast<uint8_t *>(out_c3); outs[3].validity_words = vm[3].words;

		uint16_t ext_rows[4]{};
		const uint32_t ext_cnt = warm.gather_fn(right_rows, outs, /*out_row_base=*/2, /*batch_count=*/4, ext_rows);

		Check(ext_cnt == 1 && ext_rows[0] == 2,
			  "Step 3C JoinRightGather recorded ONLY non-null >12B heap string row (b=2)");
		Check(!vm[0].all_valid && !vm[1].all_valid && !vm[2].all_valid && !vm[3].all_valid,
			  "Step 3C JoinRightGather cleared EvalValidityMask::all_valid at offset 256 on NULL writes");
		Check(vm[0].row_is_valid(2) && !vm[0].row_is_valid(3) && !vm[0].row_is_valid(4) && vm[0].row_is_valid(5),
			  "Step 3C col 0 exact validity mask (b=1 nullptr and b=2 col0 null)");
		Check(vm[2].row_is_valid(2) && !vm[2].row_is_valid(3) && vm[2].row_is_valid(4) && !vm[2].row_is_valid(5),
			  "Step 3C col 2 exact validity mask (b=1 nullptr and b=3 col2 null)");
		Check(out_c0[2] == 42 && out_c1[2] == 99.5 && out_c3[2] == b0_w &&
			  out_c2[2].size() == 8 && std::memcmp(out_c2[2].data(), "GERMANY!", 8) == 0,
			  "Step 3C zero-TDC-deref inline 16B TdcStringRef -> YaapStringView & scalar gather parity");
		Check(out_c1[4] == -12.25 && out_c3[4] == b1_w,
			  "Step 3C row b=2 non-null columns gathered accurately");

		if (bench_mode)
		{
			constexpr uint16_t B = 2048;
			std::vector<uint8_t> arena(256 * 64, 0);
			std::vector<const uint8_t *> rptrs(B);
			for (uint16_t i = 0; i < B; ++i)
			{
				uint8_t *rp = arena.data() + ((i * 73u) & 255u) * 64u;
				std::memcpy(rp, brow0, 56);
				rptrs[i] = rp;
			}
			std::vector<int32_t> bc0(B);
			std::vector<double> bc1(B);
			std::vector<YaapStringView> bc2(B);
			std::vector<NumericWideInt> bc3(B);
			EvalValidityMask bvm[4];
			YaapColumnSliceABI bouts[4]{};
			bouts[0].data = reinterpret_cast<uint8_t *>(bc0.data()); bouts[0].validity_words = bvm[0].words;
			bouts[1].data = reinterpret_cast<uint8_t *>(bc1.data()); bouts[1].validity_words = bvm[1].words;
			bouts[2].data = reinterpret_cast<uint8_t *>(bc2.data()); bouts[2].validity_words = bvm[2].words;
			bouts[3].data = reinterpret_cast<uint8_t *>(bc3.data()); bouts[3].validity_words = bvm[3].words;
			std::vector<uint16_t> bext(B);

			constexpr int kIters = 2000;
			const uint64_t t0 = NowNs();
			for (int it = 0; it < kIters; ++it)
				warm.gather_fn(rptrs.data(), bouts, 0, B, bext.data());
			const uint64_t jit_ns = NowNs() - t0;
			const double rows = static_cast<double>(kIters) * B;
			std::printf("[Step 3C] Single-Pass Prefetched JoinRightGather (4 cols incl STRING_REF+INT128, %.1fM rows): %.3f ns/row (%.1f Mrows/s)\n",
						rows / 1e6, jit_ns / rows, rows / (jit_ns / 1e3));
		}

		vt.release_context(warm.context);
		vt.set_object_cache_callbacks(nullptr);

		/* Also verify FLOAT64 (-0.0 == +0.0 and NaN == NaN) in JoinProbe kernel */
		YaapJoinKeyColABI fkey = {YAAP_JOIN_COL_FLOAT64, 0, 0, 0, 0, 0};
		YaapJoinProbeJitRequest jreq{};
		jreq.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jreq.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		jreq.num_keys = 1;
		jreq.num_probe_cols = 1;
		jreq.keys = &fkey;
		YaapJoinProbeJitCompileResult jres{};
		Check(vt.compile_join_probe_kernel(&jreq, &jres, err, sizeof(err)), "Step 3C FLOAT64 JoinProbe compile");

		double p_f64[3] = {-0.0, std::nan("1"), 42.5};
		uint16_t phys3[3] = {0, 1, 2};
		uint64_t jhashes[3]{};
		uint8_t jvalid[3]{};
		YaapColumnSliceABI pslice = {reinterpret_cast<uint8_t *>(p_f64), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0};
		jres.hash_batch_fn(&pslice, phys3, 3, jhashes, jvalid);

		double pos_zero = +0.0, neg_nan = -std::nan("99");
		Check(jhashes[0] == RefMix64(RefHashCombine(0x9ae16a3b2f90404fULL, 0ULL, 0) ^ 1ULL) &&
			  jhashes[1] == RefMix64(RefHashCombine(0x9ae16a3b2f90404fULL, 0x7ff8000000000000ULL, 0) ^ 1ULL),
			  "Step 3C FLOAT64 JoinProbe canonical -0.0 and NaN hash parity");
		Check(jres.match_key_fn(&pslice, 0, reinterpret_cast<const uint8_t *>(&pos_zero), nullptr) == 1 &&
			  jres.match_key_fn(&pslice, 1, reinterpret_cast<const uint8_t *>(&neg_nan), nullptr) == 1 &&
			  jres.match_key_fn(&pslice, 2, reinterpret_cast<const uint8_t *>(&neg_nan), nullptr) == 0,
			  "Step 3C FLOAT64 JoinProbe PG equality (-0.0 == +0.0, NaN == NaN, 42.5 != NaN)");
		vt.release_context(jres.context);
	}
}

/* ============================================================================
 * Step 4 Suite:
 *   1. Step 4C: Prefix-Sort & Top-N PIC JIT (TopNFilterEncode, PrefixEncodeRows<2>,
 *      SortRowCmp across FLOAT64 NaN/-0.0, STRING_REF inline/heap TRIM_SPACES,
 *      NULLS FIRST/LAST, and PIC .o cache round-trip + microbenchmark)
 *   2. Step 4B: Universal 3-Stage 4x-ILP Join Probe across SEMI / LEFT / BUILD_SEMI
 *      with Q21-style inline residual filter (l2.l_suppkey <> l1.l_suppkey)
 *      and skip_matched_bitmap pre-filtering
 * ============================================================================ */
static void
TestStep4PrefixSortAndUniversalJoinSuite(const YaapJitProviderVTable &vt, bool bench_mode)
{
	Check(vt.compile_prefix_sort_kernel != nullptr, "Step 4C compile_prefix_sort_kernel hook populated");
	char err[256] = {0};

	/* ---- 1. Step 4C: Prefix-Sort & Top-N PIC JIT + .o Cache Round-Trip ---- */
	{
		MemObjCache cache;
		YaapJitObjCacheCallbacks cbs{&cache, MemObjCacheLookup, MemObjCacheStore, nullptr, nullptr};
		vt.set_object_cache_callbacks(&cbs);

		/* TDC row layout (40 bytes):
		 *   col 0 @0  : FLOAT64 (revenue DESC NULLS LAST) -> prefix [0..9): 1B null + 8B f64
		 *   col 1 @8  : STRING_REF (BPCHAR ASC NULLS FIRST, TRIM_SPACES) -> prefix [9..16): 1B null + 6B str
		 *   col 2 @24 : INT64 (tiebreak ASC NULLS LAST)
		 *   validity  @32 (1 byte)
		 */
		YaapPrefixKeyABI pkeys[2] = {
			{YAAP_TDC_COL_FLOAT64,    YAAP_TDC_COL_FLAG_NONE,        /*asc=*/0, /*nulls_first=*/0, /*has_null=*/1, /*prefix_off=*/0, /*val_bytes=*/8, 0, /*in_col=*/0, /*null_bit=*/0, /*row_off=*/0},
			{YAAP_TDC_COL_STRING_REF, YAAP_TDC_COL_FLAG_TRIM_SPACES, /*asc=*/1, /*nulls_first=*/1, /*has_null=*/1, /*prefix_off=*/9, /*val_bytes=*/6, 0, /*in_col=*/1, /*null_bit=*/1, /*row_off=*/8}
		};
		/* Top-N 1-word (8B) prefix request on col 0 (FLOAT64 DESC NULLS LAST: 1B null + 7B f64) */
		YaapPrefixKeyABI topn_pkey = {
			YAAP_TDC_COL_FLOAT64, YAAP_TDC_COL_FLAG_NONE, /*asc=*/0, /*nulls_first=*/0, /*has_null=*/1, /*prefix_off=*/0, /*val_bytes=*/7, 0, /*in_col=*/0, /*null_bit=*/0, /*row_off=*/0
		};
		YaapSortCmpKeyABI ckeys[3] = {
			{YAAP_TDC_COL_FLOAT64,    YAAP_TDC_COL_FLAG_NONE,        /*asc=*/0, /*nulls_first=*/0, /*has_null=*/1, 0, /*null_bit=*/0, /*row_off=*/0},
			{YAAP_TDC_COL_STRING_REF, YAAP_TDC_COL_FLAG_TRIM_SPACES, /*asc=*/1, /*nulls_first=*/1, /*has_null=*/1, 0, /*null_bit=*/1, /*row_off=*/8},
			{YAAP_TDC_COL_INT64,      YAAP_TDC_COL_FLAG_NONE,        /*asc=*/1, /*nulls_first=*/0, /*has_null=*/1, 0, /*null_bit=*/2, /*row_off=*/24}
		};

		YaapPrefixSortJitRequest req2{};
		req2.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req2.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req2.n_words = 2;
		req2.row_has_validity = 1;
		req2.emit_topn_filter = 0;
		req2.emit_prefix_encode = 1;
		req2.emit_row_cmp = 1;
		req2.num_in_cols = 2;
		req2.row_width = 40;
		req2.row_validity_offset = 32;
		req2.num_prefix_keys = 2;
		req2.num_cmp_keys = 3;
		req2.prefix_keys = pkeys;
		req2.cmp_keys = ckeys;

		YaapPrefixSortCompileResult cold{}, warm{};
		Check(vt.compile_prefix_sort_kernel(&req2, &cold, err, sizeof(err)), "Step 4C PrefixSort<2> cold compile");
		Check(cache.stores == 1 && cache.hits == 0, "Step 4C PrefixSort<2> .o stored");
		vt.release_context(cold.context);

		Check(vt.compile_prefix_sort_kernel(&req2, &warm, err, sizeof(err)), "Step 4C PrefixSort<2> warm .o reload");
		Check(cache.hits == 1 && warm.ir_build_ns == 0 &&
			  warm.prefix_encode_rows_fn != nullptr && warm.sort_row_cmp_fn != nullptr,
			  "Step 4C PrefixSort<2> warm .o reload skipped LLVM CodeGen");

		/* Build 6 TDC rows + string heap to verify DESC FLOAT64 (NaN > +Inf > 100.0 > +0.0 == -0.0 > -50.0 > NULL)
		 * and ASC BPCHAR TRIM_SPACES + >12B heap tie-break + INT64 tie-break! */
		const char *heap_str_a = "LONG_PREFIX_SHARED_AAA   ";
		const char *heap_str_b = "LONG_PREFIX_SHARED_BBB";
		char heap_buf[128]{};
		std::memcpy(heap_buf + 0, heap_str_a, 25);
		std::memcpy(heap_buf + 32, heap_str_b, 22);

		struct TestSortEntry2 {
			uint64_t prefix[2];
			uint32_t block_idx;
			uint32_t row_idx;
		};
		static_assert(sizeof(TestSortEntry2) == 24, "PrefixSortEntry<2> layout parity");

		alignas(8) uint8_t rows[6 * 40]{};
		auto set_row = [&](int idx, double f64, bool f_null, TdcStringRef sref, bool s_null, int64_t i64) {
			uint8_t *rp = rows + idx * 40;
			std::memcpy(rp + 0, &f64, 8);
			std::memcpy(rp + 8, &sref, 16);
			std::memcpy(rp + 24, &i64, 8);
			rp[32] = static_cast<uint8_t>((f_null ? 1u : 0u) | (s_null ? 2u : 0u));
		};
		/* Expected sorted order (FLOAT64 DESC NULLS LAST, STRING ASC NULLS FIRST TRIM_SPACES, INT64 ASC):
		 *  rank 0 -> row 3: f64 = NaN,   s = "BETA"
		 *  rank 1 -> row 1: f64 = 100.0, s = NULL (NULLS FIRST!)
		 *  rank 2 -> row 4: f64 = 100.0, s = "LONG_PREFIX_SHARED_AAA   " (heap >12B, trims spaces)
		 *  rank 3 -> row 2: f64 = 100.0, s = "LONG_PREFIX_SHARED_BBB"    (heap >12B, > AAA on tie-break!)
		 *  rank 4 -> row 5: f64 = -0.0,  s = "MAIL",     i64 = 10  (-0.0 == +0.0, "MAIL" == "MAIL   ", i64 10 < 20!)
		 *  rank 5 -> row 0: f64 = +0.0,  s = "MAIL   ",  i64 = 20
		 */
		set_row(0, +0.0,            false, TdcStringRef::MakeInline("MAIL   ", 7), false, 20);
		set_row(1, 100.0,           false, TdcStringRef::MakeInline("", 0),        true,  99);
		set_row(2, 100.0,           false, TdcStringRef::MakeHeap(heap_str_b, 22, 32), false, 1);
		set_row(3, std::nan("7"),   false, TdcStringRef::MakeInline("BETA", 4),    false, 1);
		set_row(4, 100.0,           false, TdcStringRef::MakeHeap(heap_str_a, 25, 0),  false, 5);
		set_row(5, -0.0,            false, TdcStringRef::MakeInline("MAIL", 4),    false, 10);

		TestSortEntry2 entries[6]{};
		warm.prefix_encode_rows_fn(rows, heap_buf, nullptr, 6, entries);

		std::sort(entries, entries + 6, [&](const TestSortEntry2 &a, const TestSortEntry2 &b) {
			if (a.prefix[0] != b.prefix[0]) return a.prefix[0] < b.prefix[0];
			if (a.prefix[1] != b.prefix[1]) return a.prefix[1] < b.prefix[1];
			return warm.sort_row_cmp_fn(rows + a.row_idx * 40, heap_buf,
										rows + b.row_idx * 40, heap_buf) < 0;
		});
		const uint32_t expected_order[6] = {3, 1, 4, 2, 5, 0};
		for (int i = 0; i < 6; ++i)
			Check(entries[i].row_idx == expected_order[i],
				  "Step 4C PrefixEncodeRows<2> + SortRowCmp exact total order (NaN, NULLS FIRST, >12B heap, -0.0/+0.0, BPCHAR trim)");

		/* Also verify TopNFilterEncode (1-word 8B prefix screening) */
		YaapPrefixSortJitRequest req_topn{};
		req_topn.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req_topn.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req_topn.n_words = 1;
		req_topn.emit_topn_filter = 1;
		req_topn.num_in_cols = 1;
		req_topn.num_prefix_keys = 1;
		req_topn.prefix_keys = &topn_pkey;

		YaapPrefixSortCompileResult topn_res{};
		Check(vt.compile_prefix_sort_kernel(&req_topn, &topn_res, err, sizeof(err)) &&
			  topn_res.topn_filter_encode_fn != nullptr,
			  "Step 4C TopNFilterEncode compile");

		double topn_vals[5] = {10.0, 500.0, -25.0, 250.0, 999.0};
		uint64_t topn_vm[1] = {~(uint64_t{1} << 4)}; /* row 4 (999.0) is NULL -> DESC NULLS LAST => worst prefix! */
		YaapColumnSliceABI topn_slice = {
			reinterpret_cast<uint8_t *>(topn_vals), topn_vm, nullptr, YAAP_COL_SLICE_FLAG_FLAT, 0, 0
		};
		uint16_t out_idx[5]{};
		uint64_t out_w0[5]{};
		/* Unbounded pass (UINT64_MAX): all 5 rows survive; row 1 (500.0) < row 3 (250.0) < row 0 (10.0) < row 2 (-25.0) < row 4 (NULL) */
		uint32_t surv = topn_res.topn_filter_encode_fn(&topn_slice, nullptr, 5, UINT64_MAX, out_idx, out_w0);
		Check(surv == 5 && out_w0[1] < out_w0[3] && out_w0[3] < out_w0[0] && out_w0[0] < out_w0[2] && out_w0[2] < out_w0[4],
			  "Step 4C TopNFilterEncode monotonic big-endian DESC NULLS LAST prefix ordering");
		/* Now set bound_w0 = out_w0[3] (250.0): only row 1 (500.0) and row 3 (250.0) should survive! */
		const uint64_t bound_250 = out_w0[3];
		surv = topn_res.topn_filter_encode_fn(&topn_slice, nullptr, 5, bound_250, out_idx, out_w0);
		Check(surv == 2 && out_idx[0] == 1 && out_idx[1] == 3,
			  "Step 4C TopNFilterEncode pruned rows worse than heap bound (incl NULLS LAST)");

		if (bench_mode)
		{
			constexpr uint16_t N = 2048;
			std::vector<double> bv(N);
			for (uint16_t i = 0; i < N; ++i) bv[i] = static_cast<double>((i * 97) % 10000);
			YaapColumnSliceABI bslice = {reinterpret_cast<uint8_t *>(bv.data()), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0};
			/* Top-10 bound ~ top 1% */
			std::vector<uint16_t> bidx(N);
			std::vector<uint64_t> bw0(N);
			topn_res.topn_filter_encode_fn(&bslice, nullptr, N, UINT64_MAX, bidx.data(), bw0.data());
			std::vector<uint64_t> sorted_w0(bw0);
			std::sort(sorted_w0.begin(), sorted_w0.end());
			const uint64_t tight_bound = sorted_w0[20];

			constexpr int kIters = 5000;
			uint64_t kept_sum = 0;
			const uint64_t t0 = NowNs();
			for (int it = 0; it < kIters; ++it)
				kept_sum += topn_res.topn_filter_encode_fn(&bslice, nullptr, N, tight_bound, bidx.data(), bw0.data());
			const uint64_t dt = NowNs() - t0;
			const double total_rows = static_cast<double>(kIters) * N;
			std::printf("[Step 4C] TopNFilterEncode FLOAT64 DESC (~1%% survivor rate, %.1fM rows, kept=%llu): %.3f ns/row (%.1f Mrows/s)\n",
						total_rows / 1e6, static_cast<unsigned long long>(kept_sum),
						dt / total_rows, total_rows / (dt / 1e3));
		}

		vt.release_context(topn_res.context);
		vt.release_context(warm.context);
		vt.set_object_cache_callbacks(nullptr);
	}

	/* ---- 2. Step 4B: Universal 3-Stage Join Probe (SEMI / LEFT / BUILD_SEMI + Residual Filter) ---- */
	{
		/* Build table: 3 rows with key = l_orderkey (INT32 @0) and payload = l_suppkey (INT32 @0):
		 *   build 0: orderkey=100, suppkey=10
		 *   build 1: orderkey=100, suppkey=20
		 *   build 2: orderkey=200, suppkey=30
		 * Residual filter (Q21-like): probe.l_suppkey (col 1) <> build.l_suppkey (@0)
		 */
		int32_t b_keys[3] = {100, 100, 200};
		int32_t b_pay[3]  = { 10,  20,  30};
		const uint8_t *seg_bases[2] = {
			reinterpret_cast<const uint8_t *>(b_keys),
			reinterpret_cast<const uint8_t *>(b_pay)
		};
		uint64_t key_refs[3] = {(uint64_t{0} << 32) | 0u, (uint64_t{4} << 32) | 0u, (uint64_t{8} << 32) | 0u};
		uint64_t row_refs[3] = {(uint64_t{0} << 32) | 1u, (uint64_t{4} << 32) | 1u, (uint64_t{8} << 32) | 1u};

		const uint64_t h100 = RefMix64(RefHashCombine(0x9ae16a3b2f90404fULL, 100u, 0) ^ 1ULL);
		const uint64_t h200 = RefMix64(RefHashCombine(0x9ae16a3b2f90404fULL, 200u, 0) ^ 1ULL);
		uint32_t bucket_offsets[1] = {0};
		uint32_t bucket_masks[1]   = {7};
		uint32_t heads[8];
		std::memset(heads, 0xFF, sizeof(heads));
		uint16_t salts[3] = {
			static_cast<uint16_t>(h100 >> 48),
			static_cast<uint16_t>(h100 >> 48),
			static_cast<uint16_t>(h200 >> 48)
		};
		uint32_t links[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
		/* Chain build 0 -> build 1 into bucket(h100), build 2 into bucket(h200) */
		const uint32_t bkt100 = static_cast<uint32_t>(h100) & 7u;
		const uint32_t bkt200 = static_cast<uint32_t>(h200) & 7u;
		heads[bkt100] = 0;
		links[0] = 1;
		links[1] = UINT32_MAX;
		if (bkt200 == bkt100) { links[1] = 2; } else { heads[bkt200] = 2; }

		YaapJoinHashTableABI ht{};
		ht.bucket_offsets = bucket_offsets;
		ht.bucket_masks = bucket_masks;
		ht.batch_heads = heads;
		ht.salts = salts;
		ht.links = links;
		ht.key_refs_u64 = key_refs;
		ht.segment_bases = seg_bases;
		ht.partition_mask = 1ULL;
		ht.partition_shift = 63;
		ht.partition_mask32 = 0;
		ht.batch_row_count = 3;
		ht.segment_count = 2;
		ht.row_refs_u64 = row_refs;

		YaapJoinKeyColABI jkey = {YAAP_JOIN_COL_INT32, 0, 0, 0, 0, 0};
		YaapJoinResidualFilterABI jflt = {YAAP_MICRO_CMP_NE, YAAP_JOIN_COL_INT32, 1, 0, 0, 0};

		/* Probe rows (4 rows, all-valid dense fast path):
		 *   row 0: orderkey=100, suppkey=10 -> build 0 fails (10==10), build 1 matches (10<>20)!
		 *   row 1: orderkey=200, suppkey=30 -> build 2 fails (30==30) -> NO match!
		 *   row 2: orderkey=100, suppkey=99 -> BOTH build 0 (99<>10) and build 1 (99<>20) match!
		 *   row 3: orderkey=999, suppkey=10 -> bucket miss -> NO match!
		 */
		int32_t p_okey[4] = {100, 200, 100, 999};
		int32_t p_skey[4] = { 10,  30,  99,  10};
		YaapColumnSliceABI pcols[2] = {
			{reinterpret_cast<uint8_t *>(p_okey), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0},
			{reinterpret_cast<uint8_t *>(p_skey), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0}
		};
		uint16_t phys4[4] = {0, 1, 2, 3};

		auto compile_mode = [&](uint8_t mode) {
			YaapJoinProbeJitRequest req{};
			req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
			req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
			req.probe_mode = mode;
			req.num_keys = 1;
			req.num_filters = 1;
			req.num_probe_cols = 2;
			req.keys = &jkey;
			req.filters = &jflt;
			YaapJoinProbeJitCompileResult res{};
			Check(vt.compile_join_probe_kernel(&req, &res, err, sizeof(err)) &&
				  res.probe_batch_fn != nullptr,
				  "Step 4B universal probe_batch_fn compile");
			return res;
		};

		/* Test SEMI mode: row 0 matches (build 1), row 1 misses, row 2 matches ONCE (short-circuits!), row 3 misses */
		{
			auto res = compile_mode(YAAP_JOIN_PROBE_MODE_SEMI);
			uint16_t out_p[8]{}; uint32_t out_b[8]{}; uint16_t consumed = 0, rsalt = 0; uint32_t rbuild = UINT32_MAX;
			int32_t n = res.probe_batch_fn(pcols, phys4, 4, &ht, 8, out_p, out_b, &consumed, &rbuild, &rsalt);
			Check(n == 2 && consumed == 4 && out_p[0] == 0 && out_b[0] == 1 && out_p[1] == 2 && out_b[1] == 0,
				  "Step 4B SEMI probe_batch_fn with Q21 residual <> filter short-circuited accurately");
			vt.release_context(res.context);
		}

		/* Test LEFT mode: row 0 -> (0,1), row 1 -> (1,UINT32_MAX), row 2 -> (2,0),(2,1), row 3 (NULL) -> (3,UINT32_MAX) */
		{
			auto res = compile_mode(YAAP_JOIN_PROBE_MODE_LEFT);
			uint16_t out_p[8]{}; uint32_t out_b[8]{}; uint16_t consumed = 0, rsalt = 0; uint32_t rbuild = UINT32_MAX;
			int32_t n = res.probe_batch_fn(pcols, phys4, 4, &ht, 8, out_p, out_b, &consumed, &rbuild, &rsalt);
			Check(n == 5 && consumed == 4 &&
				  out_p[0] == 0 && out_b[0] == 1 &&
				  out_p[1] == 1 && out_b[1] == UINT32_MAX &&
				  out_p[2] == 2 && out_b[2] == 0 &&
				  out_p[3] == 2 && out_b[3] == 1 &&
				  out_p[4] == 3 && out_b[4] == UINT32_MAX,
				  "Step 4B LEFT probe_batch_fn emitted exact matched + UINT32_MAX unmatched rows");
			vt.release_context(res.context);
		}

		/* Test BUILD_SEMI mode with skip_matched_bitmap (build row 1 pre-marked as already matched!) */
		{
			uint32_t skip_bm[1] = {(1u << 1)}; /* build 1 already matched */
			ht.skip_matched_bitmap = skip_bm;
			auto res = compile_mode(YAAP_JOIN_PROBE_MODE_BUILD_SEMI);
			uint16_t out_p[8]{}; uint32_t out_b[8]{}; uint16_t consumed = 0, rsalt = 0; uint32_t rbuild = UINT32_MAX;
			int32_t n = res.probe_batch_fn(pcols, phys4, 4, &ht, 8, out_p, out_b, &consumed, &rbuild, &rsalt);
			/* Row 0 skipped build 1 (already matched) and rejected build 0 (10==10); Row 2 skipped build 1 and emitted build 0! */
			Check(n == 1 && consumed == 4 && out_p[0] == 2 && out_b[0] == 0,
				  "Step 4B BUILD_SEMI probe_batch_fn skipped pre-matched build bits in skip_matched_bitmap");
			vt.release_context(res.context);
		}
	}
}

/* ============================================================================
 * Step 5 Suite:
 *   1. Step 5A: Write-once DecimalSumStateOps::WriteFinite parity on unzeroed
 *      dirty bypass memory (positive, negative, 128-bit wide values + Combine)
 *   2. Step 5B: Unified Key+Payload Single-Stream Hash Join Build->Probe->Gather
 *      (TdcGroup ScatterInit -> JoinProbe probe_batch_fn -> JoinRightGather
 *       on a single shared 48-byte row buffer with unified validity offset)
 * ============================================================================ */
static void
TestStep5WriteOnceBypassAndUnifiedJoinSuite(const YaapJitProviderVTable &vt)
{
	char err[256] = {0};

	/* ---- 1. Step 5A: DecimalSumStateOps::WriteFinite on dirty unzeroed memory ---- */
	{
		const NumericWideInt samples[5] = {
			WideIntFromInt64(0),
			WideIntFromInt64(123456789012345LL),
			WideIntFromInt64(-987654321098765LL),
			MakeWideIntBits(0xFEDCBA9876543210ULL, 0x0000000000001234ULL),
			-MakeWideIntBits(0x1122334455667788ULL, 0x0000000000000077ULL)
		};

		alignas(8) uint8_t accum_write[32]{};
		alignas(8) uint8_t accum_ref[32]{};

		for (int i = 0; i < 5; ++i)
		{
			alignas(8) uint8_t dirty_state[32];
			alignas(8) uint8_t zero_state[32]{};
			std::memset(dirty_state, 0xA5, sizeof(dirty_state));

			agg_kernels::DecimalSumStateOps::WriteFinite(dirty_state, samples[i], 1);
			agg_kernels::DecimalSumStateOps::AddFinite(zero_state, samples[i], 1);

			Check(std::memcmp(dirty_state, zero_state, 32) == 0,
				  "Step 5A DecimalSumStateOps::WriteFinite on dirty memory matches zero+AddFinite 1:1");

			agg_kernels::DecimalSumStateOps::Combine(accum_write, dirty_state);
			agg_kernels::DecimalSumStateOps::Combine(accum_ref, zero_state);
		}
		Check(std::memcmp(accum_write, accum_ref, 32) == 0,
			  "Step 5A Combined DecimalSumStateOps::WriteFinite states match reference");
	}

	/* ---- 2. Step 5B: Unified Single-Stream Key+Payload Scatter -> Probe -> Gather ---- */
	{
		/* Unified 48B build row layout:
		 *   col 0 @0  : INT32      (key 0)
		 *   col 1 @8  : INT64      (key 1)
		 *   col 2 @16 : FLOAT64    (non-key payload + residual filter)
		 *   col 3 @24 : STRING_REF (non-key payload <=12B inline)
		 *   validity  @40 (1 byte; shared by key_layout and payload_layout!)
		 */
		YaapTdcGroupColABI scols[4] = {
			{YAAP_TDC_COL_INT32,      YAAP_TDC_COL_FLAG_NONE, 0, 0, 0,  0},
			{YAAP_TDC_COL_INT64,      YAAP_TDC_COL_FLAG_NONE, 1, 1, 0,  8},
			{YAAP_TDC_COL_FLOAT64,    YAAP_TDC_COL_FLAG_NONE, 2, 2, 0, 16},
			{YAAP_TDC_COL_STRING_REF, YAAP_TDC_COL_FLAG_NONE, 3, 3, 0, 24}
		};
		YaapTdcGroupJitRequest sreq{};
		sreq.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		sreq.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		sreq.row_has_validity = 1;
		sreq.can_scatter_init = 1;
		sreq.row_width = 48;
		sreq.row_validity_offset = 40;
		sreq.num_cols = 4;
		sreq.num_in_cols = 4;
		sreq.cols = scols;

		YaapTdcGroupCompileResult sres{};
		Check(vt.compile_tdc_group_kernel(&sreq, &sres, err, sizeof(err)) &&
			  sres.scatter_init_fn != nullptr,
			  "Step 5B unified 4-col build scatter_init_fn compile");

		int32_t bk0[2] = {77, 88};
		int64_t bk1[2] = {5000LL, 6000LL};
		double  bp2[2] = {12.5, 99.0};
		YaapStringView bp3[2] = {
			YaapStringView::MakeInline("UNIFIED_A", 9),
			YaapStringView::MakeInline("UNIFIED_B", 9)
		};
		uint64_t vm_bp3[1] = {0x1ULL}; /* row 1 col 3 (STRING_REF) is NULL -> bit 3 set at validity @40 */
		YaapColumnSliceABI bslices[4] = {
			{reinterpret_cast<uint8_t *>(bk0), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0},
			{reinterpret_cast<uint8_t *>(bk1), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0},
			{reinterpret_cast<uint8_t *>(bp2), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0},
			{reinterpret_cast<uint8_t *>(bp3), vm_bp3,  nullptr, YAAP_COL_SLICE_FLAG_FLAT,      0, 0}
		};

		/* Single unzeroed segment buffer holding both keys AND payload */
		alignas(8) uint8_t unified_seg[2 * 48];
		std::memset(unified_seg, 0xEE, sizeof(unified_seg));
		Check(sres.scatter_init_fn(bslices, 0, unified_seg + 0) == 1 &&
			  sres.scatter_init_fn(bslices, 1, unified_seg + 48) == 1,
			  "Step 5B scatter_init_fn wrote unified key+payload rows into unzeroed segment");

		/* Compile JoinProbe against unified build_key_validity_offset == build_row_validity_offset == 40 */
		YaapJoinKeyColABI jkeys[2] = {
			{YAAP_JOIN_COL_INT32, 0, 0, 0, 0, 0},
			{YAAP_JOIN_COL_INT64, 0, 1, 1, 0, 8}
		};
		YaapJoinResidualFilterABI jflt = {
			YAAP_MICRO_CMP_LT, YAAP_JOIN_COL_FLOAT64, 2, 2, 0, 16
		};
		YaapJoinProbeJitRequest preq{};
		preq.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		preq.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		preq.probe_mode = YAAP_JOIN_PROBE_MODE_INNER;
		preq.build_key_has_validity = 1;
		preq.build_row_has_validity = 1;
		preq.build_key_validity_offset = 40;
		preq.build_row_validity_offset = 40;
		preq.num_keys = 2;
		preq.num_filters = 1;
		preq.num_probe_cols = 3;
		preq.keys = jkeys;
		preq.filters = &jflt;

		YaapJoinProbeJitCompileResult pres{};
		Check(vt.compile_join_probe_kernel(&preq, &pres, err, sizeof(err)) &&
			  pres.probe_batch_fn != nullptr,
			  "Step 5B unified JoinProbe compile");

		const uint64_t h0 = RefMix64(RefHashCombine(RefHashCombine(0x9ae16a3b2f90404fULL, 77u, 0), 5000ULL, 1) ^ 2ULL);
		const uint64_t h1 = RefMix64(RefHashCombine(RefHashCombine(0x9ae16a3b2f90404fULL, 88u, 0), 6000ULL, 1) ^ 2ULL);
		uint32_t boff[1] = {0}, bmask[1] = {7}, heads[8];
		std::memset(heads, 0xFF, sizeof(heads));
		uint16_t salts[2] = {static_cast<uint16_t>(h0 >> 48), static_cast<uint16_t>(h1 >> 48)};
		uint32_t links[2] = {UINT32_MAX, UINT32_MAX};
		heads[static_cast<uint32_t>(h0) & 7u] = 0;
		if ((static_cast<uint32_t>(h1) & 7u) == (static_cast<uint32_t>(h0) & 7u))
			links[0] = 1;
		else
			heads[static_cast<uint32_t>(h1) & 7u] = 1;

		/* key_refs_u64 and row_refs_u64 are IDENTICAL (single stream!) */
		uint64_t unified_refs[2] = {(uint64_t{0} << 32) | 0u, (uint64_t{48} << 32) | 0u};
		const uint8_t *seg_bases[1] = {unified_seg};
		YaapJoinHashTableABI ht{};
		ht.bucket_offsets = boff;
		ht.bucket_masks = bmask;
		ht.batch_heads = heads;
		ht.salts = salts;
		ht.links = links;
		ht.key_refs_u64 = unified_refs;
		ht.row_refs_u64 = unified_refs;
		ht.segment_bases = seg_bases;
		ht.partition_mask = 1ULL;
		ht.partition_shift = 63;
		ht.partition_mask32 = 0;
		ht.batch_row_count = 2;
		ht.segment_count = 1;

		int32_t pk0[2] = {77, 88};
		int64_t pk1[2] = {5000LL, 6000LL};
		double  pf2[2] = {5.0, 50.0}; /* both < build (12.5 and 99.0), AND row 1 has bit 3 NULL which must NOT poison key bits 0,1 or filter bit 2! */
		YaapColumnSliceABI pslices[3] = {
			{reinterpret_cast<uint8_t *>(pk0), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0},
			{reinterpret_cast<uint8_t *>(pk1), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0},
			{reinterpret_cast<uint8_t *>(pf2), nullptr, nullptr, YAAP_COL_SLICE_FLAG_ALL_VALID, 0, 0}
		};
		uint16_t phys2[2] = {0, 1}, out_p[4]{}, consumed = 0, rsalt = 0;
		uint32_t out_b[4]{}, rbuild = UINT32_MAX;
		int32_t nm = pres.probe_batch_fn(pslices, phys2, 2, &ht, 4, out_p, out_b, &consumed, &rbuild, &rsalt);
		Check(nm == 2 && out_b[0] == 0 && out_b[1] == 1,
			  "Step 5B unified key+payload probe matched both rows without false NULL rejection from non-key validity bits");

		/* Gather non-key payload columns (col 2 FLOAT64 @16, col 3 STRING_REF @24) from the exact same unified rows */
		YaapJoinRightGatherColABI gcols[2] = {
			{YAAP_TDC_COL_FLOAT64,    1, (1u << 2), 0, 0, 0, 16, 40},
			{YAAP_TDC_COL_STRING_REF, 1, (1u << 3), 0, 1, 0, 24, 40}
		};
		YaapJoinRightGatherJitRequest greq{};
		greq.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		greq.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		greq.num_cols = 2;
		greq.cols = gcols;
		YaapJoinRightGatherCompileResult gres{};
		Check(vt.compile_join_right_gather_kernel(&greq, &gres, err, sizeof(err)), "Step 5B JoinRightGather compile");

		const uint8_t *matched_ptrs[2] = {
			unified_seg + (unified_refs[out_b[0]] >> 32),
			unified_seg + (unified_refs[out_b[1]] >> 32)
		};
		double out_f64[2]{};
		YaapStringView out_sv[2]{};
		EvalValidityMask gvm[2];
		YaapColumnSliceABI gouts[2] = {
			{reinterpret_cast<uint8_t *>(out_f64), gvm[0].words, nullptr, 0, 0, 0},
			{reinterpret_cast<uint8_t *>(out_sv),  gvm[1].words, nullptr, 0, 0, 0}
		};
		uint16_t ext_rows[2]{};
		Check(gres.gather_fn(matched_ptrs, gouts, 0, 2, ext_rows) == 0,
			  "Step 5B unified JoinRightGather zero external strings");
		Check(out_f64[0] == 12.5 && out_f64[1] == 99.0 &&
			  gvm[1].row_is_valid(0) && !gvm[1].row_is_valid(1) &&
			  out_sv[0].size() == 9 && std::memcmp(out_sv[0].data(), "UNIFIED_A", 9) == 0,
			  "Step 5B unified JoinRightGather exact payload values & validity bits");

		vt.release_context(gres.context);
		vt.release_context(pres.context);
		vt.release_context(sres.context);
	}
}

/* ============================================================================
 * Code-Review Hardening Regression Suite:
 *   1. P0 Regression: LoweredExprJitPlan::may_produce_null detection for
 *      CASE WHEN without ELSE (YAAP_MICRO_CONST_NULL) on flat all-valid inputs,
 *      verifying implicit ELSE NULL rows clear output validity bits instead of
 *      silently emitting 0 via dense_nonnull_fn.
 *   2. P2 Regression: yaap_jit_hash_deform_request deterministically ignores
 *      dirty compiler alignment padding bytes in YaapJitLayoutInfo,
 *      YaapJitAttMeta, and YaapJitTargetMeta.
 * ============================================================================ */
static void
TestReviewHardeningRegressionSuite(const YaapJitProviderVTable &vt)
{
	char err[256] = {0};

	/* ---- 1. P0 Regression: CASE WHEN (no ELSE) on flat non-null inputs ---- */
	{
		ExprProgram prog;
		/* Build: out_slot 2 = CASE WHEN col0 (INT64) > 25 THEN col1 (INT64) END */
		const LogicalType i64_ty = LogicalType::Bigint();
		const LogicalType bool_ty = LogicalType::Boolean();
		const uint16_t s_c25  = kExprScratchSlotBase + 0;
		const uint16_t s_cond = kExprScratchSlotBase + 1;

		BoundFunction bf;
		bf.provider = FunctionProviderKind::NATIVE;
		bf.native_kernel_id = NativeKernelId::kCmpI64;
		bf.kernel_hash = static_cast<uint64_t>(NativeKernelId::kCmpI64) + 1u;
		bf.signature.return_type = bool_ty;
		const uint16_t cmp_fb_idx = prog.AddFuncBinding(bf);

		SerializedExprStep st{};
		st.kind = StepKind::MASK_CASE_BEGIN;
		st.out = MakeStepOperand(2, i64_ty);
		prog.AppendStep(st);

		st = {};
		st.kind = StepKind::CONST_INT64;
		st.imm_u64 = 25ULL;
		st.out = MakeStepOperand(s_c25, i64_ty);
		prog.AppendStep(st);

		st = {};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = cmp_fb_idx;
		st.n_args = 2;
		st.inline_args[0] = MakeStepOperand(0, i64_ty);
		st.inline_args[1] = MakeStepOperand(s_c25, i64_ty);
		st.bind_data = KernelBindData::Cmp(CmpKind::GT);
		st.out = MakeStepOperand(s_cond, bool_ty);
		prog.AppendStep(st);

		st = {};
		st.kind = StepKind::MASK_CASE_THEN;
		st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(s_cond, bool_ty);
		st.out = MakeStepOperand(2, i64_ty);
		prog.AppendStep(st);

		st = {};
		st.kind = StepKind::MASK_CASE_COMMIT_BRANCH;
		st.n_args = 1;
		st.inline_args[0] = MakeStepOperand(1, i64_ty);
		st.out = MakeStepOperand(2, i64_ty);
		prog.AppendStep(st);

		st = {};
		st.kind = StepKind::MASK_CASE_END;
		st.out = MakeStepOperand(2, i64_ty);
		prog.AppendStep(st);

		prog.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(prog.steps.size()), 2, 0, 0});

		LoweredExprJitPlan plan = LowerExprProgramForJit(prog, /*is_select=*/false);
		Check(plan.eligible && plan.may_produce_null,
			  "P0 Regression: LoweredExprJitPlan marks CASE WHEN without ELSE as may_produce_null");

		const YaapPicMicroProgramRequest req = plan.MakeRequest(YAAP_JIT_OPT_LIGHT_O1);
		YaapPicMicroCompileResult res{};
		Check(vt.compile_pic_micro_kernel(&req, &res, err, sizeof(err)) &&
			  res.general_fn != nullptr,
			  "P0 Regression: CASE WHEN without ELSE micro-kernel compile");

		DataChunk<kDefaultChunkCapacity> chunk;
		chunk.count = 4;
		int64_t *col0 = chunk.int64_col(0);
		int64_t *col1 = chunk.int64_col(1);
		col0[0] = 10; col0[1] = 30; col0[2] = 25; col0[3] = 99;
		col1[0] = 1000; col1[1] = 2000; col1[2] = 3000; col1[3] = 4000;

		/* Even though all inputs are FLAT | ALL_VALID, plan.may_produce_null forces
		 * general_fn + BindWriteFlatColumnSlice(..., with_writable_validity=true)
		 * so rows 0 and 2 become NULL (with EvalValidityMask::all_valid == false), NOT 0! */
		const bool all_dense_nonnull = !chunk.has_selection && !plan.may_produce_null;
		Check(!all_dense_nonnull, "P0 Regression: all_dense_nonnull disabled when plan.may_produce_null");

		YaapColumnSliceABI in_slices[2] = {
			BindReadColumnSlice(chunk, 0),
			BindReadColumnSlice(chunk, 1)
		};
		YaapColumnSliceABI out_slice = BindWriteFlatColumnSlice(
			chunk, 2, PhysicalType::INT64, /*with_writable_validity=*/!all_dense_nonnull);
		YaapJitErrorSlotABI err_slot{};
		YaapJitRuntimeContext jctx{};
		jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		jctx.error_slot = &err_slot;
		uint16_t out_cnt = 0;
		const int32_t exec_st = res.general_fn(&jctx, in_slices, &out_slice, nullptr, nullptr, 4, &out_cnt);
		EvalValidityMask *out_vm = const_cast<EvalValidityMask *>(chunk.try_col(2)->try_validity());
		Check(out_vm != nullptr, "P0 Regression: output column has writable validity mask");
		out_vm->recompute_all_valid(chunk.count);

		const int64_t *out2 = chunk.try_int64_col(2);
		Check(exec_st == YAAP_JIT_STATUS_OK && out_cnt == 4 && out2 != nullptr,
			  "P0 Regression: general_fn succeeded on 4 rows");
		Check(!out_vm->is_all_valid() &&
			  chunk.is_null(2, 0) && !chunk.is_null(2, 1) &&
			  chunk.is_null(2, 2) && !chunk.is_null(2, 3) &&
			  out2[1] == 2000 && out2[3] == 4000,
			  "P0 Regression: implicit ELSE NULL rows marked NULL instead of 0");

		vt.release_context(res.context);
	}

	/* ---- 2. P2 Regression: Padding-immune deform request hashing ---- */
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
			/* intentionally leave t->_pad dirty! */
			t->fixed_byte_len = 0;
			t->numeric_prec = 15;
			t->numeric_scale = 2;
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

		Check(yaap_jit_hash_deform_request(&req_a) == yaap_jit_hash_deform_request(&req_b),
			  "P2 Regression: yaap_jit_hash_deform_request immune to dirty struct padding bytes");
	}
}

}  // namespace

int
main(int argc, char **argv)
{
	std::string provider_path = "./yaap_llvmjit.dylib";
	bool bench_mode = false;
	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--bench") == 0)
			bench_mode = true;
		else
			provider_path = argv[i];
	}

	void *dl = dlopen(provider_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	Check(dl != nullptr, "dlopen yaap_llvmjit provider");
	auto init_fn = reinterpret_cast<YaapJitProviderInitFn>(dlsym(dl, YAAP_JIT_PROVIDER_INIT_SYMBOL));
	Check(init_fn != nullptr, "dlsym YaapJitProviderInit");

	YaapJitProviderVTable vt{};
	char err[256] = {0};
	Check(init_fn(&vt, err, sizeof(err)), "YaapJitProviderInit");
	Check(vt.compile_pic_micro_kernel != nullptr &&
		  vt.compile_agg_kernel != nullptr &&
		  vt.compile_join_probe_kernel != nullptr,
		  "All Phase 1-3 provider hooks populated");

	RunPhase1TestAndBench(vt, bench_mode);
	RunPhase2TestAndBench(vt, bench_mode);
	RunPhase3TestAndBench(vt, bench_mode);
	TestPhase5PicObjectCache(vt, bench_mode);
	TestStep1HardeningSuite(vt);
	TestStep2FusedPreAggSuite(vt, bench_mode);
	TestStep3DeformTdcAndJoinGatherSuite(vt, bench_mode);
	TestStep4PrefixSortAndUniversalJoinSuite(vt, bench_mode);
	TestStep5WriteOnceBypassAndUnifiedJoinSuite(vt);
	TestReviewHardeningRegressionSuite(vt);

	/* Phase 4: Verify zero live tracked modules after all releases */
	YaapJitEngineStats stats{};
	vt.get_engine_stats(&stats);
	Check(stats.lljit_init_count == 1, "Singleton LLJIT initialized exactly once");
	Check(stats.live_tracked_modules == 0, "Zero ResourceTracker module leaks across Phases 1-3");
	std::printf("[Phase 4] EngineStats: lljit_inits=%llu total_compiled=%llu live=%llu evicted=%llu\n",
				static_cast<unsigned long long>(stats.lljit_init_count),
				static_cast<unsigned long long>(stats.total_modules_compiled),
				static_cast<unsigned long long>(stats.live_tracked_modules),
				static_cast<unsigned long long>(stats.evicted_modules));

	vt.shutdown();
	dlclose(dl);
	std::printf("ALL PHASES 1-4 UNIT VERIFICATION PASSED\n");
	return 0;
}
