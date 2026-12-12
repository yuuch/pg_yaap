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
	YaapStringView sv = YaapStringView::MakeInline(p + 1, len);
	std::memcpy(dst, &sv, sizeof(sv));
}
static void DummyStrOwnedB(const char *p, void *dst, void *)
{
	++g_deform_helper_b_calls;
	const uint32_t len = static_cast<uint32_t>(static_cast<uint8_t>(p[0]) >> 1) - 1u;
	YaapStringView sv = YaapStringView::MakeInline(p + 1, len);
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

		Check(g_deform_helper_a_calls == 0 && g_deform_helper_b_calls == 1,
			  "Step 1 Reloaded PIC Deform .o resolved external helper symbols to helpers_b (zero baked pointers!)");
		Check(out_c0[0] == 12345 && out_c1[0].size() == 5 && std::memcmp(out_c1[0].data(), "HELLO", 5) == 0,
			  "Step 1 Reloaded PIC Deform .o decoded exact tuple payload");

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
