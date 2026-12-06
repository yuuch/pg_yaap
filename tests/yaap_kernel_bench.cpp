#include "kernel_bench_util.hpp"

#include <cstdio>

using namespace yaap::core;
using namespace kernel_bench_util;

int
main()
{
	std::printf("=== pg_yaap Kernel Microbenchmark (batch_size=%u, runtime_multiversion=%s) ===\n",
				static_cast<unsigned>(kBenchCap),
				kHasRuntimeSimdMultiversion ? "on" : "off");

	BenchEvalBatchArena arena;
	EvalCtx ctx{};
	EvalBatch batch{};
	batch.physical_count = kBenchCap;
	batch.arena = &arena;

	int32_t *i32a = arena.EnsureInt32Slot(0);
	int32_t *i32b = arena.EnsureInt32Slot(1);
	int64_t *i64a = arena.EnsureInt64Slot(2);
	int64_t *i64b = arena.EnsureInt64Slot(3);
	double *f64a = arena.EnsureDoubleSlot(4);
	double *f64b = arena.EnsureDoubleSlot(5);
	int32_t *ba = arena.EnsureInt32Slot(6);
	arena.EnsureInt32Slot(7);
	arena.EnsureInt64Slot(8);
	arena.EnsureDoubleSlot(9);

	for (uint16_t i = 0; i < kBenchCap; ++i)
	{
		i32a[i] = static_cast<int32_t>((i * 13) % 10000 - 5000);
		i32b[i] = static_cast<int32_t>((i * 7) % 1000 + 1);
		i64a[i] = static_cast<int64_t>(i32a[i]) * 1000LL;
		i64b[i] = static_cast<int64_t>(i32b[i]) * 100LL;
		f64a[i] = static_cast<double>(i) * 1.25 - 500.0;
		f64b[i] = static_cast<double>((i % 250) + 1) * 0.5;
		ba[i] = static_cast<int32_t>(i & 1u);
	}
	for (uint8_t s = 0; s < 10; ++s)
		arena.EnsureValiditySlot(s);

	arena.SetInt32Constant(10, 42, false);
	arena.SetInt64Constant(11, 42000LL, false);
	arena.SetDoubleConstant(12, 3.5, false);

	const LogicalType lt_i32 = LogicalType::Integer();
	const LogicalType lt_i64 = LogicalType::Bigint();
	const LogicalType lt_f64 = LogicalType::Double();
	const LogicalType lt_bool = LogicalType::Boolean();

	const auto p_add_i32_cc = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 0, 1, 7);
	const auto p_add_i32_cr = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 0, 10, 7);
	const auto p_add_i32_rc = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 10, 1, 7);
	const auto p_add_i32_kk = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 10, 10, 7);
	const auto p_add_i32_ip = MakeBinaryProg(NativeKernelId::kAddI32Checked, "add_i32", lt_i32, lt_i32, lt_i32, 0, 1, 0);

	const auto p_add_i64_cc = MakeBinaryProg(NativeKernelId::kAddI64Checked, "add_i64", lt_i64, lt_i64, lt_i64, 2, 3, 8);
	const auto p_mul_i64_cc = MakeBinaryProg(NativeKernelId::kMulI64Checked, "mul_i64", lt_i64, lt_i64, lt_i64, 2, 3, 8);
	const auto p_add_f64_cc = MakeBinaryProg(NativeKernelId::kAddF64, "add_f64", lt_f64, lt_f64, lt_f64, 4, 5, 9);
	const auto p_add_f64_cr = MakeBinaryProg(NativeKernelId::kAddF64, "add_f64", lt_f64, lt_f64, lt_f64, 4, 12, 9);

	const auto p_cmp_i32_cc = MakeBinaryProg(NativeKernelId::kCmpI32, "cmp_i32", lt_i32, lt_i32, lt_bool, 0, 1, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto p_cmp_i32_cr = MakeBinaryProg(NativeKernelId::kCmpI32, "cmp_i32", lt_i32, lt_i32, lt_bool, 0, 10, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto p_cmp_i64_cc = MakeBinaryProg(NativeKernelId::kCmpI64, "cmp_i64", lt_i64, lt_i64, lt_bool, 2, 3, 8, KernelBindData::Cmp(CmpKind::LT));
	const auto p_cmp_f64_cc = MakeBinaryProg(NativeKernelId::kCmpF64, "cmp_f64", lt_f64, lt_f64, lt_bool, 4, 5, 7, KernelBindData::Cmp(CmpKind::LT));

	const auto p_cast_i32_i64 = MakeUnaryProg(NativeKernelId::kCastIntToInt, "cast_i2i", lt_i32, lt_i64, 0, 8);
	const auto p_cast_i32_f64 = MakeUnaryProg(NativeKernelId::kCastIntToFloat, "cast_i2f", lt_i32, lt_f64, 0, 9);
	const auto p_bool_not = MakeUnaryProg(NativeKernelId::kBoolNot, "bool_not", lt_bool, lt_bool, 6, 7);
	const auto p_is_null = MakeUnaryProg(NativeKernelId::kIsNull, "is_null", lt_i32, lt_bool, 0, 7);

	std::printf("\n--- Dense (2048 rows, 0%% NULL) ---\n");
	RunCase("AddI32Checked ColxCol", ctx, batch, p_add_i32_cc, kBenchCap, 12);
	RunCase("AddI32Checked ColxConst", ctx, batch, p_add_i32_cr, kBenchCap, 8);
	RunCase("AddI32Checked ConstxCol", ctx, batch, p_add_i32_rc, kBenchCap, 8);
	RunCase("AddI32Checked ConstxConst", ctx, batch, p_add_i32_kk, 1, 0, 50, 20000);
	RunCase("AddI32Checked InPlace (out==lhs)", ctx, batch, p_add_i32_ip, kBenchCap, 12);
	// Restore i32a after in-place benchmark
	for (uint16_t i = 0; i < kBenchCap; ++i)
		i32a[i] = static_cast<int32_t>((i * 13) % 10000 - 5000);

	RunCase("AddI64Checked ColxCol", ctx, batch, p_add_i64_cc, kBenchCap, 24);
	RunCase("MulI64Checked ColxCol", ctx, batch, p_mul_i64_cc, kBenchCap, 24);
	RunCase("AddF64 ColxCol", ctx, batch, p_add_f64_cc, kBenchCap, 24);
	RunCase("AddF64 ColxConst", ctx, batch, p_add_f64_cr, kBenchCap, 16);
	RunCase("CmpI32 (LT) ColxCol", ctx, batch, p_cmp_i32_cc, kBenchCap, 12);
	RunCase("CmpI32 (LT) ColxConst", ctx, batch, p_cmp_i32_cr, kBenchCap, 8);
	RunCase("CmpI64 (LT) ColxCol", ctx, batch, p_cmp_i64_cc, kBenchCap, 24);
	RunCase("CmpF64 (LT, no NaN) ColxCol", ctx, batch, p_cmp_f64_cc, kBenchCap, 20);
	RunCase("CastI32ToI64", ctx, batch, p_cast_i32_i64, kBenchCap, 12);
	RunCase("CastI32ToF64", ctx, batch, p_cast_i32_f64, kBenchCap, 12);
	RunCase("BoolNot", ctx, batch, p_bool_not, kBenchCap, 8);
	RunCase("IsNull", ctx, batch, p_is_null, kBenchCap, 5);

	std::printf("\n--- CmpF64 with NaN (1%% NaN vs 0%% NaN) ---\n");
	uint64_t qnan_bits = 0x7FF8000000000000ULL;
	double qnan = 0.0;
	std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
	for (uint16_t i = 0; i < kBenchCap; i += 100)
		f64a[i] = qnan;
	RunCase("CmpF64 (LT, 1% NaN) ColxCol", ctx, batch, p_cmp_f64_cc, kBenchCap, 20);
	for (uint16_t i = 0; i < kBenchCap; ++i)
		f64a[i] = static_cast<double>(i) * 1.25 - 500.0;

	std::printf("\n--- NULL ratios (AddI32Checked / CmpI32 / CastI32ToI64) ---\n");
	for (int null_pct : {1, 50})
	{
		FillNullPattern(arena.EnsureValiditySlot(0), kBenchCap, null_pct);
		FillNullPattern(arena.EnsureValiditySlot(1), kBenchCap, null_pct);
		char lbl[64];
		std::snprintf(lbl, sizeof(lbl), "AddI32Checked ColxCol (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_add_i32_cc, kBenchCap, 14);
		std::snprintf(lbl, sizeof(lbl), "CmpI32 ColxCol (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_cmp_i32_cc, kBenchCap, 14);
		std::snprintf(lbl, sizeof(lbl), "CastI32ToI64 (%d%% null)", null_pct);
		RunCase(lbl, ctx, batch, p_cast_i32_i64, kBenchCap, 14);
	}
	FillNullPattern(arena.EnsureValiditySlot(0), kBenchCap, 0);
	FillNullPattern(arena.EnsureValiditySlot(1), kBenchCap, 0);

	std::printf("\n--- Selection selectivity (AddI64Checked / CmpF64 / BoolNot) ---\n");
	std::vector<uint16_t> sel;
	for (int sel_pct : {1, 10, 50, 90})
	{
		FillSelection(batch, sel, sel_pct, kBenchCap);
		char lbl[64];
		std::snprintf(lbl, sizeof(lbl), "AddI64Checked (sel=%d%%)", sel_pct);
		RunCase(lbl, ctx, batch, p_add_i64_cc, batch.sel_count, 24);
		std::snprintf(lbl, sizeof(lbl), "CmpF64 (sel=%d%%)", sel_pct);
		RunCase(lbl, ctx, batch, p_cmp_f64_cc, batch.sel_count, 20);
		std::snprintf(lbl, sizeof(lbl), "BoolNot (sel=%d%%)", sel_pct);
		RunCase(lbl, ctx, batch, p_bool_not, batch.sel_count, 8);
	}
	batch.has_selection = false;
	batch.sel_rows = nullptr;
	batch.sel_count = 0;

	std::printf("\n--- Batch boundary lengths ---\n");
	for (uint16_t len : {uint16_t(1), uint16_t(7), uint16_t(15), uint16_t(63), uint16_t(64), uint16_t(2047), uint16_t(2048)})
	{
		batch.physical_count = len;
		arena.phys_count = len;
		char lbl[64];
		std::snprintf(lbl, sizeof(lbl), "AddI32Checked ColxCol (len=%u)", static_cast<unsigned>(len));
		RunCase(lbl, ctx, batch, p_add_i32_cc, len, 12, 50, len < 64 ? 10000 : 2000);
	}

	/*
	 * DECIMAL (NUMERIC).  An unconstrained NUMERIC is DECIMAL(18, 3) in pg_yaap,
	 * the 64-bit bank; the wide bank is DECIMAL(38, s).  Slots 2 / 3 (64-bit
	 * bank, scale 3) and 13 / 14 (128-bit bank, scale 6) are the inputs, slot 11
	 * a finite constant.
	 */
	std::printf("\n--- DECIMAL 64-bit bank (2048 rows) ---\n");
	const LogicalType lt_dec18 = LogicalType::Decimal(18, 3);
	const LogicalType lt_dec18_6 = LogicalType::Decimal(18, 6);
	const LogicalType lt_dec38_6 = LogicalType::Decimal(38, 6);
	const LogicalType lt_dec38_9 = LogicalType::Decimal(38, 9);
	NumericWideInt *d128a = arena.EnsureInt128Slot(13);
	NumericWideInt *d128b = arena.EnsureInt128Slot(14);
	arena.EnsureInt128Slot(15);
	for (uint16_t i = 0; i < kBenchCap; ++i)
	{
		i64a[i] = static_cast<int64_t>(i32a[i]) * 1000LL;
		i64b[i] = static_cast<int64_t>(i32b[i]) * 1000LL;
		d128a[i] = WideIntFromInt64(i64a[i]) * WideIntFromInt64(1000);
		d128b[i] = WideIntFromInt64(i64b[i]) * WideIntFromInt64(1000);
	}
	FillNullPattern(arena.EnsureValiditySlot(2), kBenchCap, 0);
	FillNullPattern(arena.EnsureValiditySlot(3), kBenchCap, 0);

	const auto p_add_dec_cc = MakeBinaryProg(NativeKernelId::kAddDec, "add_dec", lt_dec18, lt_dec18, lt_dec18, 2, 3, 8);
	const auto p_sub_dec_cc = MakeBinaryProg(NativeKernelId::kSubDec, "sub_dec", lt_dec18, lt_dec18, lt_dec18, 2, 3, 8);
	const auto p_mul_dec_cc = MakeBinaryProg(NativeKernelId::kMulDec, "mul_dec", lt_dec18, lt_dec18, lt_dec18_6, 2, 3, 8);
	const auto p_div_dec_cc = MakeBinaryProg(NativeKernelId::kDivDec, "div_dec", lt_dec18, lt_dec18, lt_dec18_6, 2, 3, 8);
	const auto p_add_dec_cr = MakeBinaryProg(NativeKernelId::kAddDec, "add_dec", lt_dec18, lt_dec18, lt_dec18, 2, 11, 8);
	const auto p_mul_dec_cr = MakeBinaryProg(NativeKernelId::kMulDec, "mul_dec", lt_dec18, lt_dec18, lt_dec18_6, 2, 11, 8);
	const auto p_neg_dec = MakeUnaryProg(NativeKernelId::kNegDec, "neg_dec", lt_dec18, lt_dec18, 2, 8);
	const auto p_cmp_dec_cc = MakeBinaryProg(NativeKernelId::kCmpDec, "cmp_dec", lt_dec18, lt_dec18, lt_bool, 2, 3, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto p_cmp_dec_cr = MakeBinaryProg(NativeKernelId::kCmpDec, "cmp_dec", lt_dec18, lt_dec18, lt_bool, 2, 11, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto p_add_dec128_cc = MakeBinaryProg(NativeKernelId::kAddDec, "add_dec", lt_dec38_6, lt_dec38_6, lt_dec38_6, 13, 14, 15);
	const auto p_mul_dec128_cc = MakeBinaryProg(NativeKernelId::kMulDec, "mul_dec", lt_dec38_6, lt_dec18, lt_dec38_9, 13, 2, 15);

	RunCase("DEC Add ColxCol (64-bit bank)", ctx, batch, p_add_dec_cc, kBenchCap, 16);
	RunCase("DEC Sub ColxCol (64-bit bank)", ctx, batch, p_sub_dec_cc, kBenchCap, 16);
	RunCase("DEC Mul ColxCol (64-bit bank)", ctx, batch, p_mul_dec_cc, kBenchCap, 16);
	RunCase("DEC Div ColxCol (64-bit bank)", ctx, batch, p_div_dec_cc, kBenchCap, 16);
	RunCase("DEC Add ColxConst (64-bit bank)", ctx, batch, p_add_dec_cr, kBenchCap, 8);
	RunCase("DEC Mul ColxConst (64-bit bank)", ctx, batch, p_mul_dec_cr, kBenchCap, 8);
	RunCase("DEC Neg (64-bit bank)", ctx, batch, p_neg_dec, kBenchCap, 8);
	RunCase("DEC Add ColxCol (128-bit bank)", ctx, batch, p_add_dec128_cc, kBenchCap, 32);
	RunCase("DEC Mul 128x64-bit bank", ctx, batch, p_mul_dec128_cc, kBenchCap, 24);

	std::printf("\n--- DECIMAL Filter SelectFn (2048 rows) ---\n");
	RunSelectCase("Select CmpDec (LT) ColxCol", ctx, batch, p_cmp_dec_cc, kBenchCap, 16);
	RunSelectCase("Select CmpDec (LT) ColxConst", ctx, batch, p_cmp_dec_cr, kBenchCap, 8);

	std::printf("\n--- Filter SelectFn (2048 rows) ---\n");
	batch.physical_count = kBenchCap;
	arena.phys_count = kBenchCap;
	FillNullPattern(arena.EnsureValiditySlot(0), kBenchCap, 0);
	FillNullPattern(arena.EnsureValiditySlot(1), kBenchCap, 0);
	/* 0..2047 in slot 0 for controlled selectivity thresholds */
	for (uint16_t i = 0; i < kBenchCap; ++i)
		i32a[i] = static_cast<int32_t>(i);
	arena.SetInt32Constant(13, 102, false);  /* ~5% */
	arena.SetInt32Constant(14, 1024, false); /* 50% */
	arena.SetInt32Constant(15, 4096, false); /* 100% */

	const auto sel_i32_5 = MakeBinaryProg(NativeKernelId::kCmpI32, "lt", lt_i32, lt_i32, lt_bool, 0, 13, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto sel_i32_50 = MakeBinaryProg(NativeKernelId::kCmpI32, "lt", lt_i32, lt_i32, lt_bool, 0, 14, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto sel_i32_100 = MakeBinaryProg(NativeKernelId::kCmpI32, "lt", lt_i32, lt_i32, lt_bool, 0, 15, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto sel_i32_const_lhs = MakeBinaryProg(NativeKernelId::kCmpI32, "lt", lt_i32, lt_i32, lt_bool, 14, 0, 7, KernelBindData::Cmp(CmpKind::LT));
	const auto sel_is_not_null = MakeUnaryProg(NativeKernelId::kIsNotNull, "is_not_null", lt_i32, lt_bool, 0, 7);

	RunSelectCase("Select CmpI32 (LT, 5%, 0% null)", ctx, batch, sel_i32_5, kBenchCap, 8);
	RunSelectCase("Select CmpI32 (LT, 50%, 0% null)", ctx, batch, sel_i32_50, kBenchCap, 8);
	RunSelectCase("Select CmpI32 (LT, 100%, 0% null)", ctx, batch, sel_i32_100, kBenchCap, 12);
	RunSelectCase("Select CmpI32 (LT) ConstxCol", ctx, batch, sel_i32_const_lhs, kBenchCap, 8);
	RunSelectCase("Select CmpI64 (LT) ColxCol", ctx, batch, p_cmp_i64_cc, kBenchCap, 20);
	RunSelectCase("Select CmpF64 (LT, no NaN) ColxCol", ctx, batch, p_cmp_f64_cc, kBenchCap, 20);

	FillNullPattern(arena.EnsureValiditySlot(0), kBenchCap, 5);
	RunSelectCase("Select CmpI32 (LT, 5%, 5% null)", ctx, batch, sel_i32_5, kBenchCap, 8);
	RunSelectCase("Select CmpI32 (LT, 50%, 5% null)", ctx, batch, sel_i32_50, kBenchCap, 8);
	RunSelectCase("Select CmpI32 (LT, 100%, 5% null)", ctx, batch, sel_i32_100, kBenchCap, 12);
	RunSelectCase("Select IsNull (5% null)", ctx, batch, p_is_null, kBenchCap, 4);
	RunSelectCase("Select IsNotNull (5% null)", ctx, batch, sel_is_not_null, kBenchCap, 8);

	return 0;
}
