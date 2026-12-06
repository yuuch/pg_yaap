/*
 * Microbenchmark of the DECIMAL kernels around special NUMERIC values
 * (-Infinity / Infinity / NaN), on the harness of yaap_kernel_bench:
 *
 *   1. the query has not produced a special value: every kernel takes its
 *      fast path (the ordinary case, to compare with a build without this
 *      feature);
 *   2. the query has produced one elsewhere, these vectors hold none: the
 *      per-vector property keeps the fast path;
 *   3. the left vector holds special values at a given ratio: the
 *      special-aware path, whatever the ratio.
 */
#include "kernel_bench_util.hpp"

#include <cstdio>

using namespace yaap::core;
using namespace kernel_bench_util;

namespace {

struct DecCases
{
	ExprProgram add_cc;
	ExprProgram sub_cc;
	ExprProgram mul_cc;
	ExprProgram div_cc;
	ExprProgram add_cr;
	ExprProgram neg;
	ExprProgram add128_cc;
	ExprProgram mul128_cc;
	ExprProgram cmp_cc;
};

/* One pass over the cases; a pass that does not report only warms up. */
void
RunAll(const char *what, EvalCtx &ctx, EvalBatch &batch, const DecCases &c, bool report = true)
{
	if (report)
		std::printf("--- %s ---\n", what);
	RunCase("DEC Add ColxCol (64-bit bank)", ctx, batch, c.add_cc, kBenchCap, 16);
	RunCase("DEC Sub ColxCol (64-bit bank)", ctx, batch, c.sub_cc, kBenchCap, 16);
	RunCase("DEC Mul ColxCol (64-bit bank)", ctx, batch, c.mul_cc, kBenchCap, 16);
	RunCase("DEC Div ColxCol (64-bit bank)", ctx, batch, c.div_cc, kBenchCap, 16);
	RunCase("DEC Add ColxConst (64-bit bank)", ctx, batch, c.add_cr, kBenchCap, 8);
	RunCase("DEC Neg (64-bit bank)", ctx, batch, c.neg, kBenchCap, 8);
	RunCase("DEC Add ColxCol (128-bit bank)", ctx, batch, c.add128_cc, kBenchCap, 32);
	RunCase("DEC Mul 128x64-bit bank", ctx, batch, c.mul128_cc, kBenchCap, 24);
	RunSelectCase("Select CmpDec (LT) ColxCol", ctx, batch, c.cmp_cc, kBenchCap, 16);
}

}  // namespace

int
main()
{
	std::printf("=== pg_yaap DECIMAL special NUMERIC value microbenchmark (batch_size=%u) ===\n",
				static_cast<unsigned>(kBenchCap));
	BenchEvalBatchArena arena;
	EvalCtx ctx{};
	EvalBatch batch{};
	batch.physical_count = kBenchCap;
	batch.arena = &arena;

	const LogicalType lt_dec18 = LogicalType::Decimal(18, 3);
	const LogicalType lt_dec18_6 = LogicalType::Decimal(18, 6);
	const LogicalType lt_dec38_6 = LogicalType::Decimal(38, 6);
	const LogicalType lt_dec38_9 = LogicalType::Decimal(38, 9);
	const LogicalType lt_bool = LogicalType::Boolean();

	int64_t *l = arena.EnsureInt64Slot(2);
	int64_t *r = arena.EnsureInt64Slot(3);
	arena.EnsureInt64Slot(8);
	NumericWideInt *l128 = arena.EnsureInt128Slot(13);
	arena.EnsureInt128Slot(14);
	arena.EnsureInt128Slot(15);
	arena.EnsureUInt8Slot(7);
	for (uint16_t i = 0; i < kBenchCap; ++i)
	{
		l[i] = (static_cast<int64_t>(i) % 9973 - 4986) * 1000LL;
		r[i] = (static_cast<int64_t>(i) % 883 + 1) * 1000LL;
		l128[i] = WideIntFromInt64(l[i]) * WideIntFromInt64(1000);
	}
	FillNullPattern(arena.EnsureValiditySlot(2), kBenchCap, 0);
	FillNullPattern(arena.EnsureValiditySlot(3), kBenchCap, 0);
	FillNullPattern(arena.EnsureValiditySlot(13), kBenchCap, 0);
	FillNullPattern(arena.EnsureValiditySlot(14), kBenchCap, 0);
	arena.SetInt64Constant(11, 42000LL, false);

	DecCases c;
	c.add_cc = MakeBinaryProg(NativeKernelId::kAddDec, "add_dec", lt_dec18, lt_dec18, lt_dec18, 2, 3, 8);
	c.sub_cc = MakeBinaryProg(NativeKernelId::kSubDec, "sub_dec", lt_dec18, lt_dec18, lt_dec18, 2, 3, 8);
	c.mul_cc = MakeBinaryProg(NativeKernelId::kMulDec, "mul_dec", lt_dec18, lt_dec18, lt_dec18_6, 2, 3, 8);
	c.div_cc = MakeBinaryProg(NativeKernelId::kDivDec, "div_dec", lt_dec18, lt_dec18, lt_dec18_6, 2, 3, 8);
	c.add_cr = MakeBinaryProg(NativeKernelId::kAddDec, "add_dec", lt_dec18, lt_dec18, lt_dec18, 2, 11, 8);
	c.neg = MakeUnaryProg(NativeKernelId::kNegDec, "neg_dec", lt_dec18, lt_dec18, 2, 8);
	c.add128_cc = MakeBinaryProg(NativeKernelId::kAddDec, "add_dec", lt_dec38_6, lt_dec38_6, lt_dec38_6, 13, 14, 15);
	c.mul128_cc = MakeBinaryProg(NativeKernelId::kMulDec, "mul_dec", lt_dec38_6, lt_dec18, lt_dec38_9, 13, 2, 15);
	c.cmp_cc = MakeBinaryProg(NativeKernelId::kCmpDec, "cmp_dec", lt_dec18, lt_dec18, lt_bool, 2, 3, 7,
							  KernelBindData::Cmp(CmpKind::LT));

	/* 0. Warm up (code paths, pages) so that the first reported pass is not slower. */
	for (int i = 0; i < 2000; ++i)
	{
		ExprExecutor::Execute(ctx, batch, c.add_cc);
		ExprExecutor::Execute(ctx, batch, c.sub_cc);
		ExprExecutor::Execute(ctx, batch, c.mul_cc);
		ExprExecutor::Execute(ctx, batch, c.div_cc);
		ExprExecutor::Execute(ctx, batch, c.add_cr);
		ExprExecutor::Execute(ctx, batch, c.neg);
		ExprExecutor::Execute(ctx, batch, c.add128_cc);
		ExprExecutor::Execute(ctx, batch, c.mul128_cc);
	}

	/* 1. No special value in the query. */
	RunAll("query without special values (fast path)", ctx, batch, c);

	/* 2. A special value elsewhere in the query; these vectors hold none. */
	decimal_special::Note();
	for (uint8_t slot : {2, 3, 8, 11, 13, 14, 15})
		arena.SetDecimalMayHaveSpecial(slot, false);
	for (int i = 0; i < 2000; ++i)
	{
		ExprExecutor::Execute(ctx, batch, c.add_cc);
		ExprExecutor::Execute(ctx, batch, c.sub_cc);
		ExprExecutor::Execute(ctx, batch, c.mul_cc);
		ExprExecutor::Execute(ctx, batch, c.div_cc);
	}
	RunAll("special value elsewhere in the query, none in these vectors (fast path)", ctx, batch, c);

	/* 3. Special values in the left vectors. */
	const int64_t codes64[3] = {kDecimal64NaN, kDecimal64Infinity, kDecimal64NegInfinity};
	const NumericWideInt codes128[3] = {kDecimalNaN, kDecimalInfinity, kDecimalNegInfinity};
	for (const uint16_t special_rows : {uint16_t{1}, uint16_t{2}, uint16_t{205}, uint16_t{2048}})
	{
		for (uint16_t i = 0; i < kBenchCap; ++i)
		{
			l[i] = (static_cast<int64_t>(i) % 9973 - 4986) * 1000LL;
			l128[i] = WideIntFromInt64(l[i]) * WideIntFromInt64(1000);
		}
		for (uint16_t i = 0; i < special_rows; ++i)
		{
			l[i] = codes64[i % 3];
			l128[i] = codes128[i % 3];
		}
		/* The producer of these vectors says they may hold a special value. */
		arena.SetDecimalMayHaveSpecial(2, true);
		arena.SetDecimalMayHaveSpecial(13, true);
		for (int i = 0; i < 2000; ++i)
		{
			ExprExecutor::Execute(ctx, batch, c.add_cc);
			ExprExecutor::Execute(ctx, batch, c.sub_cc);
			ExprExecutor::Execute(ctx, batch, c.mul_cc);
			ExprExecutor::Execute(ctx, batch, c.div_cc);
		}
		char title[96];
		std::snprintf(title, sizeof(title),
					  "%u of %u rows special in the left vectors (special-aware path)",
					  static_cast<unsigned>(special_rows), static_cast<unsigned>(kBenchCap));
		RunAll(title, ctx, batch, c);
	}
	return 0;
}
