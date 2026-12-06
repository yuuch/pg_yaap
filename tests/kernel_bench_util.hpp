/*
 * Shared harness of the kernel microbenchmarks (yaap_kernel_bench and
 * yaap_decimal_special_bench): an EvalBatchArena over DataChunk +
 * ExprScratchBank and the program builders / timing loops.
 */
#pragma once

#include "expression/eval_batch.hpp"
#include "expression/expression.hpp"
#include "expression/expr_executor.hpp"
#include "functions/function_registry.hpp"
#include "types/logical_type.hpp"
#include "util/simd_dispatch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace yaap::core;

namespace kernel_bench_util {

namespace {

static constexpr uint16_t kBenchCap = kDefaultChunkCapacity;

struct BenchEvalBatchArenaStorage {
	DataChunk<kDefaultChunkCapacity> chunk;
	ExprScratchBank scratch;

	BenchEvalBatchArenaStorage()
	{
		chunk.count = kBenchCap;
	}
};

class alignas(64) BenchEvalBatchArena final : private BenchEvalBatchArenaStorage, public EvalBatchArena {
public:
	uint16_t &phys_count;

	BenchEvalBatchArena()
		: BenchEvalBatchArenaStorage(),
		  EvalBatchArena(chunk, &scratch),
		  phys_count(chunk.count)
	{
	}
};

template <typename T>
inline void
DoNotOptimize(T const &val)
{
	asm volatile("" : : "r,m"(val) : "memory");
}

void
FillNullPattern(EvalValidityMask *validity, uint16_t n, int null_pct)
{
	validity->set_all_valid();
	if (null_pct <= 0)
		return;
	if (null_pct >= 50)
	{
		for (uint16_t i = 0; i < n; ++i)
		{
			if ((i & 1u) != 0)
				validity->set_null(i);
		}
		return;
	}
	if (null_pct == 1)
	{
		for (uint16_t i = 0; i < n; i += 100)
			validity->set_null(i);
	}
}

[[maybe_unused]] static void
FillSelection(EvalBatch &batch, std::vector<uint16_t> &sel, int sel_pct, uint16_t n)
{
	if (sel_pct >= 100 || sel_pct < 0)
	{
		batch.has_selection = false;
		batch.sel_rows = nullptr;
		batch.sel_count = 0;
		return;
	}
	sel.clear();
	uint32_t step = 1;
	uint32_t take = 1;
	if (sel_pct == 1) { step = 100; take = 1; }
	else if (sel_pct == 10) { step = 10; take = 1; }
	else if (sel_pct == 50) { step = 2; take = 1; }
	else if (sel_pct == 90) { step = 10; take = 9; }
	for (uint16_t i = 0; i < n; ++i)
	{
		if ((i % step) < take)
			sel.push_back(i);
	}
	if (sel.empty() && n > 0)
		sel.push_back(0);
	batch.has_selection = true;
	batch.sel_rows = sel.data();
	batch.sel_count = static_cast<uint16_t>(sel.size());
}

void
RunCase(const char *name,
		EvalCtx &ctx,
		EvalBatch &batch,
		const ExprProgram &prog,
		uint16_t rows_per_iter,
		size_t bytes_per_row,
		int warmup_iters = 50,
		int meas_iters = 2000)
{
	for (int i = 0; i < warmup_iters; ++i)
		ExprExecutor::Execute(ctx, batch, prog);

	const auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < meas_iters; ++i)
	{
		ExprExecutor::Execute(ctx, batch, prog);
		DoNotOptimize(batch.arena->TryValiditySlot(prog.exprs[0].output_slot));
	}
	const auto t1 = std::chrono::steady_clock::now();
	const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
	const double total_rows = static_cast<double>(rows_per_iter) * static_cast<double>(meas_iters);
	const double ns_per_row = total_ns / total_rows;
	const double gb_per_s = (bytes_per_row > 0 && ns_per_row > 0.0)
		? (static_cast<double>(bytes_per_row) / ns_per_row) /* bytes/ns == GB/s */
		: 0.0;
	std::printf("%-42s | rows=%4u | %7.3f ns/row | %6.2f GB/s\n",
				name, static_cast<unsigned>(rows_per_iter), ns_per_row, gb_per_s);
}

void
RunSelectCase(const char *name,
			  EvalCtx &ctx,
			  EvalBatch &batch,
			  const ExprProgram &prog,
			  uint16_t rows_per_iter,
			  size_t bytes_per_row,
			  int warmup_iters = 50,
			  int meas_iters = 2000)
{
	uint16_t out_sel[kBenchCap]{};
	for (int i = 0; i < warmup_iters; ++i)
		DoNotOptimize(ExprExecutor::Select(ctx, batch, prog, out_sel));

	const auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < meas_iters; ++i)
	{
		uint16_t n = ExprExecutor::Select(ctx, batch, prog, out_sel);
		DoNotOptimize(n);
		DoNotOptimize(out_sel);
	}
	const auto t1 = std::chrono::steady_clock::now();
	const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
	const double total_rows = static_cast<double>(rows_per_iter) * static_cast<double>(meas_iters);
	const double ns_per_row = total_ns / total_rows;
	const double gb_per_s = (bytes_per_row > 0 && ns_per_row > 0.0)
		? (static_cast<double>(bytes_per_row) / ns_per_row)
		: 0.0;
	std::printf("%-42s | rows=%4u | %7.3f ns/row | %6.2f GB/s\n",
				name, static_cast<unsigned>(rows_per_iter), ns_per_row, gb_per_s);
}

ExprProgram
MakeBinaryProg(NativeKernelId kid,
			   const char *name,
			   const LogicalType &lt,
			   const LogicalType &rt,
			   const LogicalType &out_lt,
			   uint8_t lslot,
			   uint8_t rslot,
			   uint8_t out_slot,
			   KernelBindData bind_data = KernelBindData::None())
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	ExprProgram prog;
	uint16_t fn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		kid, name, {lt, rt}, out_lt, bind_data));
	SerializedExprStep step{};
	step.kind = StepKind::CALL_SCALAR;
	step.func_binding_idx = fn;
	step.bind_data = bind_data;
	step.out = MakeStepOperand(out_slot, out_lt);
	std::vector<StepOperand> args{
		MakeStepOperand(lslot, lt),
		MakeStepOperand(rslot, rt),
	};
	prog.AppendStep(step, &args);
	prog.exprs.push_back(BoundExprDesc{0, 1, out_slot, 0, 0});
	prog.ResolveBindings();
	return prog;
}

ExprProgram
MakeUnaryProg(NativeKernelId kid,
			  const char *name,
			  const LogicalType &in_lt,
			  const LogicalType &out_lt,
			  uint8_t in_slot,
			  uint8_t out_slot)
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	ExprProgram prog;
	uint16_t fn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		kid, name, {in_lt}, out_lt));
	SerializedExprStep step{};
	step.kind = StepKind::CALL_SCALAR;
	step.func_binding_idx = fn;
	step.out = MakeStepOperand(out_slot, out_lt);
	std::vector<StepOperand> args{
		MakeStepOperand(in_slot, in_lt),
	};
	prog.AppendStep(step, &args);
	prog.exprs.push_back(BoundExprDesc{0, 1, out_slot, 0, 0});
	prog.ResolveBindings();
	return prog;
}
}  // namespace

}  // namespace kernel_bench_util
