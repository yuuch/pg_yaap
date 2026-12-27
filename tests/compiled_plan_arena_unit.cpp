#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "expression/expr_compiler.hpp"
#include "expression/expr_executor.hpp"
#include "expression/expression.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "util/bitmask_util.hpp"
#include "util/concepts.hpp"

namespace {

using namespace yaap::core;

struct alignas(64) TestHeader {
	uint32_t          magic;
	uint32_t          total_bytes;
	RelSlice<uint8_t> bytes_slice;
	RelSlice<uint64_t> u64_slice;
	FlatExprProgramDesc prog;
};

struct alignas(32) TestAligned32 {
	uint64_t a;
	uint64_t b;
	uint64_t c;
	uint64_t d;
};

static void
TestAlignmentAndRelocation()
{
	CompiledPlanArenaBuilder builder;
	TestHeader *hdr = builder.ReserveHeader<TestHeader>();
	hdr->magic = kCompiledPlanMagic;

	const std::vector<uint8_t> raw_bytes = {1, 2, 3, 4, 5};
	const std::vector<uint64_t> raw_u64 = {0x1122334455667788ULL, 0xCAFEBABE00000001ULL};
	const RelSlice<uint8_t> bytes_s = builder.AppendVector(raw_bytes);
	const RelSlice<uint64_t> u64_s = builder.AppendVector(raw_u64);
	const RelSlice<TestAligned32> a32_s = builder.AllocateSlice<TestAligned32>(2);
	TestAligned32 *a32 = builder.MutableSlicePtr(a32_s);
	a32[0] = {10, 20, 30, 40};
	a32[1] = {50, 60, 70, 80};

	ExprProgram prog;
	BoundExprDesc ed{};
	ed.output_slot = 3;
	prog.exprs.push_back(ed);
	SerializedExprStep st{};
	st.kind = StepKind::CONST_INT64;
	st.imm_u64 = 42;
	prog.steps.push_back(st);
	prog.const_bytes = {'h', 'e', 'l', 'l', 'o'};
	prog.host_func_blob = {0xAA, 0xBB, 0xCC};

	const FlatExprProgramDesc flat_prog = builder.PackExprProgram(prog);

	/* Re-acquire header pointer after potential buffer reallocation. */
	hdr = builder.MutableHeader<TestHeader>();
	hdr->bytes_slice = bytes_s;
	hdr->u64_slice = u64_s;
	hdr->prog = flat_prog;

	FrozenCompiledPlan frozen = builder.Freeze();
	assert(builder.IsFrozen());
	assert(!frozen.empty());
	assert(frozen.size() % kCompiledPlanAlignment == 0);
	assert(reinterpret_cast<uintptr_t>(frozen.data()) % kCompiledPlanAlignment == 0);

	/* Verify mutation after Freeze() is rejected. */
	bool threw_after_freeze = false;
	try {
		(void) builder.AllocateSlice<uint32_t>(1);
	} catch (const std::logic_error &) {
		threw_after_freeze = true;
	}
	assert(threw_after_freeze);

	/* Relocate via single memcpy into an independent 64B-aligned buffer. */
	AlignedByteBuffer relocated;
	relocated.ResizeZero(frozen.size());
	std::memcpy(relocated.data(), frozen.data(), frozen.size());
	assert(reinterpret_cast<uintptr_t>(relocated.data()) % kCompiledPlanAlignment == 0);

	const auto *rhdr = reinterpret_cast<const TestHeader *>(relocated.data());
	assert(rhdr->magic == kCompiledPlanMagic);
	const uint8_t *rb = rhdr->bytes_slice.Resolve(relocated.data(), frozen.size());
	assert(rb != nullptr && std::memcmp(rb, raw_bytes.data(), raw_bytes.size()) == 0);
	const uint64_t *ru = rhdr->u64_slice.Resolve(relocated.data(), frozen.size());
	assert(ru != nullptr && ru[0] == raw_u64[0] && ru[1] == raw_u64[1]);
	const TestAligned32 *ra32 = a32_s.Resolve(relocated.data(), frozen.size());
	assert(ra32 != nullptr && reinterpret_cast<uintptr_t>(ra32) % 32 == 0);
	assert(ra32[0].a == 10 && ra32[1].d == 80);

	const ExprProgram unpacked =
		CompiledPlanArenaBuilder::UnpackExprProgram(relocated.data(), frozen.size(), rhdr->prog);
	assert(unpacked.exprs.size() == 1 && unpacked.exprs[0].output_slot == 3);
	assert(unpacked.steps.size() == 1 && unpacked.steps[0].kind == StepKind::CONST_INT64 &&
	       unpacked.steps[0].imm_u64 == 42);
	assert(unpacked.const_bytes == prog.const_bytes);
	assert(unpacked.host_func_blob == prog.host_func_blob);
}

static void
TestOverflowRejection()
{
	CompiledPlanArenaBuilder small_builder(256);
	(void) small_builder.ReserveHeader<TestHeader>();
	bool threw = false;
	try {
		(void) small_builder.AllocateSlice<uint64_t>(64); /* 512 bytes > 256 */
	} catch (const std::overflow_error &) {
		threw = true;
	}
	assert(threw);

	bool threw_count = false;
	try {
		(void) small_builder.AllocateSlice<uint8_t>(static_cast<size_t>(UINT32_MAX) + 1ULL);
	} catch (const std::overflow_error &) {
		threw_count = true;
	}
	assert(threw_count);
}

static void
TestLoadRuntimeParamRebindAndShortCircuit()
{
	/* 1. Compile (col0 + $1) once with RuntimeParamBinder, then execute the exact
	 *    same bytecode with two different RuntimeParamTableView bindings + NULL. */
	ExprInputColumn col0{};
	col0.chunk_slot = 0;
	col0.storage_phys = PhysicalType::INT64;
	col0.type = LogicalType::Bigint();
	col0.primary_binding = yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}};
	col0.has_primary = true;
	const std::vector<ExprInputColumn> inputs{col0};

	auto col_ref = std::make_unique<yaap::BoundColumnRefExpression>(
		col0.primary_binding, "t", "x", LogicalType::Bigint());
	auto param1 = std::make_unique<yaap::BoundParamExpression>(
		1, 20 /*INT8OID*/, -1, 0, "$1", LogicalType::Bigint());
	auto add_fn = std::make_unique<yaap::BoundFunctionExpression>("+");
	add_fn->return_type = LogicalType::Bigint();
	add_fn->children.push_back(std::move(col_ref));
	add_fn->children.push_back(std::move(param1));

	RuntimeParamBinder binder = [](const yaap::Expression &e,
								   uint32_t &out_slot,
								   LogicalType &out_type) -> bool {
		if (e.type != yaap::ExpressionType::BOUND_PARAM)
			return false;
		const auto &p = static_cast<const yaap::BoundParamExpression &>(e);
		out_slot = p.param_id - 1u;
		out_type = p.return_type;
		return true;
	};

	ExprProgram prog;
	uint16_t next_slot = 1;
	ExprCompileResult cres{};
	assert(CompileExpr(add_fn.get(), prog, next_slot, inputs, nullptr, cres, false, nullptr, &binder));
	prog.ResolveBindings();
	bool saw_load_param = false;
	for (const auto &st : prog.steps)
		if (st.kind == StepKind::LOAD_RUNTIME_PARAM)
			saw_load_param = true;
	assert(saw_load_param);

	auto chunk = std::make_unique<DataChunk<kDefaultChunkCapacity>>();
	auto scratch = std::make_unique<ExprScratchBank>();

	auto run_with_param = [&](const RuntimeParamEntry &ent, int64_t &out0, bool &out0_null) {
		chunk->reset();
		chunk->count = 2;
		chunk->int64_col(0)[0] = 10;
		chunk->int64_col(0)[1] = 20;
		chunk->set_valid(0, 0);
		chunk->set_valid(0, 1);

		EvalBatchArena arena(*chunk, scratch.get());
		EvalBatch batch;
		batch.physical_count = chunk->count;
		batch.arena = &arena;

		EvalCtx ctx;
		ctx.mask_frame_pool = &scratch->mask_frame_pool;
		ctx.runtime_params.entries = &ent;
		ctx.runtime_params.count = 1;

		ExprExecutor::Execute(ctx, batch, prog);
		out0_null = chunk->is_null(cres.slot, 0);
		if (!out0_null)
			out0 = chunk->get_int64(cres.slot, 0);
	};

	RuntimeParamEntry p_ent{};
	p_ent.bank_type = PhysicalType::INT64;
	p_ent.is_null = 0;
	p_ent.val.i64 = 5;
	int64_t r0 = 0;
	bool n0 = false;
	run_with_param(p_ent, r0, n0);
	assert(!n0 && r0 == 15);

	p_ent.val.i64 = 100;
	run_with_param(p_ent, r0, n0);
	assert(!n0 && r0 == 110);

	p_ent.is_null = 1;
	run_with_param(p_ent, r0, n0);
	assert(n0);

	/* 2. Lazy SQL semantics: CASE WHEN false THEN 1 / $1 ELSE 42 END with $1 = 0
	 *    must NOT throw division-by-zero. */
	auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Bigint());
	auto when_false = std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false));
	when_false->return_type = LogicalType::Boolean();
	auto div_fn = std::make_unique<yaap::BoundFunctionExpression>("/");
	div_fn->return_type = LogicalType::Bigint();
	auto one_const = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
	one_const->return_type = LogicalType::Bigint();
	auto p_zero = std::make_unique<yaap::BoundParamExpression>(1, 20, -1, 0, "$1", LogicalType::Bigint());
	div_fn->children.push_back(std::move(one_const));
	div_fn->children.push_back(std::move(p_zero));
	auto else_42 = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(42, "42"));
	else_42->return_type = LogicalType::Bigint();
	yaap::CaseCheck chk;
	chk.when_expr = std::move(when_false);
	chk.then_expr = std::move(div_fn);
	case_expr->case_checks.push_back(std::move(chk));
	case_expr->else_expr = std::move(else_42);

	ExprProgram case_prog;
	uint16_t case_slot = 1;
	ExprCompileResult case_res{};
	assert(CompileExpr(case_expr.get(), case_prog, case_slot, inputs, nullptr, case_res, false, nullptr, &binder));
	case_prog.ResolveBindings();

	chunk->reset();
	chunk->count = 1;
	chunk->int64_col(0)[0] = 7;
	chunk->set_valid(0, 0);
	EvalBatchArena arena(*chunk, scratch.get());
	EvalBatch batch;
	batch.physical_count = 1;
	batch.arena = &arena;

	RuntimeParamEntry zero_ent{};
	zero_ent.bank_type = PhysicalType::INT64;
	zero_ent.is_null = 0;
	zero_ent.val.i64 = 0;
	EvalCtx ctx;
	ctx.mask_frame_pool = &scratch->mask_frame_pool;
	ctx.runtime_params.entries = &zero_ent;
	ctx.runtime_params.count = 1;
	ExprExecutor::Execute(ctx, batch, case_prog);
	assert(!chunk->is_null(case_res.slot, 0) && chunk->get_int64(case_res.slot, 0) == 42);
}

static void
TestZeroCopyExprProgramViewAndDeepScratchRegisters()
{
	/* Place input column at slot 2500 (> legacy 2048 boundary) and output at slot 3000,
	 * and build a right-leaning sum of 75 distinct subexpressions:
	 *   (col + 1) + ((col + 2) + ... + (col + 75))
	 * Each level holds its evaluated LHS scratch slot live while compiling RHS,
	 * forcing > 64 simultaneously live scratch registers (multi-word scratch allocator). */
	constexpr uint16_t kInSlot = 2500;
	constexpr uint16_t kOutSlot = 3000;
	constexpr int kTerms = 75;

	ExprInputColumn col_in{};
	col_in.chunk_slot = kInSlot;
	col_in.storage_phys = PhysicalType::INT64;
	col_in.type = LogicalType::Bigint();
	col_in.primary_binding = yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}};
	col_in.has_primary = true;
	const std::vector<ExprInputColumn> inputs{col_in};

	auto make_term = [&](int k) -> std::unique_ptr<yaap::Expression> {
		auto cref = std::make_unique<yaap::BoundColumnRefExpression>(
			col_in.primary_binding, "t", "x", LogicalType::Bigint());
		auto cval = std::make_unique<yaap::BoundConstantExpression>(
			Value::Bigint(k, std::to_string(k)));
		cval->return_type = LogicalType::Bigint();
		auto fn = std::make_unique<yaap::BoundFunctionExpression>("+");
		fn->return_type = LogicalType::Bigint();
		fn->children.push_back(std::move(cref));
		fn->children.push_back(std::move(cval));
		return fn;
	};

	std::unique_ptr<yaap::Expression> root = make_term(kTerms);
	for (int k = kTerms - 1; k >= 1; --k)
	{
		auto sum_fn = std::make_unique<yaap::BoundFunctionExpression>("+");
		sum_fn->return_type = LogicalType::Bigint();
		sum_fn->children.push_back(make_term(k));
		sum_fn->children.push_back(std::move(root));
		root = std::move(sum_fn);
	}

	ExprProgram prog;
	uint16_t next_slot = kOutSlot;
	ExprCompileResult cres{};
	assert(CompileExpr(root.get(), prog, next_slot, inputs, nullptr, cres));
	assert(cres.slot == kOutSlot);
	assert(prog.max_scratch_slots > 64);

	/* Pack into CompiledPlanArena, relocate into an independent buffer, and bind zero-copy. */
	CompiledPlanArenaBuilder builder;
	TestHeader *hdr = builder.ReserveHeader<TestHeader>();
	hdr->magic = kCompiledPlanMagic;
	const FlatExprProgramDesc flat_prog = builder.PackExprProgram(prog);
	hdr = builder.MutableHeader<TestHeader>();
	hdr->prog = flat_prog;
	FrozenCompiledPlan frozen = builder.Freeze();

	AlignedByteBuffer dsa_sim;
	dsa_sim.ResizeZero(frozen.size());
	std::memcpy(dsa_sim.data(), frozen.data(), frozen.size());
	const auto *rhdr = reinterpret_cast<const TestHeader *>(dsa_sim.data());

	ExprProgram zero_copy_prog =
		CompiledPlanArenaBuilder::BindExprProgramView(dsa_sim.data(), frozen.size(), rhdr->prog);
	assert(zero_copy_prog.has_external_view);
	assert(zero_copy_prog.exprs.empty());
	assert(zero_copy_prog.steps.empty());
	assert(zero_copy_prog.extra_args.empty());
	assert(zero_copy_prog.const_bytes.empty());
	assert(zero_copy_prog.func_bindings.empty());
	assert(zero_copy_prog.host_func_blob.empty());
	assert(zero_copy_prog.StepsView().size() == prog.steps.size());
	assert(reinterpret_cast<const uint8_t *>(zero_copy_prog.StepsView().data()) >= dsa_sim.data());
	assert(reinterpret_cast<const uint8_t *>(zero_copy_prog.StepsView().data()) <
	       dsa_sim.data() + frozen.size());
	assert(zero_copy_prog.max_scratch_slots == prog.max_scratch_slots);

	zero_copy_prog.ResolveBindings();

	auto chunk = std::make_unique<DataChunk<kDefaultChunkCapacity>>();
	auto scratch = std::make_unique<ExprScratchBank>();
	scratch->ReserveSlots(zero_copy_prog.max_scratch_slots);

	chunk->reset();
	chunk->count = 2;
	chunk->int64_col(kInSlot)[0] = 10;
	chunk->int64_col(kInSlot)[1] = -2;
	chunk->set_valid(kInSlot, 0);
	chunk->set_valid(kInSlot, 1);

	EvalBatchArena arena(*chunk, scratch.get());
	EvalBatch batch;
	batch.physical_count = chunk->count;
	batch.arena = &arena;

	EvalCtx ctx;
	ctx.mask_frame_pool = &scratch->mask_frame_pool;

	ExprExecutor::Execute(ctx, batch, zero_copy_prog);
	/* row 0: 75 * 10 + 75 * 76 / 2 = 750 + 2850 = 3600
	 * row 1: 75 * (-2) + 2850 = 2700 */
	assert(!chunk->is_null(kOutSlot, 0) && chunk->get_int64(kOutSlot, 0) == 3600);
	assert(!chunk->is_null(kOutSlot, 1) && chunk->get_int64(kOutSlot, 1) == 2700);
}

static void
TestReleaseBoundsAndAlignmentChecks()
{
	alignas(64) uint8_t buf[128] = {};

	/* 1. Null plan_base with non-empty slice throws std::out_of_range */
	{
		RelSlice<uint64_t> s{64, 1};
		bool threw = false;
		try {
			(void) s.Resolve(nullptr, 128);
		} catch (const std::out_of_range &) {
			threw = true;
		}
		assert(threw);
	}

	/* 2. Slice extending past plan_bytes throws std::out_of_range */
	{
		RelSlice<uint64_t> s{64, 9}; /* 64 + 72 = 136 > 128 */
		bool threw = false;
		try {
			(void) s.Resolve(buf, sizeof(buf));
		} catch (const std::out_of_range &) {
			threw = true;
		}
		assert(threw);
	}

	/* 3. count * sizeof(T) overflow throws std::out_of_range */
	{
		RelSlice<TestAligned32> s{64, UINT32_MAX};
		bool threw = false;
		try {
			(void) s.Resolve(buf, sizeof(buf));
		} catch (const std::out_of_range &) {
			threw = true;
		}
		assert(threw);
	}

	/* 4. Misaligned offset for alignof(T) throws std::out_of_range */
	{
		RelSlice<uint64_t> s{68, 1}; /* 68 % 8 != 0 */
		bool threw = false;
		try {
			(void) s.Resolve(buf, sizeof(buf));
		} catch (const std::out_of_range &) {
			threw = true;
		}
		assert(threw);
	}

	/* 5. RelOffset::ResolveRaw out-of-bounds throws std::out_of_range */
	{
		RelOffset ro{100};
		bool threw = false;
		try {
			(void) ro.ResolveRaw(buf, sizeof(buf), 32);
		} catch (const std::out_of_range &) {
			threw = true;
		}
		assert(threw);
	}
}

static void
TestCpp20ConceptsSpansAndBitHelpers()
{
	/* Concepts */
	struct PolyType { virtual ~PolyType() = default; };
	struct alignas(128) OverAlignedPod { uint64_t x; };
	static_assert(RelocatablePod<RelSlice<uint32_t>>);
	static_assert(ArenaPod<TestAligned32>);
	static_assert(!RelocatablePod<std::string>);
	static_assert(!RelocatablePod<PolyType>);
	static_assert(!ArenaPod<OverAlignedPod, kCompiledPlanAlignment>);
	static_assert(BitCastable<uint32_t, float>);
	static_assert(BitCastable<uint64_t, double>);
	static_assert(!BitCastable<uint32_t, double>);
	static_assert(NativeArithmetic<int64_t>);
	static_assert(NativeArithmetic<double>);
	static_assert(!NativeArithmetic<bool>);
	static_assert(!NativeArithmetic<std::string>);
	static_assert(CoreAllocatorFor<CoreHostAllocator<int64_t>, int64_t>);
	static_assert(ColumnVectorElement<int64_t>);
	static_assert(ColumnVectorElement<YaapStringView>);
	static_assert(!ColumnVectorElement<std::string>);
	static_assert(std::same_as<ExprProgramSpan<StepOperand>, std::span<const StepOperand>>);

	/* constexpr std::bit_cast & std::bit_width helpers */
	static_assert(!kernels::FloatIsNanBits(0.0f));
	static_assert(!kernels::FloatIsNanBits(-0.0f));
	static_assert(!kernels::FloatIsNanBits(std::numeric_limits<float>::infinity()));
	static_assert(kernels::FloatIsNanBits(std::numeric_limits<float>::quiet_NaN()));
	static_assert(!kernels::DoubleIsNanBits(0.0));
	static_assert(!kernels::DoubleIsNanBits(std::numeric_limits<double>::infinity()));
	static_assert(kernels::DoubleIsNanBits(std::numeric_limits<double>::quiet_NaN()));
	static_assert(kernels::SignMagnitudeBitsFromFold16(0) == 0);
	static_assert(kernels::SignMagnitudeBitsFromFold16(1) == 1);
	static_assert(kernels::SignMagnitudeBitsFromFold16(0x8000u) == 16);
	static_assert(kernels::SignMagnitudeBitsFromFold32(0) == 0);
	static_assert(kernels::SignMagnitudeBitsFromFold32(1u << 30) == 31);
	static_assert(kernels::SignMagnitudeBitsFromFold(0) == 0);
	static_assert(kernels::SignMagnitudeBitsFromFold(uint64_t{1} << 63) == 64);

	/* std::span on CompiledPlanArena */
	CompiledPlanArenaBuilder builder;
	auto *hdr = builder.ReserveHeader<TestHeader>();
	hdr->magic = kCompiledPlanMagic;
	const uint64_t vals[] = {10, 20, 30, 40};
	const RelSlice<uint64_t> slice = builder.AppendSpan(std::span<const uint64_t>{vals});
	hdr = builder.MutableHeader<TestHeader>();
	hdr->u64_slice = slice;
	FrozenCompiledPlan frozen = builder.Freeze();
	const auto *rhdr = frozen.Header<TestHeader>();
	assert(rhdr != nullptr);
	const std::span<const uint64_t> resolved = rhdr->u64_slice.ResolveSpan(frozen.data(), frozen.size());
	assert(resolved.size() == 4);
	assert(resolved[0] == 10 && resolved[3] == 40);
	const RelSlice<uint64_t> empty_slice{};
	assert(empty_slice.ResolveSpan(frozen.data(), frozen.size()).empty());

	/* std::span on DataChunk, SelectionVector, ColumnVector, and bitmask_util */
	auto chunk = std::make_unique<DataChunk<kDefaultChunkCapacity>>();
	chunk->count = 4;
	int64_t *col0 = chunk->int64_col(0);
	col0[0] = 11; col0[1] = 22; col0[2] = 33; col0[3] = 44;
	const std::span<const int64_t> col_span = chunk->col(0).TryFlatSpan<int64_t>(chunk->count);
	assert(col_span.size() == 4 && col_span[0] == 11 && col_span[3] == 44);
	assert(chunk->col(0).TryFlatSpan<int32_t>(chunk->count).empty());
	assert(chunk->col(0).TryFlatSpan<int64_t>(0).empty());

	const uint16_t sel_rows[] = {1, 3};
	chunk->set_selection(std::span<const uint16_t>{sel_rows});
	const std::span<const uint16_t> sel_view = chunk->sel_view();
	assert(sel_view.size() == 2 && sel_view[0] == 1 && sel_view[1] == 3);
	auto mut_sel = chunk->sel.mutable_view(chunk->buffer_pool(), 4, 2);
	assert(mut_sel.size() == 4 && mut_sel[0] == 1 && mut_sel[1] == 3);
	chunk->clear_selection();
	assert(chunk->sel_view().empty());

	const uint8_t zeros[] = {0, 0, 0};
	const uint8_t nonzero[] = {0, 2, 0};
	assert(!bitmask_util::AnyNonZero(std::span<const uint8_t>{zeros}));
	assert(bitmask_util::AnyNonZero(std::span<const uint8_t>{nonzero}));
	assert(!bitmask_util::AnyNonZero(std::span<const uint8_t>{}));
}

}  // namespace

int
main()
{
	TestAlignmentAndRelocation();
	TestOverflowRejection();
	TestLoadRuntimeParamRebindAndShortCircuit();
	TestZeroCopyExprProgramViewAndDeepScratchRegisters();
	TestReleaseBoundsAndAlignmentChecks();
	TestCpp20ConceptsSpansAndBitHelpers();
	std::printf("compiled_plan_arena_unit: PASS\n");
	return 0;
}
