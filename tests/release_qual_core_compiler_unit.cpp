/*
 * tests/release_qual_core_compiler_unit.cpp
 *
 * Release Qualification C++ unit tests covering:
 *  1. FrozenCompiledPlan true relocation, destruction of compile-time objects,
 *     byte-for-byte immutability, multi-worker independent state attach,
 *     repeated execution with distinct runtime parameters, and bounds/alignment checks.
 *  2. DataChunk<2048> capacity boundaries (0, 1, 2, N-1, N, and multi-chunk N+1..2N+1),
 *     non-contiguous & duplicate selection vectors, reset/reuse without stale state,
 *     and string heap ownership after source chunk destruction.
 *  3. Optimizer logical rewrite & physical planning invariants (FilterPushdown,
 *     RemoveUnusedColumns, PredicatePropagation, JoinOrderOptimizer with MockStatsProvider,
 *     and Outer Join NULL-extension filter safety).
 *  4. Aggregate state kernel combine-order and partition-split invariance across
 *     single-batch vs multi-partition combines.
 */

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "expression/eval_batch.hpp"
#include "expression/expr_compiler.hpp"
#include "expression/expr_executor.hpp"
#include "expression/expression.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/agg_state_kernels.hpp"
#include "optimizer/logical_operator.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "rules/optimizer_core.hpp"
#include "types/decimal.hpp"
#include "types/logical_type.hpp"
#include "vector/data_chunk.hpp"

namespace {

using namespace yaap::core;

static uint64_t
Fnv1aBytes(const void *data, size_t len) noexcept
{
	const auto *p = static_cast<const uint8_t *>(data);
	uint64_t h = 14695981039346656037ULL;
	for (size_t i = 0; i < len; ++i)
	{
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ULL;
	}
	return h;
}

struct alignas(64) QualPlanHeader {
	uint32_t            magic;
	uint32_t            version;
	uint32_t            total_bytes;
	uint32_t            pipeline_count;
	RelOffset           meta_offset;
	RelSlice<uint32_t>  pipeline_ids;
	FlatExprProgramDesc param_add_prog;
	FlatExprProgramDesc case_shortcircuit_prog;
};

struct QualPlanMeta {
	uint32_t output_cols;
	uint32_t param_count;
	uint64_t plan_tag;
};

static void
TestFrozenPlanRelocationImmutabilityAndMultiWorkerAttach()
{
	/* Phase 1: Compile two ExprPrograms & pack into FrozenCompiledPlan inside an inner scope
	 * so ALL compile-time ASTs, ExprPrograms, and CompiledPlanArenaBuilder are destroyed
	 * before relocation execution begins. */
	AlignedByteBuffer relocated_image;
	uint32_t frozen_size = 0;
	uint64_t frozen_checksum = 0;
	uint16_t add_out_slot = 0;
	uint16_t case_out_slot = 0;

	{
		ExprInputColumn col0{};
		col0.chunk_slot = 0;
		col0.storage_phys = PhysicalType::INT64;
		col0.type = LogicalType::Bigint();
		col0.primary_binding = yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}};
		col0.has_primary = true;
		const std::vector<ExprInputColumn> inputs{col0};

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

		/* Program 1: (col0 * $1) + $2 */
		auto mul_fn = std::make_unique<yaap::BoundFunctionExpression>("*");
		mul_fn->return_type = LogicalType::Bigint();
		mul_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			col0.primary_binding, "t", "x", LogicalType::Bigint()));
		mul_fn->children.push_back(std::make_unique<yaap::BoundParamExpression>(
			1, 20, -1, 0, "$1", LogicalType::Bigint()));

		auto add_fn = std::make_unique<yaap::BoundFunctionExpression>("+");
		add_fn->return_type = LogicalType::Bigint();
		add_fn->children.push_back(std::move(mul_fn));
		add_fn->children.push_back(std::make_unique<yaap::BoundParamExpression>(
			2, 20, -1, 0, "$2", LogicalType::Bigint()));

		ExprProgram p1;
		uint16_t next1 = 1;
		ExprCompileResult res1{};
		assert(CompileExpr(add_fn.get(), p1, next1, inputs, nullptr, res1, false, nullptr, &binder));
		add_out_slot = res1.slot;

		/* Program 2: CASE WHEN col0 > 0 THEN 1000 / col0 ELSE $1 END */
		auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Bigint());
		auto cmp_gt = yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				col0.primary_binding, "t", "x", LogicalType::Bigint()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(0, "0")));
		auto div_fn = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_fn->return_type = LogicalType::Bigint();
		div_fn->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1000, "1000")));
		div_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			col0.primary_binding, "t", "x", LogicalType::Bigint()));
		yaap::CaseCheck chk;
		chk.when_expr = std::move(cmp_gt);
		chk.then_expr = std::move(div_fn);
		case_expr->case_checks.push_back(std::move(chk));
		case_expr->else_expr = std::make_unique<yaap::BoundParamExpression>(
			1, 20, -1, 0, "$1", LogicalType::Bigint());

		ExprProgram p2;
		uint16_t next2 = 2;
		ExprCompileResult res2{};
		assert(CompileExpr(case_expr.get(), p2, next2, inputs, nullptr, res2, false, nullptr, &binder));
		case_out_slot = res2.slot;

		CompiledPlanArenaBuilder builder;
		QualPlanHeader *hdr = builder.ReserveHeader<QualPlanHeader>();
		hdr->magic = kCompiledPlanMagic;
		hdr->version = 1;
		hdr->pipeline_count = 3;

		const QualPlanMeta meta{2u, 2u, 0xDEADBEEF12345678ULL};
		const RelOffset meta_off = builder.PackPod(meta);
		const std::vector<uint32_t> pids{10u, 20u, 30u};
		const RelSlice<uint32_t> pids_slice = builder.AppendVector(pids);
		const FlatExprProgramDesc fp1 = builder.PackExprProgram(p1);
		const FlatExprProgramDesc fp2 = builder.PackExprProgram(p2);

		/* Bounds / alignment validation on builder before Freeze() */
		bool threw_bad_align = false;
		try { (void) builder.AllocateRawBytes(16, 3); }
		catch (const std::invalid_argument &) { threw_bad_align = true; }
		assert(threw_bad_align);

		bool threw_oob_raw = false;
		try {
			RelOffset bogus{builder.CurrentBytes() + 64u};
			(void) builder.MutableRawPtr(bogus, 8);
		} catch (const std::out_of_range &) {
			threw_oob_raw = true;
		}
		assert(threw_oob_raw);

		bool threw_oob_slice = false;
		try {
			RelSlice<uint32_t> bogus{builder.CurrentBytes(), 4};
			(void) builder.MutableSlicePtr(bogus);
		} catch (const std::out_of_range &) {
			threw_oob_slice = true;
		}
		assert(threw_oob_slice);

		hdr = builder.MutableHeader<QualPlanHeader>();
		hdr->meta_offset = meta_off;
		hdr->pipeline_ids = pids_slice;
		hdr->param_add_prog = fp1;
		hdr->case_shortcircuit_prog = fp2;

		FrozenCompiledPlan frozen = builder.Freeze();
		frozen_size = frozen.size();
		assert(frozen_size > sizeof(QualPlanHeader));
		assert(frozen_size % kCompiledPlanAlignment == 0);
		assert(reinterpret_cast<uintptr_t>(frozen.data()) % kCompiledPlanAlignment == 0);

		/* Clone into an independent 64B-aligned buffer at a different virtual address */
		FrozenCompiledPlan cloned = frozen.Clone();
		assert(cloned.data() != frozen.data());
		assert(cloned.size() == frozen_size);
		assert(std::memcmp(cloned.data(), frozen.data(), frozen_size) == 0);

		relocated_image.ResizeZero(frozen_size);
		std::memcpy(relocated_image.data(), frozen.data(), frozen_size);
		assert(relocated_image.data() != frozen.data());
		assert(relocated_image.data() != cloned.data());

		frozen_checksum = Fnv1aBytes(relocated_image.data(), frozen_size);

		/* Destroy original frozen, cloned, builder, p1, p2, ASTs on scope exit. */
	}

	/* Phase 2: Attach two independent worker contexts to the relocated image */
	const auto *rhdr = reinterpret_cast<const QualPlanHeader *>(relocated_image.data());
	assert(rhdr->magic == kCompiledPlanMagic && rhdr->pipeline_count == 3);
	const QualPlanMeta *rmeta = rhdr->meta_offset.Resolve<QualPlanMeta>(relocated_image.data(), frozen_size);
	assert(rmeta != nullptr && rmeta->output_cols == 2 && rmeta->param_count == 2 &&
		   rmeta->plan_tag == 0xDEADBEEF12345678ULL);
	const uint32_t *rpids = rhdr->pipeline_ids.Resolve(relocated_image.data(), frozen_size);
	assert(rpids != nullptr && rpids[0] == 10u && rpids[1] == 20u && rpids[2] == 30u);

	struct WorkerState {
		ExprProgram add_prog;
		ExprProgram case_prog;
		DataChunk<kDefaultChunkCapacity> chunk;
		ExprScratchBank scratch;
	};

	auto make_worker = [&]() {
		auto w = std::make_unique<WorkerState>();
		w->add_prog = CompiledPlanArenaBuilder::BindExprProgramView(
			relocated_image.data(), frozen_size, rhdr->param_add_prog);
		w->case_prog = CompiledPlanArenaBuilder::BindExprProgramView(
			relocated_image.data(), frozen_size, rhdr->case_shortcircuit_prog);
		w->add_prog.ResolveBindings();
		w->case_prog.ResolveBindings();
		w->scratch.ReserveSlots(std::max(w->add_prog.max_scratch_slots, w->case_prog.max_scratch_slots));
		return w;
	};

	auto w1 = make_worker();
	auto w2 = make_worker();

	/* Execute Worker 1 and Worker 2 interleaved with distinct inputs & runtime parameters */
	auto run_worker_pass = [&](WorkerState &w,
							   const std::vector<int64_t> &xs,
							   const std::vector<bool> &nulls,
							   int64_t p1_val, bool p1_null,
							   int64_t p2_val, bool p2_null) {
		w.chunk.reset_lightweight();
		w.chunk.count = static_cast<uint16_t>(xs.size());
		for (size_t i = 0; i < xs.size(); ++i)
		{
			w.chunk.int64_col(0)[i] = xs[i];
			w.chunk.set_row_null(0, static_cast<uint16_t>(i), nulls[i]);
		}
		RuntimeParamEntry params[2]{};
		params[0].bank_type = PhysicalType::INT64;
		params[0].is_null = p1_null ? 1 : 0;
		params[0].val.i64 = p1_val;
		params[1].bank_type = PhysicalType::INT64;
		params[1].is_null = p2_null ? 1 : 0;
		params[1].val.i64 = p2_val;

		EvalBatchArena arena(w.chunk, &w.scratch);
		EvalBatch batch{};
		batch.physical_count = w.chunk.count;
		batch.arena = &arena;
		EvalCtx ctx{};
		ctx.mask_frame_pool = &w.scratch.mask_frame_pool;
		ctx.runtime_params.entries = params;
		ctx.runtime_params.count = 2;

		ExprExecutor::Execute(ctx, batch, w.add_prog);
		ExprExecutor::Execute(ctx, batch, w.case_prog);
	};

	/* Run 1: W1 with ($1=3, $2=7), W2 with ($1=-5, $2=100) */
	run_worker_pass(*w1, {0, 10, -4, 5}, {false, false, false, true}, 3, false, 7, false);
	run_worker_pass(*w2, {20, 0, 25, 0}, {false, false, false, true}, -5, false, 100, false);

	/* Verify W1 results were NOT polluted by W2 */
	assert(!w1->chunk.is_null(add_out_slot, 0) && w1->chunk.get_int64(add_out_slot, 0) == 7);
	assert(!w1->chunk.is_null(add_out_slot, 1) && w1->chunk.get_int64(add_out_slot, 1) == 37);
	assert(!w1->chunk.is_null(add_out_slot, 2) && w1->chunk.get_int64(add_out_slot, 2) == -5);
	assert(w1->chunk.is_null(add_out_slot, 3));
	/* CASE: x=0 -> else($1=3) without div0; x=10 -> 100; x=-4 -> 3; x=NULL -> 3 */
	assert(w1->chunk.get_int64(case_out_slot, 0) == 3);
	assert(w1->chunk.get_int64(case_out_slot, 1) == 100);
	assert(w1->chunk.get_int64(case_out_slot, 2) == 3);
	assert(w1->chunk.get_int64(case_out_slot, 3) == 3);

	/* Verify W2 results */
	assert(w2->chunk.get_int64(add_out_slot, 0) == 0);
	assert(w2->chunk.get_int64(add_out_slot, 1) == 100);
	assert(w2->chunk.get_int64(add_out_slot, 2) == -25);
	assert(w2->chunk.is_null(add_out_slot, 3));
	assert(w2->chunk.get_int64(case_out_slot, 0) == 50);
	assert(w2->chunk.get_int64(case_out_slot, 1) == -5);
	assert(w2->chunk.get_int64(case_out_slot, 2) == 40);
	assert(w2->chunk.get_int64(case_out_slot, 3) == -5);

	/* Run 2: Repeated execution on W1 with NULL $1 -> verify zero stale state from Run 1 */
	run_worker_pass(*w1, {0, 10}, {false, false}, 0, true, 9, false);
	assert(w1->chunk.is_null(add_out_slot, 0));
	assert(w1->chunk.is_null(add_out_slot, 1));
	assert(w1->chunk.is_null(case_out_slot, 0));
	assert(!w1->chunk.is_null(case_out_slot, 1) && w1->chunk.get_int64(case_out_slot, 1) == 100);

	/* Phase 3: Verify immutable FrozenCompiledPlan image was NEVER modified bit-for-bit */
	assert(Fnv1aBytes(relocated_image.data(), frozen_size) == frozen_checksum);
}

static void
TestDataChunkBoundarySizesReuseAndOwnership()
{
	constexpr uint16_t N = kDefaultChunkCapacity; /* 2048 */
	const std::vector<size_t> total_sizes = {
		0, 1, 2,
		static_cast<size_t>(N - 1),
		static_cast<size_t>(N),
		static_cast<size_t>(N + 1),
		static_cast<size_t>(2 * N - 1),
		static_cast<size_t>(2 * N),
		static_cast<size_t>(2 * N + 1),
	};

	DataChunk<N> chunk;
	for (size_t total : total_sizes)
	{
		size_t consumed = 0;
		int64_t running_sum = 0;
		size_t non_null_cnt = 0;
		int batch_idx = 0;

		while (consumed < total || (total == 0 && batch_idx == 0))
		{
			chunk.reset_lightweight();
			const uint16_t batch_n = static_cast<uint16_t>(
				std::min<size_t>(N, total - consumed));
			chunk.count = batch_n;

			for (uint16_t r = 0; r < batch_n; ++r)
			{
				const size_t gid = consumed + r;
				chunk.int64_col(0)[r] = static_cast<int64_t>(gid * 3 + 1);
				const bool is_n = (gid % 7 == 0);
				chunk.set_row_null(0, r, is_n);
				if (!is_n)
				{
					const std::string s = (gid % 2 == 0)
						? ("s_" + std::to_string(gid))
						: ("long_heap_string_payload_value_" + std::to_string(gid));
					chunk.string_col(1)[r] = chunk.store_column_string_bytes(
						1, s.data(), static_cast<uint32_t>(s.size()));
					chunk.set_valid(1, r);
				}
				else
				{
					chunk.set_null(1, r);
				}
			}

			/* Non-contiguous selection vector keeping odd-indexed rows in reverse order */
			if (batch_n >= 4)
			{
				std::vector<uint16_t> sel;
				for (int r = static_cast<int>(batch_n) - 1; r >= 0; --r)
				{
					if (r % 2 == 1)
						sel.push_back(static_cast<uint16_t>(r));
				}
				chunk.set_selection(sel.data(), static_cast<uint16_t>(sel.size()));
				assert(chunk.logical_count() == sel.size());
				chunk.compact_selection();
				assert(!chunk.has_selection && chunk.count == sel.size());
				for (uint16_t i = 0; i < chunk.count; ++i)
				{
					const size_t gid = consumed + sel[i];
					if (gid % 7 == 0)
					{
						assert(chunk.is_null(0, i) && chunk.is_null(1, i));
					}
					else
					{
						assert(!chunk.is_null(0, i));
						assert(chunk.get_int64(0, i) == static_cast<int64_t>(gid * 3 + 1));
						running_sum += chunk.get_int64(0, i);
						++non_null_cnt;
					}
				}
			}
			else
			{
				for (uint16_t r = 0; r < batch_n; ++r)
				{
					const size_t gid = consumed + r;
					if (gid % 7 == 0)
						assert(chunk.is_null(0, r) && chunk.is_null(1, r));
					else
					{
						running_sum += chunk.get_int64(0, r);
						++non_null_cnt;
					}
				}
			}

			consumed += batch_n;
			++batch_idx;
			if (total == 0)
				break;
		}
		assert(consumed == total);
		if (total == 0)
			assert(non_null_cnt == 0 && running_sum == 0);
	}

	/* Verify string heap ownership survives after source chunk is completely destroyed */
	DataChunk<N> survivor;
	{
		DataChunk<N> ephemeral;
		ephemeral.count = 3;
		const char *s0 = "inline_12b";
		const char *s1 = "heap_allocated_string_longer_than_12_bytes_001";
		const char *s2 = "heap_allocated_string_longer_than_12_bytes_002_with_more_chars";
		ephemeral.string_col(0)[0] = ephemeral.store_column_string_bytes(0, s0, static_cast<uint32_t>(std::strlen(s0)));
		ephemeral.string_col(0)[1] = ephemeral.store_column_string_bytes(0, s1, static_cast<uint32_t>(std::strlen(s1)));
		ephemeral.string_col(0)[2] = ephemeral.store_column_string_bytes(0, s2, static_cast<uint32_t>(std::strlen(s2)));
		survivor.count = 3;
		survivor.ReferenceColumn(0, ephemeral, 0);
		/* ephemeral destroyed here */
	}
	assert(std::memcmp(survivor.get_string_ptr(0, 0), "inline_12b", 10) == 0);
	assert(std::memcmp(survivor.get_string_ptr(0, 1), "heap_allocated_string_longer_than_12_bytes_001", 46) == 0);
	assert(std::memcmp(survivor.get_string_ptr(0, 2), "heap_allocated_string_longer_than_12_bytes_002_with_more_chars", 62) == 0);

	/* Duplicate selection vector indices (e.g. join fan-out) */
	DataChunk<N> dup;
	dup.count = 3;
	dup.int64_col(0)[0] = 100;
	dup.int64_col(0)[1] = 200;
	dup.set_null(0, 2);
	const uint16_t dup_sel[5] = {1, 1, 2, 0, 1};
	dup.set_selection(dup_sel, 5);
	dup.compact_selection();
	assert(dup.count == 5);
	assert(dup.get_int64(0, 0) == 200);
	assert(dup.get_int64(0, 1) == 200);
	assert(dup.is_null(0, 2));
	assert(dup.get_int64(0, 3) == 100);
	assert(dup.get_int64(0, 4) == 200);
}

static void
TestOptimizerRewriteInvariants()
{
	class MockStats final : public yaap::StatsProvider {
	public:
		bool PopulateGetStats(const yaap::LogicalGet &get, yaap::RelationStats &out) const override
		{
			const size_t card = (get.table_name == "big_fact") ? 1000000 : 100;
			out.cardinality = card;
			out.stats_initialized = true;
			out.table_name = get.table_name;
			for (size_t i = 0; i < get.output_names.size(); ++i)
			{
				yaap::ColumnStats cs{};
				cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
				cs.base_cardinality = card;
				cs.base_table_index = get.table_index.index;
				cs.has_stats = true;
				cs.has_catalog_stats = true;
				cs.distinct.distinct_count = std::min<size_t>(card, 100);
				cs.base_distinct_count = cs.distinct.distinct_count;
				out.column_distinct_count.push_back(cs.distinct);
				out.column_names.push_back(get.output_names[i]);
				out.column_stats[yaap::MakeColumnBindingKey(cs.binding)] = cs;
			}
			return true;
		}
		double EstimateComparisonSelectivity(
			const yaap::ColumnStats &, const yaap::BoundConstantExpression *, const std::string &) const override
		{
			return 0.05;
		}
		double EstimateCombinedSelectivity(
			const yaap::ColumnStats &, const std::vector<yaap::ColumnFilterConstraint> &) const override
		{
			return -1.0;
		}
	};

	auto make_get = [](size_t tid, const char *name, size_t ncols) {
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, tid, 1000u + tid, name);
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{c});
		}
		return g;
	};

	/* 1. FilterPushdown + RemoveUnusedColumns:
	 *    SELECT c0 FROM (SELECT c0, c1, c2 FROM big_fact) WHERE c0 = 42
	 *    Unused columns c1, c2 should be pruned from LogicalGet! */
	{
		auto g = make_get(1, "big_fact", 3);
		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));
		proj->output_names = {"c0"};
		proj->children.push_back(std::move(g));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"p", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(42, "42"))));
		flt->children.push_back(std::move(proj));

		MockStats stats;
		yaap::LogicalOptimizer opt(&stats);
		auto out = opt.Optimize(std::move(flt));
		assert(out != nullptr);

		/* Find LogicalGet in optimized tree and verify column pruning & filter folding */
		const yaap::LogicalGet *found_get = nullptr;
		std::vector<const yaap::LogicalOperator *> stack{out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_GET)
				found_get = static_cast<const yaap::LogicalGet *>(cur);
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(found_get != nullptr);
		assert(found_get->projected_columns.size() == 1);
		assert(found_get->projected_columns[0].index == 0);
		assert(!found_get->filters.empty());
	}

	/* 2. Inner Join + PredicatePropagation:
	 *    big_fact INNER JOIN small_dim ON big_fact.c0 = small_dim.c0 WHERE small_dim.c0 = 7
	 *    Verify optimizer preserves both tables and produces valid join plan with cardinality stats. */
	{
		auto left = make_get(1, "big_fact", 2);
		auto right = make_get(2, "small_dim", 2);

		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		join->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"big_fact", "big_fact_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"small_dim", "small_dim_c0", LogicalType::Integer())));
		join->children.push_back(std::move(left));
		join->children.push_back(std::move(right));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"small_dim", "small_dim_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7"))));
		flt->children.push_back(std::move(join));

		MockStats stats;
		yaap::LogicalOptimizer opt(&stats);
		auto out = opt.Optimize(std::move(flt));
		assert(out != nullptr);
		assert(out->estimated_cardinality > 0);

		/* Both relations must still be present and predicate should propagate to big_fact */
		int get_count = 0;
		bool fact_has_filter = false;
		std::vector<const yaap::LogicalOperator *> stack{out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_GET)
			{
				const auto *g = static_cast<const yaap::LogicalGet *>(cur);
				++get_count;
				if (g->table_name == "big_fact" && !g->filters.empty())
					fact_has_filter = true;
			}
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(get_count == 2);
		assert(fact_has_filter);
	}

	auto make_fn = [](const char *name, LogicalType ret) {
		auto fn = std::make_unique<yaap::BoundFunctionExpression>(name);
		fn->return_type = ret;
		return fn;
	};

	/* 3. Constant-NULL folding + De Morgan NOT(OR):
	 *    WHERE NOT (c0 < NULL OR c0 > c1 / 0)
	 *    Must fold to statically FALSE and clear dead division-by-zero from LogicalGet::filters. */
	{
		auto g = make_get(1, "big_fact", 2);
		auto div_zero = make_fn("/", LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"big_fact", "big_fact_c1", LogicalType::Integer()));
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));

		auto or_expr = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
		or_expr->children.push_back(yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"big_fact", "big_fact_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()))));
		or_expr->children.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"big_fact", "big_fact_c0", LogicalType::Integer()),
			std::move(div_zero)));

		auto not_expr = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::NOT);
		not_expr->children.push_back(std::move(or_expr));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(std::move(not_expr));
		flt->children.push_back(std::move(g));

		MockStats stats;
		yaap::LogicalOptimizer opt(&stats);
		auto out = opt.Optimize(std::move(flt));
		assert(out != nullptr);

		const yaap::LogicalGet *found_get = nullptr;
		std::vector<const yaap::LogicalOperator *> stack{out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_GET)
				found_get = static_cast<const yaap::LogicalGet *>(cur);
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(found_get != nullptr);
		assert(!found_get->filters.empty());
		for (const auto &fe : found_get->filters)
		{
			assert(fe->type == yaap::ExpressionType::BOUND_CONSTANT);
			const auto *fc = static_cast<const yaap::BoundConstantExpression *>(fe.get());
			assert(!fc->IsNull() && fc->return_type.id == LogicalTypeId::BOOLEAN && fc->val.GetInt64() == 0);
		}
	}

	/* 4. HAVING NULL IS NOT NULL empties child WHERE filter & LogicalGet::filters. */
	{
		auto g = make_get(1, "big_fact", 2);
		auto div_zero = make_fn("/", LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));

		auto where_flt = std::make_unique<yaap::LogicalFilter>();
		where_flt->expressions.push_back(yaap::MakeBoundComparison(
			"=", std::move(div_zero),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
		where_flt->children.push_back(std::move(g));

		auto agg = std::make_unique<yaap::LogicalAggregate>(yaap::TableIndex{2}, yaap::TableIndex{3});
		agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));
		agg->children.push_back(std::move(where_flt));

		auto is_not_null = make_fn("is_not_null", LogicalType::Boolean());
		is_not_null->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		auto having_flt = std::make_unique<yaap::LogicalFilter>();
		having_flt->expressions.push_back(std::move(is_not_null));
		having_flt->children.push_back(std::move(agg));

		MockStats stats;
		yaap::LogicalOptimizer opt(&stats);
		auto out = opt.Optimize(std::move(having_flt));
		assert(out != nullptr);

		/* Every LogicalGet and LogicalFilter in the tree must have only Boolean(false) */
		std::vector<const yaap::LogicalOperator *> stack{out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_GET)
			{
				const auto *lg = static_cast<const yaap::LogicalGet *>(cur);
				assert(!lg->filters.empty());
				for (const auto &fe : lg->filters)
					assert(fe->type == yaap::ExpressionType::BOUND_CONSTANT);
			}
			else if (cur->type == yaap::LogicalOperatorType::LOGICAL_FILTER)
			{
				const auto *lf = static_cast<const yaap::LogicalFilter *>(cur);
				assert(!lf->expressions.empty());
				for (const auto &fe : lf->expressions)
					assert(fe->type == yaap::ExpressionType::BOUND_CONSTANT);
			}
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
	}

	/* 5. Projection strict-NULL folding & non-strict preservation:
	 *    SELECT (c0 / 0) * CAST(NULL AS INT), COALESCE(NULL, c0), (NULL IS NULL) FROM big_fact */
	{
		auto g = make_get(1, "big_fact", 1);
		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});

		auto div_zero = make_fn("/", LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		auto cast_null = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Bigint())),
			LogicalType::Integer());
		auto mul_null = make_fn("*", LogicalType::Integer());
		mul_null->children.push_back(std::move(div_zero));
		mul_null->children.push_back(std::move(cast_null));

		auto coal = make_fn("coalesce", LogicalType::Integer());
		coal->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		coal->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));

		auto is_null = make_fn("is_null", LogicalType::Boolean());
		is_null->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));

		proj->expressions.push_back(std::move(mul_null));
		proj->expressions.push_back(std::move(coal));
		proj->expressions.push_back(std::move(is_null));
		proj->output_names = {"p0", "p1", "p2"};
		proj->children.push_back(std::move(g));

		yaap::FilterPushdown fp;
		auto out = fp.Optimize(std::move(proj));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		const auto *op_proj = static_cast<const yaap::LogicalProjection *>(out.get());
		assert(op_proj->expressions.size() == 3);
		assert(op_proj->expressions[0]->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(op_proj->expressions[0].get())->IsNull());
		assert(op_proj->expressions[1]->type == yaap::ExpressionType::BOUND_FUNCTION);
		assert(op_proj->expressions[2]->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(!static_cast<const yaap::BoundConstantExpression *>(op_proj->expressions[2].get())->IsNull());
	}

	/* 6. Non-inner joins (JOIN_MARK and JOIN_ANTI for NULL NOT IN (SELECT ...))
	 *    must preserve their RHS references in join conditions before PushJoinConditionFilters.
	 *    - On null-aware JOIN_MARK, NULL = id stays in join->conditions.
	 *    - On JOIN_ANTI, IS NOT FALSE(NULL = id) retains its inner_t reference and is pushed
	 *      to the right child (leaving join->conditions empty, never stuck as Boolean(true)). */
	{
		auto left = make_get(1, "outer_t", 1);
		auto right = make_get(2, "inner_t", 1);
		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK);
		join->null_aware_mark = true;
		join->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"inner_t", "inner_t_c0", LogicalType::Integer())));
		join->children.push_back(std::move(left));
		join->children.push_back(std::move(right));

		yaap::FilterPushdown fp;
		auto out = fp.Optimize(std::move(join));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *mj = static_cast<const yaap::LogicalComparisonJoin *>(out.get());
		assert(mj->conditions.size() == 1);
		assert(mj->conditions[0]->type == yaap::ExpressionType::BOUND_FUNCTION);
	}
	{
		auto left = make_get(1, "outer_t", 1);
		auto right = make_get(2, "inner_t", 1);
		auto eq_null = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"inner_t", "inner_t_c0", LogicalType::Integer()));
		auto is_not_false = make_fn("is_not_false", LogicalType::Boolean());
		is_not_false->children.push_back(std::move(eq_null));

		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_ANTI);
		join->conditions.push_back(std::move(is_not_false));
		join->children.push_back(std::move(left));
		join->children.push_back(std::move(right));

		yaap::FilterPushdown fp;
		auto out = fp.Optimize(std::move(join));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *aj = static_cast<const yaap::LogicalComparisonJoin *>(out.get());
		assert(aj->conditions.empty());
		assert(aj->children[1]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
	}

	/* 7. Filter conjunct cost ordering: cheaper predicate runs before heavy arithmetic chain. */
	{
		auto g = make_get(1, "big_fact", 2);
		auto mul1 = make_fn("*", LogicalType::Integer());
		mul1->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));
		mul1->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"big_fact", "big_fact_c1", LogicalType::Integer()));
		auto mul2 = make_fn("*", LogicalType::Integer());
		mul2->children.push_back(std::move(mul1));
		mul2->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(77, "77")));
		auto heavy = make_fn("is_not_null", LogicalType::Boolean());
		heavy->children.push_back(std::move(mul2));

		auto light = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"big_fact", "big_fact_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(std::move(heavy));
		flt->expressions.push_back(std::move(light));
		flt->children.push_back(std::move(g));

		yaap::FilterPushdown fp;
		auto out = fp.Optimize(std::move(flt));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		const auto *of = static_cast<const yaap::LogicalFilter *>(out.get());
		assert(of->expressions.size() == 2);
		assert(static_cast<const yaap::BoundFunctionExpression *>(of->expressions[0].get())->function_name == "=");
		assert(static_cast<const yaap::BoundFunctionExpression *>(of->expressions[1].get())->function_name == "is_not_null");
	}
}

static void
TestAggregateCombinePartitionInvariance()
{
	using yaap::core::agg_kernels::DecimalSumStateOps;
	using yaap::core::agg_kernels::Int64MinMaxOps;
	using yaap::core::agg_kernels::WelfordStddevStateOps;

	const std::vector<int64_t> vals = {
		-5000, 0, 17, 999999, -123456, 42, 42, 1000000000LL, -999999999LL, 7
	};

	/* Single state vs 3-way split combined in two orders: (A+B)+C and A+(B+C), plus empty state */
	alignas(16) uint8_t single[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t p0[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t p1[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t p2[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t empty[DecimalSumStateOps::kStateSize]{};

	for (size_t i = 0; i < vals.size(); ++i)
	{
		const NumericWideInt w = WideIntFromInt64(vals[i]);
		DecimalSumStateOps::AddValue(single, w);
		uint8_t *dst = (i % 3 == 0) ? p0 : ((i % 3 == 1) ? p1 : p2);
		DecimalSumStateOps::AddValue(dst, w);
	}

	alignas(16) uint8_t ord1[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t ord2[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::Combine(ord1, p0);
	DecimalSumStateOps::Combine(ord1, empty);
	DecimalSumStateOps::Combine(ord1, p1);
	DecimalSumStateOps::Combine(ord1, p2);

	alignas(16) uint8_t bc[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::Combine(bc, p1);
	DecimalSumStateOps::Combine(bc, p2);
	DecimalSumStateOps::Combine(ord2, p0);
	DecimalSumStateOps::Combine(ord2, bc);

	bool hv0 = false, sp0 = false, hv1 = false, sp1 = false, hv2 = false, sp2 = false;
	NumericWideInt s0 = 0, s1 = 0, s2 = 0;
	assert(DecimalSumStateOps::TryFinalizeSum(single, hv0, sp0, s0));
	assert(DecimalSumStateOps::TryFinalizeSum(ord1, hv1, sp1, s1));
	assert(DecimalSumStateOps::TryFinalizeSum(ord2, hv2, sp2, s2));
	assert(hv0 && hv1 && hv2 && !sp0 && !sp1 && !sp2);
	assert(s0 == s1 && s1 == s2);

	NumericWideInt a0 = 0, a1 = 0, a2 = 0;
	assert(DecimalSumStateOps::TryFinalizeAvg(single, 1000, hv0, sp0, a0));
	assert(DecimalSumStateOps::TryFinalizeAvg(ord1, 1000, hv1, sp1, a1));
	assert(DecimalSumStateOps::TryFinalizeAvg(ord2, 1000, hv2, sp2, a2));
	assert(a0 == a1 && a1 == a2);

	/* Int64MinMaxOps combine invariance */
	alignas(8) uint8_t mn_s[Int64MinMaxOps::kWithFlagStateSize];
	alignas(8) uint8_t mn_0[Int64MinMaxOps::kWithFlagStateSize];
	alignas(8) uint8_t mn_1[Int64MinMaxOps::kWithFlagStateSize];
	alignas(8) uint8_t mn_e[Int64MinMaxOps::kWithFlagStateSize];
	Int64MinMaxOps::InitWithFlag(mn_s);
	Int64MinMaxOps::InitWithFlag(mn_0);
	Int64MinMaxOps::InitWithFlag(mn_1);
	Int64MinMaxOps::InitWithFlag(mn_e);
	for (size_t i = 0; i < vals.size(); ++i)
	{
		Int64MinMaxOps::UpdateWithFlag(mn_s, vals[i], false);
		Int64MinMaxOps::UpdateWithFlag((i % 2 == 0) ? mn_0 : mn_1, vals[i], false);
	}
	Int64MinMaxOps::CombineWithFlag(mn_0, mn_e, false);
	Int64MinMaxOps::CombineWithFlag(mn_0, mn_1, false);
	int64_t r_s = 0, r_c = 0;
	assert(Int64MinMaxOps::FinalizeWithFlag(mn_s, r_s));
	assert(Int64MinMaxOps::FinalizeWithFlag(mn_0, r_c));
	assert(r_s == r_c && r_s == -999999999LL);

	/* WelfordStddevStateOps single vs split */
	alignas(8) uint8_t ws[WelfordStddevStateOps::kStateSize];
	alignas(8) uint8_t w0[WelfordStddevStateOps::kStateSize];
	alignas(8) uint8_t w1[WelfordStddevStateOps::kStateSize];
	WelfordStddevStateOps::Init(ws);
	WelfordStddevStateOps::Init(w0);
	WelfordStddevStateOps::Init(w1);
	const double fvals[] = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
	for (size_t i = 0; i < 6; ++i)
	{
		WelfordStddevStateOps::UpdateFinite(ws, fvals[i]);
		WelfordStddevStateOps::UpdateFinite((i < 3) ? w0 : w1, fvals[i]);
	}
	WelfordStddevStateOps::Combine(w0, w1);
	NumericWideInt sd_s = 0, sd_c = 0;
	WelfordStddevStateOps::FinalizeScaledSampleStddev(ws, 1000, hv0, sp0, sd_s);
	WelfordStddevStateOps::FinalizeScaledSampleStddev(w0, 1000, hv1, sp1, sd_c);
	assert(hv0 && hv1 && !sp0 && !sp1 && sd_s == sd_c);
}

}  // namespace

int
main()
{
	TestFrozenPlanRelocationImmutabilityAndMultiWorkerAttach();
	TestDataChunkBoundarySizesReuseAndOwnership();
	TestOptimizerRewriteInvariants();
	TestAggregateCombinePartitionInvariance();
	std::printf("release_qual_core_compiler_unit: ALL TESTS PASSED\n");
	return 0;
}
