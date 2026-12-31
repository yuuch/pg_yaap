#include "types/varnumeric_compare.hpp"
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
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "eval/eval_batch.hpp"
#include "optimizer/planner/lowering/dependent_join_preparation.hpp"
#include "optimizer/rewrite/semi_join_simplification.hpp"
#include "expression/expr_compiler.hpp"
#include "expression/expr_executor.hpp"
#include "expression/expression.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/agg_state_kernels.hpp"
#include "optimizer/access_path_provider.hpp"
#include "optimizer/physical/access_path_cost_model.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/logical_plan_verifier.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/physical/physical_plan_validator.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/physical/physical_capability_validator.hpp"
#include "optimizer/physical/physical_operator_selection.hpp"
#include "optimizer/physical/physical_plan_generator.hpp"
#include "optimizer/physical/physical_plan_normalizer.hpp"
#include "optimizer/physical/access_path_selection.hpp"
#include "optimizer/physical/physical_planner.hpp"
#include "optimizer/planner/decorrelation/decorrelate_dependent_join.hpp"
#include "optimizer/planner/decorrelation/decorrelate_rewrite_utils.hpp"
#include "optimizer/planner/lowering/delim_join_cleanup.hpp"
#include "optimizer/partition_pruner.hpp"
#include "optimizer/planner/logical_planner.hpp"
#include "optimizer/rewrite/column_pruning_rewriter.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/constant_propagation.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rewrite/mark_join_normalization.hpp"
#include "optimizer/rules/aggregation/correlated_aggregate_reuse.hpp"
#include "optimizer/rules/aggregation/eager_aggregation.hpp"
#include "optimizer/rules/aggregation/scalar_aggregate_fusion.hpp"
#include "optimizer/rules/aggregation/self_join_aggregate_rewrite.hpp"
#include "optimizer/rules/column_pruning.hpp"
#include "optimizer/rules/common_subplan/common_subplan_elimination.hpp"
#include "optimizer/rules/join_order/join_order_optimizer.hpp"
#include "optimizer/rules/logical_optimizer.hpp"
#include "optimizer/rewrite/empty_result_rewriter.hpp"
#include "optimizer/rewrite/projection_inlining.hpp"
#include "optimizer/rules/join/mark_join_simplification.hpp"
#include "optimizer/rules/join/outer_join_simplification.hpp"
#include "optimizer/rules/join/residual_join_filter_folding.hpp"
#include "optimizer/rules/limit/limit_pushdown.hpp"
#include "optimizer/rules/predicate/empty_result_pullup.hpp"
#include "optimizer/rules/projection/empty_projection_elimination.hpp"
#include "optimizer/rules/simplification/constant_simplification.hpp"
#include "optimizer/rules/subquery/onetime_gate_extraction.hpp"
#include "optimizer/rules/subquery/single_join_placement.hpp"
#include "optimizer/rules/predicate/filter_pushdown.hpp"
#include "optimizer/rules/predicate/predicate_ordering.hpp"
#include "optimizer/rules/predicate/predicate_propagation.hpp"
#include "optimizer/rules/predicate/scan_filter_folding.hpp"
#include "optimizer/rules/predicate/semi_join_simplification.hpp"
#include "optimizer/rules/window/window_rank_pushdown.hpp"
#include "optimizer/statistics/cardinality_estimator.hpp"
#include "optimizer/statistics/relation_statistics.hpp"
#include "optimizer/trace_logger.hpp"
#include "compiler/pipeline_compiler.hpp"
#include "compiler/pipeline_graph_builder.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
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
		bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
		{
			const size_t card = (get.table_name == "big_fact") ? 1000000 : 100;
			out.cardinality = card;
			for (size_t i = 0; i < get.output_names.size(); ++i)
			{
				yaap::ColumnStats cs{};
				cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
				cs.base_cardinality = card;
				cs.base_table_index = get.table_index.index;
				cs.SetHasCatalogStats();
				cs.distinct.distinct_count = std::min<size_t>(card, 100);
				cs.base_distinct_count = cs.distinct.distinct_count;
				cs.table_name = get.table_name;
				cs.column_name = get.output_names[i];
				out.column_stats[i] = cs;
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
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, 1000u + tid, name);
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

	/* 1b. Regression: JOIN ON single-table predicate pushdown with NO WHERE clause (shape.has_filter == false).
	 *     TPC-H Q13 shape: customer LEFT JOIN orders ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%'.
	 *     LogicalOptimizer must still run FilterPushdown when shape.has_join_conditions is true so the RHS predicate
	 *     pushes into LogicalGet::filters instead of staying as a row-by-row residual join condition. */
	{
		auto left = make_get(1, "customer", 1);
		auto right = make_get(2, "orders", 2);
		right->output_names[1] = "o_comment";
		right->output_types[1] = yaap::ColumnTypeInfo{LogicalType::Varchar()};

		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
		join->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"customer", "customer_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"orders", "orders_c0", LogicalType::Integer())));
		auto not_like = std::make_unique<yaap::BoundFunctionExpression>("not_like");
		not_like->return_type = LogicalType::Boolean();
		not_like->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
			"orders", "o_comment", LogicalType::Varchar()));
		not_like->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("%special%requests%")));
		join->conditions.push_back(std::move(not_like));
		join->children.push_back(std::move(left));
		join->children.push_back(std::move(right));

		MockStats stats;
		yaap::LogicalOptimizer opt(&stats);
		auto out = opt.Optimize(std::move(join));
		assert(out != nullptr);

		const yaap::LogicalGet *orders_get = nullptr;
		const yaap::LogicalComparisonJoin *left_join = nullptr;
		std::vector<const yaap::LogicalOperator *> stack{out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_GET)
			{
				const auto *lg = static_cast<const yaap::LogicalGet *>(cur);
				if (lg->table_name == "orders")
					orders_get = lg;
			}
			else if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
			{
				const auto *cj = static_cast<const yaap::LogicalComparisonJoin *>(cur);
				if (cj->join_type == yaap::JOIN_LEFT)
					left_join = cj;
			}
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(orders_get != nullptr);
		assert(left_join != nullptr);
		assert(left_join->conditions.size() == 1);
		assert(orders_get->filters.size() == 1);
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
	 *    - Non-throwing strict expr `c0 * CAST(NULL AS INT)` folds to NULL;
	 *    - Potentially-throwing strict expr `(c0 / 0) * CAST(NULL AS INT)` preserves the throwing child;
	 *    - `COALESCE(NULL, c0)` simplifies to `c0`; `COALESCE(c0, 1)` stays non-strict; `(NULL IS NULL)` folds to TRUE. */
	{
		auto g = make_get(1, "big_fact", 1);
		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});

		auto safe_col = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer());
		auto cast_null = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Bigint())),
			LogicalType::Integer());
		auto mul_null = make_fn("*", LogicalType::Integer());
		mul_null->children.push_back(std::move(safe_col));
		mul_null->children.push_back(std::move(cast_null));

		auto div_zero = make_fn("/", LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		auto cast_null2 = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Bigint())),
			LogicalType::Integer());
		auto throwing_mul_null = make_fn("*", LogicalType::Integer());
		throwing_mul_null->children.push_back(std::move(div_zero));
		throwing_mul_null->children.push_back(std::move(cast_null2));

		auto coal_simplify = make_fn("coalesce", LogicalType::Integer());
		coal_simplify->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		coal_simplify->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));

		auto coal_nonstrict = make_fn("coalesce", LogicalType::Integer());
		coal_nonstrict->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"big_fact", "big_fact_c0", LogicalType::Integer()));
		coal_nonstrict->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));

		auto is_null = make_fn("is_null", LogicalType::Boolean());
		is_null->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));

		proj->expressions.push_back(std::move(mul_null));
		proj->expressions.push_back(std::move(coal_simplify));
		proj->expressions.push_back(std::move(coal_nonstrict));
		proj->expressions.push_back(std::move(is_null));
		proj->expressions.push_back(std::move(throwing_mul_null));
		proj->output_names = {"p0", "p1", "p2", "p3", "p4"};
		proj->children.push_back(std::move(g));

		yaap::ConstantSimplification cs;
		auto out = cs.Optimize(std::move(proj));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		const auto *op_proj = static_cast<const yaap::LogicalProjection *>(out.get());
		assert(op_proj->expressions.size() == 5);
		assert(op_proj->expressions[0]->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(op_proj->expressions[0].get())->IsNull());
		/* COALESCE(NULL, c0) simplifies to c0 (not folded to NULL) */
		assert(op_proj->expressions[1]->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		/* COALESCE(c0, 1) stays non-strict BOUND_FUNCTION */
		assert(op_proj->expressions[2]->type == yaap::ExpressionType::BOUND_FUNCTION);
		assert(op_proj->expressions[3]->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(!static_cast<const yaap::BoundConstantExpression *>(op_proj->expressions[3].get())->IsNull());
		/* Throwing (c0 / 0) * NULL is NOT erased by optimizer NULL folding */
		assert(op_proj->expressions[4]->type == yaap::ExpressionType::BOUND_FUNCTION);
	}

	/* 6. Non-inner joins (JOIN_MARK and JOIN_ANTI for NULL NOT IN (SELECT ...))
	 *    must preserve their RHS references in join conditions before PushJoinConditionFilters.
	 *    - On null-aware JOIN_MARK, NULL = id stays in join->conditions.
	 *    - On JOIN_ANTI, IS NOT FALSE(NULL = id) retains its inner_t reference, pushes to
	 *      the right child (leaving join->conditions empty, never stuck as Boolean(true)),
	 *      and folds away the vacuous TRUE filter on the right child. */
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

		yaap::ConstantSimplification cs;
		yaap::FilterPushdown fp;
		auto out = fp.Optimize(cs.Optimize(fp.Optimize(std::move(join))));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *aj = static_cast<const yaap::LogicalComparisonJoin *>(out.get());
		assert(aj->conditions.empty());
		assert(aj->children[1]->type == yaap::LogicalOperatorType::LOGICAL_GET);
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

		yaap::PredicateOrdering po;
		auto out = po.Optimize(std::move(flt));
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

static void
TestClickHousePrewhereAndDictionaryDomainOptimizations()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. PREWHERE cost model & throw-safe conjunct ordering:
	 *    - Non-throwing predicates sort strictly by deform+eval cost:
	 *      INT32 `status = 1` < DECIMAL `amount > 10000` < VARCHAR `description LIKE '%refund%'`
	 *    - Throwing predicates (e.g. division `100 / d > 5`) stay AFTER all non-throwing
	 *      predicates and preserve their relative order under ScanFilterFolding. */
	{
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 2001u, "orders");
		g->output_names = {"status", "amount", "description", "d"};
		g->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Decimal(12, 2)},
			yaap::ColumnTypeInfo{LogicalType::Varchar()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
		};
		g->projected_columns = {
			yaap::ProjectionIndex{0},
			yaap::ProjectionIndex{1},
			yaap::ProjectionIndex{2},
			yaap::ProjectionIndex{3},
		};

		auto like_fn = std::make_unique<yaap::BoundFunctionExpression>("like");
		like_fn->return_type = LogicalType::Boolean();
		like_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}},
			"orders", "description", LogicalType::Varchar()));
		like_fn->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("%refund%")));

		auto dec_gt = yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
				"orders", "amount", LogicalType::Decimal(12, 2)),
			std::make_unique<yaap::BoundConstantExpression>(
				Value::Decimal(1000000, 12, 2, "10000.00")));

		auto int_eq = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"orders", "status", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));

		auto div_throw = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_throw->return_type = LogicalType::Integer();
		div_throw->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_throw->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(100, "100")));
		div_throw->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{3}},
			"orders", "d", LogicalType::Integer()));
		auto div_cmp = yaap::MakeBoundComparison(
			">",
			std::move(div_throw),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5")));

		assert(yaap::EstimateConjunctEvalCost(int_eq.get()) < yaap::EstimateConjunctEvalCost(dec_gt.get()));
		assert(yaap::EstimateConjunctEvalCost(dec_gt.get()) < yaap::EstimateConjunctEvalCost(like_fn.get()));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		/* Deliberately scramble order: throwing division FIRST, LIKE SECOND, DECIMAL THIRD, INT32 LAST */
		flt->expressions.push_back(std::move(div_cmp));
		flt->expressions.push_back(std::move(like_fn));
		flt->expressions.push_back(std::move(dec_gt));
		flt->expressions.push_back(std::move(int_eq));
		flt->children.push_back(std::move(g));

		yaap::FilterPushdown fp;
		yaap::ScanFilterFolding sff;
		yaap::PredicateOrdering po;
		auto out = po.Optimize(sff.Optimize(fp.Optimize(std::move(flt))));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_GET);
		const auto *og = static_cast<const yaap::LogicalGet *>(out.get());
		assert(og->filters.size() == 4);
		assert(static_cast<const yaap::BoundFunctionExpression *>(og->filters[0].get())->function_name == "=");
		assert(static_cast<const yaap::BoundFunctionExpression *>(og->filters[1].get())->function_name == ">");
		assert(static_cast<const yaap::BoundFunctionExpression *>(og->filters[1].get())->children[0]->type ==
		       yaap::ExpressionType::BOUND_COLUMN_REF);
		assert(static_cast<const yaap::BoundFunctionExpression *>(og->filters[2].get())->function_name == "like");
		/* Throwing division predicate must remain LAST after all non-throwing filters */
		const auto *last_fn = static_cast<const yaap::BoundFunctionExpression *>(og->filters[3].get());
		assert(last_fn->function_name == ">" &&
		       last_fn->children[0]->type == yaap::ExpressionType::BOUND_FUNCTION);
	}

	/* 1b. Among multiple potentially throwing predicates (e.g. checked INT32 mul chains),
	 *     cheaper throwing predicates must still be ordered before heavier ones (matching
	 *     PostgreSQL's order_qual_clauses) while staying after any non-throwing guard. */
	{
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 2002u, "tab2");
		g->output_names = {"col0", "col1", "col2"};
		g->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
		};
		g->projected_columns = {
			yaap::ProjectionIndex{0},
			yaap::ProjectionIndex{1},
			yaap::ProjectionIndex{2},
		};

		auto make_mul = [&](std::unique_ptr<yaap::Expression> a, std::unique_ptr<yaap::Expression> b) {
			auto fn = std::make_unique<yaap::BoundFunctionExpression>("*");
			fn->return_type = LogicalType::Integer();
			fn->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kMulI32Checked, "mul",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			fn->children.push_back(std::move(a));
			fn->children.push_back(std::move(b));
			return fn;
		};
		auto col_ref = [&](size_t idx, const char *name) {
			return std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{idx}},
				"tab2", name, LogicalType::Integer());
		};

		/* Heavy throwing conjunct: (col1 * col1 * col2 * col0 * col0) IS NOT NULL */
		auto heavy_chain = make_mul(
			make_mul(make_mul(make_mul(col_ref(1, "col1"), col_ref(1, "col1")), col_ref(2, "col2")),
					 col_ref(0, "col0")),
			col_ref(0, "col0"));
		auto heavy_not_null = std::make_unique<yaap::BoundFunctionExpression>("is_not_null");
		heavy_not_null->return_type = LogicalType::Boolean();
		heavy_not_null->children.push_back(std::move(heavy_chain));

		/* Cheaper throwing conjunct: col0 < 35 * col2 */
		auto cheap_mul = make_mul(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(35, "35")),
			col_ref(2, "col2"));
		auto cheap_cmp = yaap::MakeBoundComparison("<", col_ref(0, "col0"), std::move(cheap_mul));

		assert(yaap::EstimateConjunctEvalCost(cheap_cmp.get()) <
		       yaap::EstimateConjunctEvalCost(heavy_not_null.get()));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(std::move(heavy_not_null));
		flt->expressions.push_back(std::move(cheap_cmp));
		flt->children.push_back(std::move(g));

		yaap::FilterPushdown fp;
		yaap::ScanFilterFolding sff;
		yaap::PredicateOrdering po;
		auto out = po.Optimize(sff.Optimize(fp.Optimize(std::move(flt))));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_GET);
		const auto *og = static_cast<const yaap::LogicalGet *>(out.get());
		assert(og->filters.size() == 2);
		assert(static_cast<const yaap::BoundFunctionExpression *>(og->filters[0].get())->function_name == "<");
		assert(static_cast<const yaap::BoundFunctionExpression *>(og->filters[1].get())->function_name == "is_not_null");
	}

	/* 2. Dictionary-domain Lazy Column Replication across COPY_SLOT, lower(), btrim(), length(),
	 *    and checked arithmetic — verifying:
	 *    (a) Output stays VecEncodingKind::DICTIONARY sharing the exact selection buffer,
	 *    (b) NULLs propagate cleanly on dictionary domain slots,
	 *    (c) Unreferenced dictionary domain entries with invalid UTF-8 or INT32_MIN overflow
	 *        are NEVER evaluated (zero spurious exceptions) and safe under DeepCopyFrom! */
	{
		static constexpr uint16_t kRows = 128;
		DataChunk<kDefaultChunkCapacity> chunk;
		chunk.count = kRows;

		/* Populate dictionary domain of 8 strings in slot 0:
		 *   0: "  REFUND_ORDER_LONG_PAYLOAD_001  " (33 bytes > 12B external)
		 *   1: "  vip_item  " (12B inline)
		 *   2: NULL
		 *   3: "  MIXED_Case_External_String_Payload_999  " (42 bytes)
		 *   4..6: unused valid strings
		 *   7: INVALID UTF-8 bytes "\xFF\xFE\xFD_bad_utf8_longer_than_12_bytes" (UNREFERENCED!) */
		const char *s0 = "  REFUND_ORDER_LONG_PAYLOAD_001  ";
		const char *s1 = "  vip_item  ";
		const char *s3 = "  MIXED_Case_External_String_Payload_999  ";
		const char bad_utf8[] = "\xFF\xFE\xFD_bad_utf8_longer_than_12_bytes";

		ColumnVector src_str(&chunk.buffer_pool(), PhysicalType::STRING, kDefaultChunkCapacity);
		auto *sdata = src_str.EnsureWritableFlat<YaapStringView>(0, true);
		sdata[0] = src_str.StoreString(s0, static_cast<uint32_t>(std::strlen(s0)));
		sdata[1] = src_str.StoreString(s1, static_cast<uint32_t>(std::strlen(s1)));
		src_str.SetNull(2);
		sdata[3] = src_str.StoreString(s3, static_cast<uint32_t>(std::strlen(s3)));
		sdata[7] = src_str.StoreString(bad_utf8, static_cast<uint32_t>(sizeof(bad_utf8) - 1u));

		uint16_t sel[kRows];
		for (uint16_t r = 0; r < kRows; ++r)
		{
			static constexpr uint16_t kMap[4] = {0, 1, 2, 3};
			sel[r] = kMap[r & 3u];
		}
		chunk.col(0).Slice(src_str, sel, kRows, 8);
		assert(chunk.col(0).is_dictionary());

		/* Populate dictionary domain of 6 int32s in slot 1 where unreferenced index 5 is INT32_MIN */
		ColumnVector src_i32(&chunk.buffer_pool(), PhysicalType::INT32, kDefaultChunkCapacity);
		auto *idata = src_i32.EnsureWritableFlat<int32_t>(0, true);
		idata[0] = 42;
		idata[1] = -100;
		src_i32.SetNull(2);
		idata[3] = 7;
		idata[5] = std::numeric_limits<int32_t>::min(); /* UNREFERENCED overflow trap for -x! */
		chunk.col(1).Slice(src_i32, chunk.col(0).sel_buf(), kRows, 6);

		/* Program:
		 *   slot 2 = COPY_SLOT(slot 0)
		 *   slot 3 = btrim(lower(slot 0))
		 *   slot 4 = length(slot 3)
		 *   slot 5 = -slot 1 (checked int32 negate) */
		ExprProgram prog;
		const uint16_t f_lower = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLower, "lower", {LogicalType::Varchar()}, LogicalType::Varchar()));
		const uint16_t f_btrim = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrBtrim, "btrim", {LogicalType::Varchar()}, LogicalType::Varchar()));
		const uint16_t f_len = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLength, "length", {LogicalType::Varchar()}, LogicalType::Integer()));
		const uint16_t f_neg = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kNegI32Checked, "neg", {LogicalType::Integer()}, LogicalType::Integer()));

		const uint16_t sc0 = MakeExprScratchSlot(0);
		{
			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = MakeStepOperand(2, LogicalType::Varchar());
			std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
			prog.AppendStep(cp, &args);
		}
		{
			SerializedExprStep st_low{};
			st_low.kind = StepKind::CALL_SCALAR;
			st_low.func_binding_idx = f_lower;
			st_low.out = MakeStepOperand(sc0, LogicalType::Varchar());
			std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
			prog.AppendStep(st_low, &args);
		}
		{
			SerializedExprStep st_trim{};
			st_trim.kind = StepKind::CALL_SCALAR;
			st_trim.func_binding_idx = f_btrim;
			st_trim.out = MakeStepOperand(3, LogicalType::Varchar());
			std::vector<StepOperand> args{MakeStepOperand(sc0, LogicalType::Varchar())};
			prog.AppendStep(st_trim, &args);
		}
		{
			SerializedExprStep st_len{};
			st_len.kind = StepKind::CALL_SCALAR;
			st_len.func_binding_idx = f_len;
			st_len.out = MakeStepOperand(4, LogicalType::Integer());
			std::vector<StepOperand> args{MakeStepOperand(3, LogicalType::Varchar())};
			prog.AppendStep(st_len, &args);
		}
		{
			SerializedExprStep st_neg{};
			st_neg.kind = StepKind::CALL_SCALAR;
			st_neg.func_binding_idx = f_neg;
			st_neg.out = MakeStepOperand(5, LogicalType::Integer());
			std::vector<StepOperand> args{MakeStepOperand(1, LogicalType::Integer())};
			prog.AppendStep(st_neg, &args);
		}
		prog.exprs.push_back(BoundExprDesc{0, 5, 5, 0, 0});
		prog.ResolveBindings();

		ExprScratchBank scratch;
		scratch.ReserveSlots(2);
		EvalBatchArena arena(chunk, &scratch);
		EvalBatch batch{kRows, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		ExprExecutor::Execute(ctx, batch, prog);

		/* All four outputs must remain DICTIONARY sharing the exact selection buffer header! */
		const auto *orig_sel_hdr = chunk.col(0).sel_buf().header();
		assert(chunk.col(2).is_dictionary() && chunk.col(2).sel_buf().header() == orig_sel_hdr);
		assert(chunk.col(3).is_dictionary() && chunk.col(3).sel_buf().header() == orig_sel_hdr);
		assert(chunk.col(4).is_dictionary() && chunk.col(4).sel_buf().header() == orig_sel_hdr);
		assert(chunk.col(5).is_dictionary() && chunk.col(5).sel_buf().header() == orig_sel_hdr);

		/* DeepCopyFrom on sparse dictionary string output must succeed cleanly */
		ColumnVector deep_copy(&chunk.buffer_pool());
		deep_copy.DeepCopyFrom(chunk.col(3), kRows);
		assert(deep_copy.is_dictionary());

		for (uint16_t r = 0; r < kRows; ++r)
		{
			const uint16_t k = r & 3u;
			if (k == 2)
			{
				assert(chunk.is_null(2, r) && chunk.is_null(3, r) && chunk.is_null(4, r) && chunk.is_null(5, r));
				assert(deep_copy.IsNull(r));
			}
			else if (k == 0)
			{
				assert(!chunk.is_null(3, r));
				const auto sv = chunk.get_string_ref(3, r);
				assert(sv.len == 29 && std::memcmp(sv.data(), "refund_order_long_payload_001", 29) == 0);
				assert(chunk.get_int32(4, r) == 29);
				assert(chunk.get_int32(5, r) == -42);
			}
			else if (k == 1)
			{
				const auto sv = chunk.get_string_ref(3, r);
				assert(sv.len == 8 && std::memcmp(sv.data(), "vip_item", 8) == 0);
				assert(chunk.get_int32(4, r) == 8);
				assert(chunk.get_int32(5, r) == 100);
			}
			else
			{
				const auto sv = chunk.get_string_ref(3, r);
				assert(sv.len == 38 &&
				       std::memcmp(sv.data(), "mixed_case_external_string_payload_999", 38) == 0);
				assert(chunk.get_int32(4, r) == 38);
				assert(chunk.get_int32(5, r) == -7);
			}
		}

		/* And if index 5 (INT32_MIN) IS referenced, checked negation MUST throw overflow! */
		sel[17] = 5;
		chunk.col(1).Slice(src_i32, sel, kRows, 6);
		ExprProgram neg_only;
		const uint16_t fn2 = neg_only.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kNegI32Checked, "neg", {LogicalType::Integer()}, LogicalType::Integer()));
		SerializedExprStep sneg2{};
		sneg2.kind = StepKind::CALL_SCALAR;
		sneg2.func_binding_idx = fn2;
		sneg2.out = MakeStepOperand(5, LogicalType::Integer());
		std::vector<StepOperand> aneg2{MakeStepOperand(1, LogicalType::Integer())};
		neg_only.AppendStep(sneg2, &aneg2);
		neg_only.exprs.push_back(BoundExprDesc{0, 1, 5, 0, 0});
		neg_only.ResolveBindings();

		bool threw_overflow = false;
		try {
			ExprExecutor::Execute(ctx, batch, neg_only);
		} catch (const CoreEvalError &e) {
			assert(e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE);
			threw_overflow = true;
		}
		assert(threw_overflow);
	}

	/* 3. Binary dictionary-domain kernels (`Dict x Const`, `Const x Dict`, and
	 *    `SameDictionarySelection` `Dict x Dict` across checked mul/add, comparisons,
	 *    and string concatenation `||`) preserving `DICTIONARY` encoding & shared
	 *    selection buffer without evaluating unreferenced overflow traps. */
	{
		static constexpr uint16_t kRows = 128;
		DataChunk<kDefaultChunkCapacity> chunk;
		chunk.count = kRows;

		ColumnVector src_a(&chunk.buffer_pool(), PhysicalType::INT32, kDefaultChunkCapacity);
		ColumnVector src_b(&chunk.buffer_pool(), PhysicalType::INT32, kDefaultChunkCapacity);
		ColumnVector src_s1(&chunk.buffer_pool(), PhysicalType::STRING, kDefaultChunkCapacity);
		ColumnVector src_s2(&chunk.buffer_pool(), PhysicalType::STRING, kDefaultChunkCapacity);
		auto *da = src_a.EnsureWritableFlat<int32_t>(0, true);
		auto *db = src_b.EnsureWritableFlat<int32_t>(0, true);
		auto *ds1 = src_s1.EnsureWritableFlat<YaapStringView>(0, true);
		auto *ds2 = src_s2.EnsureWritableFlat<YaapStringView>(0, true);

		da[0] = 10; db[0] = 3;
		da[1] = -5; db[1] = 8;
		src_a.SetNull(2); db[2] = 99;
		da[3] = 25; db[3] = 4;
		/* Unreferenced index 5 holds an overflow bomb (100000 * 100000 > INT32_MAX)! */
		da[5] = 100000; db[5] = 100000;

		ds1[0] = src_s1.StoreString("order_", 6);
		ds2[0] = src_s2.StoreString("long_payload_alpha", 18);
		ds1[1] = src_s1.StoreString("vip_", 4);
		ds2[1] = src_s2.StoreString("tag", 3);
		src_s1.SetNull(2);
		ds2[2] = src_s2.StoreString("ignored", 7);
		ds1[3] = src_s1.StoreString("item_", 5);
		ds2[3] = src_s2.StoreString("999", 3);

		uint16_t sel[kRows];
		for (uint16_t r = 0; r < kRows; ++r)
			sel[r] = static_cast<uint16_t>(r & 3u);

		chunk.col(0).Slice(src_a, sel, kRows, 6);
		chunk.col(1).Slice(src_b, chunk.col(0).sel_buf(), kRows, 6);
		chunk.col(2).Slice(src_s1, chunk.col(0).sel_buf(), kRows, 6);
		chunk.col(3).Slice(src_s2, chunk.col(0).sel_buf(), kRows, 6);
		chunk.col(4).SetInt32Constant(100, false);

		ExprProgram prog;
		const uint16_t f_mul = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMulI32Checked, "mul",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
		const uint16_t f_cat = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrConcat, "concat",
			{LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Varchar()));
		const uint16_t f_cmp = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "gt",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));

		/* slot 5 = slot 0 * slot 1 (Dict x Dict SameDictionarySelection)
		 * slot 6 = slot 4 + slot 5 (Const x Dict)
		 * slot 7 = slot 2 || slot 3 (Dict x Dict string concat)
		 * slot 8 = slot 0 > slot 1 (Dict x Dict comparison) */
		{
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_mul;
			s.out = MakeStepOperand(5, LogicalType::Integer());
			std::vector<StepOperand> args{
				MakeStepOperand(0, LogicalType::Integer()),
				MakeStepOperand(1, LogicalType::Integer())};
			prog.AppendStep(s, &args);
		}
		{
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_add;
			s.out = MakeStepOperand(6, LogicalType::Integer());
			std::vector<StepOperand> args{
				MakeStepOperand(4, LogicalType::Integer()),
				MakeStepOperand(5, LogicalType::Integer())};
			prog.AppendStep(s, &args);
		}
		{
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_cat;
			s.out = MakeStepOperand(7, LogicalType::Varchar());
			std::vector<StepOperand> args{
				MakeStepOperand(2, LogicalType::Varchar()),
				MakeStepOperand(3, LogicalType::Varchar())};
			prog.AppendStep(s, &args);
		}
		{
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_cmp;
			s.bind_data = KernelBindData::Cmp(CmpKind::GT);
			s.out = MakeStepOperand(8, LogicalType::Boolean());
			std::vector<StepOperand> args{
				MakeStepOperand(0, LogicalType::Integer()),
				MakeStepOperand(1, LogicalType::Integer())};
			prog.AppendStep(s, &args);
		}
		prog.exprs.push_back(BoundExprDesc{0, 4, 8, 0, 0});
		prog.ResolveBindings();

		ExprScratchBank scratch;
		EvalBatchArena arena(chunk, &scratch);
		EvalBatch batch{kRows, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		ExprExecutor::Execute(ctx, batch, prog);

		const auto *sel_hdr = chunk.col(0).sel_buf().header();
		assert(chunk.col(5).is_dictionary() && chunk.col(5).sel_buf().header() == sel_hdr);
		assert(chunk.col(6).is_dictionary() && chunk.col(6).sel_buf().header() == sel_hdr);
		assert(chunk.col(7).is_dictionary() && chunk.col(7).sel_buf().header() == sel_hdr);
		assert(chunk.col(8).is_dictionary() && chunk.col(8).sel_buf().header() == sel_hdr);

		for (uint16_t r = 0; r < kRows; ++r)
		{
			const uint16_t k = r & 3u;
			if (k == 2)
			{
				assert(chunk.is_null(5, r) && chunk.is_null(6, r) &&
				       chunk.is_null(7, r) && chunk.is_null(8, r));
			}
			else if (k == 0)
			{
				assert(chunk.get_int32(5, r) == 30 && chunk.get_int32(6, r) == 130);
				const auto sv = chunk.get_string_ref(7, r);
				assert(sv.len == 24 && std::memcmp(sv.data(), "order_long_payload_alpha", 24) == 0);
				assert(chunk.get_uint8(8, r) == 1u);
			}
			else if (k == 1)
			{
				assert(chunk.get_int32(5, r) == -40 && chunk.get_int32(6, r) == 60);
				const auto sv = chunk.get_string_ref(7, r);
				assert(sv.len == 7 && std::memcmp(sv.data(), "vip_tag", 7) == 0);
				assert(chunk.get_uint8(8, r) == 0u);
			}
			else
			{
				assert(chunk.get_int32(5, r) == 100 && chunk.get_int32(6, r) == 200);
				const auto sv = chunk.get_string_ref(7, r);
				assert(sv.len == 8 && std::memcmp(sv.data(), "item_999", 8) == 0);
				assert(chunk.get_uint8(8, r) == 1u);
			}
		}
	}
}

static void
TestKernelReviewOptimizerFixes()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	class AsymmetricStats final : public yaap::StatsProvider {
	public:
		bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
		{
			size_t card = 1000;
			if (get.table_name == "big_a")
				card = 100000;
			else if (get.table_name == "tiny_b")
				card = 10;
			else if (get.table_name == "mid_c")
				card = 500;
			out.cardinality = card;
			for (size_t i = 0; i < get.output_names.size(); ++i)
			{
				yaap::ColumnStats cs{};
				cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
				cs.base_cardinality = card;
				cs.base_table_index = get.table_index.index;
				cs.SetHasCatalogStats();
				cs.distinct.distinct_count = std::min<size_t>(card, 80);
				cs.base_distinct_count = cs.distinct.distinct_count;
				cs.table_name = get.table_name;
				cs.column_name = get.output_names[i];
				out.column_stats[i] = cs;
			}
			return true;
		}
		double EstimateComparisonSelectivity(
			const yaap::ColumnStats &, const yaap::BoundConstantExpression *, const std::string &) const override
		{
			return 0.1;
		}
		double EstimateCombinedSelectivity(
			const yaap::ColumnStats &, const std::vector<yaap::ColumnFilterConstraint> &) const override
		{
			return -1.0;
		}
	};

	auto make_int_get = [](size_t tid, const char *name, size_t ncols = 2) {
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, 5000u + tid, name);
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{c});
		}
		return g;
	};

	auto make_native_cmp = [&](const char *op,
							   CmpKind kind,
							   size_t l_tid, size_t l_col, const char *l_tname,
							   size_t r_tid, size_t r_col, const char *r_tname) {
		bool found = false;
		BoundFunction bf = freg.ResolveOverload(
			op,
			{LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(),
			KernelBindData::Cmp(kind),
			&found);
		assert(found && bf.IsValid());
		auto fn = std::make_unique<yaap::BoundFunctionExpression>(op, std::move(bf), LogicalType::Boolean());
		fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{l_tid}, yaap::ProjectionIndex{l_col}},
			l_tname, "c", LogicalType::Integer()));
		fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{r_tid}, yaap::ProjectionIndex{r_col}},
			r_tname, "c", LogicalType::Integer()));
		return fn;
	};

	/* 1. Reversed SEMI/ANTI (`|tiny_b| = 10 < |big_a| = 100000`) with reversed operand order
	 *    (`b.k = a.k AND b.d > a.d` and `a.k = b.k AND a.d < b.d`) + non-invertible `like`:
	 *    - Outer child (`children[0]`) MUST remain `big_a` (table 1), inner (`children[1]`) `tiny_b` (table 2)
	 *    - `b.d > a.d` oriented to `(a, b)` MUST flip to `a.d < b.d` with `CmpKind::LT`
	 *    - `a.d < b.d` MUST remain `a.d < b.d` with `CmpKind::LT`
	 *    - Non-invertible `like(b.s, a.s)` MUST NOT swap operands! */
	{
		auto a = make_int_get(1, "big_a", 2);
		auto b = make_int_get(2, "tiny_b", 2);
		auto semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
		semi->conditions.push_back(make_native_cmp("=", CmpKind::EQ, 2, 0, "tiny_b", 1, 0, "big_a"));
		semi->conditions.push_back(make_native_cmp(">", CmpKind::GT, 2, 1, "tiny_b", 1, 1, "big_a"));

		BoundFunction bf_like = freg.ResolveOverload(
			"like", {LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Boolean());
		assert(bf_like.IsValid());
		auto like_fn = std::make_unique<yaap::BoundFunctionExpression>("like", bf_like, LogicalType::Boolean());
		like_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
			"tiny_b", "s", LogicalType::Varchar()));
		like_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"big_a", "s", LogicalType::Varchar()));
		semi->conditions.push_back(std::move(like_fn));

		semi->children.push_back(std::move(a));
		semi->children.push_back(std::move(b));

		AsymmetricStats stats;
		yaap::CardinalityEstimator ce(&stats);
		std::unique_ptr<yaap::LogicalOperator> plan = std::move(semi);
		ce.Estimate(*plan);
		yaap::JoinOrderOptimizer joo(&stats);
		plan = joo.Optimize(std::move(plan));
		assert(plan != nullptr && plan->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *out_semi = static_cast<const yaap::LogicalComparisonJoin *>(plan.get());
		assert(out_semi->join_type == yaap::JOIN_SEMI);
		assert(out_semi->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(out_semi->children[1]->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const yaap::LogicalGet *>(out_semi->children[0].get())->table_index.index == 1);
		assert(static_cast<const yaap::LogicalGet *>(out_semi->children[1].get())->table_index.index == 2);
		assert(out_semi->conditions.size() == 3);

		bool saw_flipped_lt = false;
		bool saw_preserved_like = false;
		for (const auto &cond : out_semi->conditions)
		{
			assert(cond->type == yaap::ExpressionType::BOUND_FUNCTION);
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(cond.get());
			const auto *lref = static_cast<const yaap::BoundColumnRefExpression *>(fn->children[0].get());
			const auto *rref = static_cast<const yaap::BoundColumnRefExpression *>(fn->children[1].get());
			if (fn->function_name == "<")
			{
				assert(lref->binding.table_index.index == 1 && rref->binding.table_index.index == 2);
				assert(fn->bound_fn.bind_data.kind == BindDataKind::CMP &&
				       fn->bound_fn.bind_data.AsCmpKind() == CmpKind::LT);
				saw_flipped_lt = true;
			}
			else if (fn->function_name == "like")
			{
				/* Non-invertible `like(tiny_b, big_a)` must keep its exact operand order! */
				assert(lref->binding.table_index.index == 2 && rref->binding.table_index.index == 1);
				saw_preserved_like = true;
			}
			else if (fn->function_name == "=")
			{
				assert(lref->binding.table_index.index == 1 && rref->binding.table_index.index == 2);
			}
		}
		assert(saw_flipped_lt && saw_preserved_like);
	}

	/* 2. Multi-outer-table SEMI hyperedge (both connected `A ⋈ C` and disconnected `A x C`):
	 *    `EXISTS (SELECT 1 FROM tiny_b WHERE big_a.c0 = tiny_b.c0 AND mid_c.c0 = tiny_b.c1)`
	 *    must preserve all SEMI predicates on `JOIN_SEMI` without dropping or leaking inner refs. */
	for (bool connect_ac : {true, false})
	{
		auto a = make_int_get(1, "big_a", 2);
		auto c = make_int_get(3, "mid_c", 2);
		std::unique_ptr<yaap::LogicalOperator> outer;
		if (connect_ac)
		{
			auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			ij->conditions.push_back(make_native_cmp("=", CmpKind::EQ, 1, 1, "big_a", 3, 1, "mid_c"));
			ij->children.push_back(std::move(a));
			ij->children.push_back(std::move(c));
			outer = std::move(ij);
		}
		else
		{
			auto cp = std::make_unique<yaap::LogicalCrossProduct>();
			cp->children.push_back(std::move(a));
			cp->children.push_back(std::move(c));
			outer = std::move(cp);
		}
		auto b = make_int_get(2, "tiny_b", 2);
		auto semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
		semi->conditions.push_back(make_native_cmp("=", CmpKind::EQ, 1, 0, "big_a", 2, 0, "tiny_b"));
		semi->conditions.push_back(make_native_cmp("<=", CmpKind::LE, 3, 0, "mid_c", 2, 1, "tiny_b"));
		semi->children.push_back(std::move(outer));
		semi->children.push_back(std::move(b));

		AsymmetricStats stats;
		yaap::CardinalityEstimator ce(&stats);
		std::unique_ptr<yaap::LogicalOperator> plan = std::move(semi);
		ce.Estimate(*plan);
		yaap::JoinOrderOptimizer joo(&stats);
		plan = joo.Optimize(std::move(plan));
		assert(plan != nullptr);
		assert(plan->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *top_semi = static_cast<const yaap::LogicalComparisonJoin *>(plan.get());
		assert(top_semi->join_type == yaap::JOIN_SEMI);
		assert(top_semi->conditions.size() == 2);
		assert(top_semi->children[1]->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const yaap::LogicalGet *>(top_semi->children[1].get())->table_index.index == 2);
	}

	/* 3. Exact DPhyp > 12 relations (16-table chain join <= kExactDpMaxRelations = 24) */
	{
		constexpr size_t kNumTables = 16;
		std::unique_ptr<yaap::LogicalOperator> cur = make_int_get(1, "t1", 2);
		for (size_t i = 2; i <= kNumTables; ++i)
		{
			const std::string tname = "t" + std::to_string(i);
			auto nxt = make_int_get(i, tname.c_str(), 2);
			auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			ij->conditions.push_back(make_native_cmp("=", CmpKind::EQ, i - 1, 1, "prev", i, 0, tname.c_str()));
			ij->children.push_back(std::move(cur));
			ij->children.push_back(std::move(nxt));
			cur = std::move(ij);
		}
		AsymmetricStats stats;
		yaap::CardinalityEstimator ce(&stats);
		ce.Estimate(*cur);
		yaap::JoinOrderOptimizer joo(&stats);
		cur = joo.Optimize(std::move(cur));
		assert(cur != nullptr);

		size_t leaf_gets = 0;
		std::vector<const yaap::LogicalOperator *> st{cur.get()};
		while (!st.empty())
		{
			const auto *n = st.back();
			st.pop_back();
			if (n->type == yaap::LogicalOperatorType::LOGICAL_GET)
				++leaf_gets;
			for (const auto &ch : n->children)
				st.push_back(ch.get());
		}
		assert(leaf_gets == kNumTables);
	}

	/* 4. Unified SEMI vs ANTI cardinality across CardinalityEstimator and JoinOrderOptimizer */
	{
		auto build_sa = [&](int jtype) {
			auto a = make_int_get(1, "big_a", 1);
			auto b = make_int_get(2, "tiny_b", 1);
			auto j = std::make_unique<yaap::LogicalComparisonJoin>(jtype);
			j->conditions.push_back(make_native_cmp("=", CmpKind::EQ, 1, 0, "big_a", 2, 0, "tiny_b"));
			j->children.push_back(std::move(a));
			j->children.push_back(std::move(b));
			return j;
		};
		AsymmetricStats stats;
		yaap::CardinalityEstimator ce(&stats);
		yaap::JoinOrderOptimizer joo(&stats);

		std::unique_ptr<yaap::LogicalOperator> semi_ce = build_sa(yaap::JOIN_SEMI);
		ce.Estimate(*semi_ce);
		const size_t semi_ce_card = semi_ce->estimated_cardinality;
		auto semi_joo = joo.Optimize(std::move(semi_ce));
		assert(semi_joo->estimated_cardinality == semi_ce_card);

		std::unique_ptr<yaap::LogicalOperator> anti_ce = build_sa(yaap::JOIN_ANTI);
		ce.Estimate(*anti_ce);
		const size_t anti_ce_card = anti_ce->estimated_cardinality;
		auto anti_joo = joo.Optimize(std::move(anti_ce));
		assert(anti_joo->estimated_cardinality == anti_ce_card);
		assert(semi_ce_card + anti_ce_card == 100000);
	}

	/* 5. CSE deterministic guard: non-deterministic functions (e.g. random()) must NOT be deduplicated into a CTE */
	{
		auto build_self_join_with_filter = [&](bool is_deterministic, NativeKernelId kid) {
			BoundFunction volatile_fn = freg.MakeNativeBoundFunction(
				kid, "custom_fn",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			volatile_fn.properties.deterministic = is_deterministic;

			auto make_branch = [&](size_t tid, size_t agg_g, size_t agg_a) {
				auto g = make_int_get(tid, "big_a", 2);
				g->relid = 5001u;
				g->SetBaseCardinality(50000);
				auto call = std::make_unique<yaap::BoundFunctionExpression>(
					"custom_fn", volatile_fn, LogicalType::Integer());
				call->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{tid}, yaap::ProjectionIndex{0}},
					"big_a", "c0", LogicalType::Integer()));
				call->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(1, "1")));
				g->filters.push_back(yaap::MakeBoundComparison(
					">", std::move(call),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10"))));

				auto agg = std::make_unique<yaap::LogicalAggregate>(
					yaap::TableIndex{agg_g}, yaap::TableIndex{agg_a});
				agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{tid}, yaap::ProjectionIndex{1}},
					"big_a", "c1", LogicalType::Integer()));
				agg->estimated_cardinality = 100;
				agg->children.push_back(std::move(g));
				return agg;
			};

			auto left = make_branch(1, 10, 11);
			auto right = make_branch(2, 20, 21);
			auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			ij->conditions.push_back(make_native_cmp("=", CmpKind::EQ, 10, 0, "g1", 20, 0, "g2"));
			ij->children.push_back(std::move(left));
			ij->children.push_back(std::move(right));
			return ij;
		};

		yaap::CommonSubplanElimination cse;
		auto det_out = cse.Optimize(build_self_join_with_filter(
			/*is_deterministic=*/true, NativeKernelId::kCoalesce));
		assert(det_out != nullptr && det_out->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);

		auto nondet_out = cse.Optimize(build_self_join_with_filter(
			/*is_deterministic=*/false, NativeKernelId::kCoalesce));
		assert(nondet_out != nullptr && nondet_out->type != yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);

		/* M2: Throwing subplan under JOIN_INNER with potentially-empty sibling (min_rows == 0)
		 * must NOT be hoisted even when heuristic estimated_cardinality != 0. */
		auto throwing_out = cse.Optimize(build_self_join_with_filter(
			/*is_deterministic=*/true, NativeKernelId::kAddI32Checked));
		assert(throwing_out != nullptr &&
			   throwing_out->type != yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);

		/* M2 positive: Throwing subplan under JOIN_INNER with provably non-empty sibling
		 * (ungrouped aggregate has min_rows == 1) IS safe to hoist. */
		auto make_ungrouped_branch = [&](size_t tid, size_t agg_g, size_t agg_a) {
			auto g = make_int_get(tid, "big_a", 2);
			g->relid = 5001u;
			g->SetBaseCardinality(50000);
			BoundFunction checked_add = freg.MakeNativeBoundFunction(
				NativeKernelId::kAddI32Checked, "checked_add",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			auto call = std::make_unique<yaap::BoundFunctionExpression>(
				"checked_add", checked_add, LogicalType::Integer());
			call->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{tid}, yaap::ProjectionIndex{0}},
				"big_a", "c0", LogicalType::Integer()));
			call->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
				Value::Integer(1, "1")));
			g->filters.push_back(yaap::MakeBoundComparison(
				">", std::move(call),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10"))));

			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{agg_g}, yaap::TableIndex{agg_a});
			const auto cnt_fn = AggregateRegistry::Instance().Resolve(
				"count", {}, true, LogicalType::Bigint());
			agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_fn, false, LogicalType::Bigint()));
			agg->aggregate_names = {"cnt"};
			agg->children.push_back(std::move(g));
			return agg;
		};
		auto ungrp_ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ungrp_ij->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{11}, yaap::ProjectionIndex{0}},
				"a1", "cnt", LogicalType::Bigint()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}},
				"a2", "cnt", LogicalType::Bigint())));
		ungrp_ij->children.push_back(make_ungrouped_branch(1, 10, 11));
		ungrp_ij->children.push_back(make_ungrouped_branch(2, 20, 21));
		auto ungrp_out = cse.Optimize(std::move(ungrp_ij));
		assert(ungrp_out != nullptr &&
			   ungrp_out->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
	}

	/* 6. M1: PhysicalDelimScan uses value delim_index (no raw delim_outer_child pointer),
	 *    so replacing delim_join->children[0] (Limit+OrderBy -> TopN) in SelectPhysicalOperators
	 *    never leaves a dangling pointer during ValidatePhysicalPlanBindings. */
	{
		auto outer_g = make_int_get(1, "outer_delim", 1);
		auto outer_ord = std::make_unique<yaap::LogicalOrder>();
		outer_ord->orders.push_back(yaap::OrderByNode{
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"outer_delim", "outer_delim_c0", LogicalType::Integer()),
			true, false});
		outer_ord->children.push_back(std::move(outer_g));

		auto outer_lim = std::make_unique<yaap::LogicalLimit>();
		outer_lim->limit_count =
			std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5, "5"));
		outer_lim->children.push_back(std::move(outer_ord));

		auto dg = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{2});
		dg->output_names = {"outer_delim_c0"};
		dg->output_types = {LogicalType::Integer()};
		dg->correlated_columns = {
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}};
		dg->outer_bindings = {
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}};

		auto delim_join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DELIM);
		delim_join->correlated_columns = {
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}};
		delim_join->conditions.push_back(make_native_cmp("=", CmpKind::EQ, 1, 0, "outer_delim", 2, 0, "dg"));
		delim_join->children.push_back(std::move(outer_lim));
		delim_join->children.push_back(std::move(dg));

		yaap::PhysicalPlanner pp;
		auto phys = pp.CreatePlan(std::move(delim_join), nullptr);
		assert(phys && !phys.Empty());
		assert(phys.root->type == yaap::PhysicalOperatorType::HASH_JOIN);
		const auto *hj = static_cast<const yaap::PhysicalHashJoin *>(phys.root.get());
		assert(hj->delim_index.has_value());
		/* SelectPhysicalOperators replaced PhysicalLimit(PhysicalOrderBy) with PhysicalTopN! */
		assert(hj->children[0]->type == yaap::PhysicalOperatorType::TOP_N);
		assert(hj->children[1]->type == yaap::PhysicalOperatorType::DELIM_SCAN);
		const auto *ds = static_cast<const yaap::PhysicalDelimScan *>(hj->children[1].get());
		assert(ds->delim_index.has_value() && ds->delim_index->index == hj->delim_index->index);
	}

	/* 7. R1 regression: CorrelationMode::DELIM JOIN_SINGLE with LogicalDelimGet on RHS
	 *    must not be misclassified as an uncorrelated single join by LogicalOptimizer rules
	 *    (e.g. ScalarAggregateFusion, SingleJoinPlacement, LimitPushdown), preserving
	 *    CorrelationMode::DELIM and a bound PhysicalDelimScan::delim_index. */
	{
		auto outer_g = make_int_get(1, "delim_single_outer", 1);
		auto dg = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{2});
		dg->output_names = {"delim_single_outer_c0"};
		dg->output_types = {LogicalType::Integer()};
		dg->correlated_columns = {
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}};
		dg->outer_bindings = {
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}};

		auto inner_g = make_int_get(3, "delim_single_inner", 1);
		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->children.push_back(std::move(dg));
		cp->children.push_back(std::move(inner_g));

		auto agg = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{4}, yaap::TableIndex{5});
		agg->group_names = {"g0"};
		agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"dg", "delim_single_outer_c0", LogicalType::Integer()));
		const auto cnt_fn = AggregateRegistry::Instance().Resolve(
			"count", {}, true, LogicalType::Bigint());
		agg->aggregate_names = {"cnt"};
		agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_fn, false, LogicalType::Bigint()));
		agg->children.push_back(std::move(cp));

		auto delim_single = std::make_unique<yaap::LogicalComparisonJoin>(
			yaap::JOIN_SINGLE, yaap::CorrelationMode::DELIM);
		delim_single->correlated_columns = {
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}};
		delim_single->conditions.push_back(make_native_cmp("=", CmpKind::EQ, 1, 0, "delim_single_outer", 4, 0, "agg"));
		delim_single->children.push_back(std::move(outer_g));
		delim_single->children.push_back(std::move(agg));

		assert(!yaap::IsUncorrelatedSingleJoinLink(delim_single.get()));

		yaap::LogicalOptimizer opt;
		auto opt_plan = opt.Optimize(std::move(delim_single));
		assert(opt_plan != nullptr);

		yaap::PhysicalPlanner pp;
		auto phys = pp.CreatePlan(std::move(opt_plan), nullptr);
		assert(phys && !phys.Empty());
	}
}

static void
TestCrossScaleDecimalComparisonNoOverflowAndSliceCapacity()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. RescaleWideIntUp throws std::overflow_error instead of silent 128-bit wraparound */
	{
		bool threw = false;
		try {
			(void) RescaleWideIntUp(Pow10WideInt(20), 30);
		} catch (const std::overflow_error &) {
			threw = true;
		}
		assert(threw);

		/* Exact wraparound collision craft: find `a` (scale 0) and `b` (scale 20) where
		 * unchecked 128-bit `(a * 10^20)` wraps mod 2^128 to a negative or small positive value!
		 * Specifically, `a = 2 * 10^18` (~2^60.8): `a * 10^20 = 2 * 10^38 > 2^127 - 1`
		 * wraps into a NEGATIVE signed __int128! Previously `2e18 > 0.5` evaluated to FALSE,
		 * and `(2e18 * 10^20 wrapped) == b` evaluated to TRUE for a negative `b`! */
		const NumericWideInt a_pos = WideIntFromInt64(2000000000000000000LL); /* 2 * 10^18, scale 0 */
		const unsigned __int128 wrapped_bits =
			static_cast<unsigned __int128>(a_pos) * static_cast<unsigned __int128>(Pow10WideInt(20));
		const NumericWideInt colliding_neg_b = static_cast<NumericWideInt>(wrapped_bits);
		assert(colliding_neg_b < 0); /* Confirms unchecked 128-bit mul wrapped to negative! */

		assert(CompareScaledDecimalWide(a_pos, 0, colliding_neg_b, 20) > 0);
		assert(CompareScaledDecimalWide(colliding_neg_b, 20, a_pos, 0) < 0);
		assert(CompareScaledDecimalWide(-a_pos, 0, WideIntFromInt64(5), 38) < 0);
		assert(CompareScaledDecimalWide(Pow10WideInt(37), 0, Pow10WideInt(37), 38) > 0);
	}

	/* 2. End-to-end DecimalCmpKernelFn, DecimalCmpSelectFn, and NULLIF across NUMERIC(38,0) vs NUMERIC(38,38)
	 *    and BIGINT/DECIMAL(19,0) vs NUMERIC(38,20) */
	{
		const LogicalType dec38_0 = LogicalType::Decimal(38, 0);
		const LogicalType dec38_20 = LogicalType::Decimal(38, 20);
		const LogicalType dec38_38 = LogicalType::Decimal(38, 38);

		DataChunk<kDefaultChunkCapacity> chunk;
		chunk.count = 4;
		const NumericWideInt a_wrap = WideIntFromInt64(2000000000000000000LL); /* 2e18 */
		const NumericWideInt b_collision = static_cast<NumericWideInt>(
			static_cast<unsigned __int128>(a_wrap) * static_cast<unsigned __int128>(Pow10WideInt(20)));

		/* col 0: DECIMAL(38, 0) = [2e18, -9e37, 0, 5]
		 * col 1: DECIMAL(38, 20) = [b_collision (<0!), 1, 0, 5 * 10^20] */
		chunk.int128_col(0)[0] = a_wrap;
		chunk.int128_col(0)[1] = -WideIntFromInt64(9) * Pow10WideInt(37);
		chunk.int128_col(0)[2] = 0;
		chunk.int128_col(0)[3] = WideIntFromInt64(5);

		chunk.int128_col(1)[0] = b_collision;
		chunk.int128_col(1)[1] = WideIntFromInt64(1);
		chunk.int128_col(1)[2] = 0;
		chunk.int128_col(1)[3] = WideIntFromInt64(5) * Pow10WideInt(20);

		/* col 2: DECIMAL(38, 38) = [5 * 10^37 (=0.5), -5 * 10^37 (=-0.5), 0, 1] */
		chunk.int128_col(2)[0] = WideIntFromInt64(5) * Pow10WideInt(37);
		chunk.int128_col(2)[1] = -WideIntFromInt64(5) * Pow10WideInt(37);
		chunk.int128_col(2)[2] = 0;
		chunk.int128_col(2)[3] = WideIntFromInt64(1);

		ExprProgram prog;
		const uint16_t f_eq20 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpDec, "=", {dec38_0, dec38_20}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t f_gt20 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpDec, ">", {dec38_0, dec38_20}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));
		const uint16_t f_lt38 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpDec, "<", {dec38_0, dec38_38}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::LT)));
		const uint16_t f_nullif = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kNullIf, "nullif", {dec38_0, dec38_20}, dec38_0));

		{
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_eq20;
			s.bind_data = KernelBindData::Cmp(CmpKind::EQ);
			s.out = MakeStepOperand(3, LogicalType::Boolean());
			std::vector<StepOperand> args{MakeStepOperand(0, dec38_0), MakeStepOperand(1, dec38_20)};
			prog.AppendStep(s, &args);
		}
		{
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_gt20;
			s.bind_data = KernelBindData::Cmp(CmpKind::GT);
			s.out = MakeStepOperand(4, LogicalType::Boolean());
			std::vector<StepOperand> args{MakeStepOperand(0, dec38_0), MakeStepOperand(1, dec38_20)};
			prog.AppendStep(s, &args);
		}
		{
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_lt38;
			s.bind_data = KernelBindData::Cmp(CmpKind::LT);
			s.out = MakeStepOperand(5, LogicalType::Boolean());
			std::vector<StepOperand> args{MakeStepOperand(0, dec38_0), MakeStepOperand(2, dec38_38)};
			prog.AppendStep(s, &args);
		}
		{
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_nullif;
			s.out = MakeStepOperand(6, dec38_0);
			std::vector<StepOperand> args{MakeStepOperand(0, dec38_0), MakeStepOperand(1, dec38_20)};
			prog.AppendStep(s, &args);
		}
		prog.exprs.push_back(BoundExprDesc{0, 4, 6, 0, 0});
		prog.ResolveBindings();

		ExprScratchBank scratch;
		EvalBatchArena arena(chunk, &scratch);
		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		ExprExecutor::Execute(ctx, batch, prog);

		/* Row 0: 2e18 != b_collision (MUST NOT wrap-match!), 2e18 > b_collision, !(2e18 < 0.5) */
		assert(chunk.get_uint8(3, 0) == 0u);
		assert(chunk.get_uint8(4, 0) == 1u);
		assert(chunk.get_uint8(5, 0) == 0u);
		assert(!chunk.is_null(6, 0) && chunk.get_int128(6, 0) == a_wrap);

		/* Row 1: -9e37 != 1e-20, !(-9e37 > 1e-20), -9e37 < -0.5 */
		assert(chunk.get_uint8(3, 1) == 0u);
		assert(chunk.get_uint8(4, 1) == 0u);
		assert(chunk.get_uint8(5, 1) == 1u);

		/* Row 2: 0 == 0 -> NULLIF returns NULL */
		assert(chunk.get_uint8(3, 2) == 1u);
		assert(chunk.get_uint8(4, 2) == 0u);
		assert(chunk.get_uint8(5, 2) == 0u);
		assert(chunk.is_null(6, 2));

		/* Row 3: 5 == 5.00000000000000000000 -> NULLIF returns NULL; !(5 < 1e-38) */
		assert(chunk.get_uint8(3, 3) == 1u);
		assert(chunk.get_uint8(4, 3) == 0u);
		assert(chunk.get_uint8(5, 3) == 0u);
		assert(chunk.is_null(6, 3));

		/* SelectFn path: col0 (DECIMAL(38,0)) > col2 (DECIMAL(38,38)) picks rows {0, 3} */
		ExprProgram sel_prog;
		const uint16_t f_gt38 = sel_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpDec, ">", {dec38_0, dec38_38}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = f_gt38;
		st.bind_data = KernelBindData::Cmp(CmpKind::GT);
		st.out = MakeStepOperand(7, LogicalType::Boolean());
		std::vector<StepOperand> sargs{MakeStepOperand(0, dec38_0), MakeStepOperand(2, dec38_38)};
		sel_prog.AppendStep(st, &sargs);
		sel_prog.exprs.push_back(BoundExprDesc{0, 1, 7, 0, 0});
		sel_prog.ResolveBindings();

		uint16_t sel_out[4]{};
		const uint16_t sel_n = ExprExecutor::Select(ctx, batch, sel_prog, sel_out);
		assert(sel_n == 2 && sel_out[0] == 0 && sel_out[1] == 3);
	}

	/* 3. DataChunk::Slice allocates bounded selection capacity rather than full CAPACITY */
	{
		DataChunk<kDefaultChunkCapacity> src;
		src.count = 16;
		for (uint16_t i = 0; i < 16; ++i)
			src.int32_col(0)[i] = static_cast<int32_t>(i * 10);

		DataChunk<kDefaultChunkCapacity> sliced;
		const uint16_t sel[5] = {1, 3, 5, 7, 9};
		sliced.Slice(src, sel, 5, 16);
		assert(sliced.count == 5);
		assert(sliced.col(0).is_dictionary());
		assert(sliced.col(0).sel_buf().header() != nullptr);
		assert(sliced.col(0).sel_buf().header()->capacity_bytes <
		       kDefaultChunkCapacity * sizeof(uint16_t));
		for (uint16_t i = 0; i < 5; ++i)
			assert(sliced.get_int32(0, i) == static_cast<int32_t>((2 * i + 1) * 10));
	}

	/* 4. Cross-scale IN / NOT IN (>= 4 constants -> TryCompileInConstSet):
	 *    - DECIMAL(38, 0) (`10^37`) IN (0.1, 0.2, 0.3, 0.4): `38 + 1 > 38` must NOT cast LHS to
	 *      DECIMAL(38, 1) (which threw numeric overflow), falling back cleanly to overflow-free kCmpDec.
	 *    - DECIMAL(18, 0) (`5 * 10^17`) and BIGINT (`9 * 10^18`) IN (0.01, 0.02, 0.03, 0.04):
	 *      `needed_lhs_prec > 18` must promote InConstSet to 128-bit instead of overflowing 64-bit! */
	{
		const LogicalType dec38_0 = LogicalType::Decimal(38, 0);
		const LogicalType dec18_0 = LogicalType::Decimal(18, 0);
		const LogicalType dec18_2 = LogicalType::Decimal(18, 2);

		ExprInputColumn in_d38{};
		in_d38.chunk_slot = 0;
		in_d38.storage_phys = PhysicalType::INT128;
		in_d38.type = dec38_0;
		in_d38.primary_binding = yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}};
		in_d38.has_primary = true;

		ExprInputColumn in_d18{};
		in_d18.chunk_slot = 1;
		in_d18.storage_phys = PhysicalType::INT64;
		in_d18.type = dec18_0;
		in_d18.primary_binding = yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}};
		in_d18.has_primary = true;

		ExprInputColumn in_bi{};
		in_bi.chunk_slot = 2;
		in_bi.storage_phys = PhysicalType::INT64;
		in_bi.type = LogicalType::Bigint();
		in_bi.primary_binding = yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}};
		in_bi.has_primary = true;

		const std::vector<ExprInputColumn> inputs{in_d38, in_d18, in_bi};

		auto make_in_or = [&](const yaap::ColumnBinding &cb, const LogicalType &lhs_lt) {
			auto disj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
			for (int k = 1; k <= 4; ++k)
			{
				const BoundFunction bf = freg.MakeNativeBoundFunction(
					NativeKernelId::kCmpDec, "=", {lhs_lt, dec18_2}, LogicalType::Boolean(),
					KernelBindData::Cmp(CmpKind::EQ));
				auto eq = std::make_unique<yaap::BoundFunctionExpression>("=", bf, LogicalType::Boolean());
				eq->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "c", lhs_lt));
				eq->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
					Value::Decimal(k, 18, 2, "0.0" + std::to_string(k))));
				disj->children.push_back(std::move(eq));
			}
			return disj;
		};

		auto in_d38_expr = make_in_or(in_d38.primary_binding, dec38_0);
		auto in_d18_expr = make_in_or(in_d18.primary_binding, dec18_0);
		auto in_bi_expr  = make_in_or(in_bi.primary_binding, LogicalType::Bigint());

		ExprProgram prog;
		uint16_t next_slot = 3;
		ExprCompileResult r38{}, r18{}, rbi{};
		assert(CompileExpr(in_d38_expr.get(), prog, next_slot, inputs, nullptr, r38));
		assert(CompileExpr(in_d18_expr.get(), prog, next_slot, inputs, nullptr, r18));
		assert(CompileExpr(in_bi_expr.get(),  prog, next_slot, inputs, nullptr, rbi));
		prog.ResolveBindings();

		DataChunk<kDefaultChunkCapacity> chunk;
		chunk.count = 2;
		chunk.int128_col(0)[0] = Pow10WideInt(37);
		chunk.int128_col(0)[1] = 0;
		chunk.int64_col(1)[0] = 500000000000000000LL; /* 5e17: * 100 = 5e19 > INT64_MAX! */
		chunk.int64_col(1)[1] = 0;
		chunk.int64_col(2)[0] = 9000000000000000000LL; /* 9e18: * 100 = 9e20 > INT64_MAX! */
		chunk.int64_col(2)[1] = 0;

		ExprScratchBank scratch;
		scratch.ReserveSlots(prog.max_scratch_slots);
		EvalBatchArena arena(chunk, &scratch);
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		ExprExecutor::Execute(ctx, batch, prog);

		assert(!chunk.is_null(r38.slot, 0) && chunk.get_uint8(r38.slot, 0) == 0u);
		assert(!chunk.is_null(r18.slot, 0) && chunk.get_uint8(r18.slot, 0) == 0u);
		assert(!chunk.is_null(rbi.slot, 0) && chunk.get_uint8(rbi.slot, 0) == 0u);
	}
}

static void
TestSqlsmithBugfixRegressions()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_int_get = [](size_t tid, const char *name, size_t ncols = 2) {
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, 7000u + tid, name);
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{c});
		}
		return g;
	};

	/* 1. Bug 1 (010e0640d032): COALESCE(NULL, NULL) / CAST / CASE(WHEN FALSE) fold through
	 *    strict functions into constant NULL when sibling operands are non-throwing. */
	{
		auto g = make_int_get(1, "t1", 1);
		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});

		auto safe_col = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"t1", "t1_c0", LogicalType::Integer());

		auto coal_nulls = std::make_unique<yaap::BoundFunctionExpression>("coalesce");
		coal_nulls->return_type = LogicalType::Integer();
		coal_nulls->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		coal_nulls->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		auto cast_coal = std::make_unique<yaap::BoundCastExpression>(std::move(coal_nulls), LogicalType::Integer());

		auto strict_add = std::make_unique<yaap::BoundFunctionExpression>("+");
		strict_add->return_type = LogicalType::Integer();
		strict_add->children.push_back(std::move(safe_col));
		strict_add->children.push_back(std::move(cast_coal));

		auto case_false = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Integer());
		yaap::CaseCheck chk;
		chk.when_expr = std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false));
		chk.then_expr = std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7"));
		case_false->case_checks.push_back(std::move(chk));
		case_false->else_expr = std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()));

		proj->expressions.push_back(std::move(strict_add));
		proj->expressions.push_back(std::move(case_false));
		proj->output_names = {"p0", "p1"};
		proj->children.push_back(std::move(g));

		yaap::ConstantSimplification cs;
		auto out = cs.Optimize(std::move(proj));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		const auto *op_proj = static_cast<const yaap::LogicalProjection *>(out.get());
		assert(op_proj->expressions.size() == 2);
		assert(op_proj->expressions[0]->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(op_proj->expressions[0].get())->IsNull());
		assert(op_proj->expressions[1]->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(op_proj->expressions[1].get())->IsNull());
	}

	/* 2. Unreferenced throwing projection expressions are uniformly pruned across
	 *    RemoveUnusedColumns and PhysicalPlanGenerator::Plan (matching DuckDB per Invariant #8). */
	{
		auto g = make_int_get(1, "part_t", 1);
		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});

		auto div_zero = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_zero->return_type = LogicalType::Integer();
		div_zero->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		div_zero->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"part_t", "part_t_c0", LogicalType::Integer()));

		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"part_t", "part_t_c0", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::move(div_zero));
		inner_proj->output_names = {"ok_col", "throw_col"};
		inner_proj->children.push_back(std::move(g));

		/* Outer projection only references ok_col (index 0), never throw_col (index 1). */
		auto outer_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		outer_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"p2", "ok_col", LogicalType::Integer()));
		outer_proj->output_names = {"out0"};
		outer_proj->children.push_back(std::move(inner_proj));

		yaap::RemoveUnusedColumns ruc;
		auto opt_plan = ruc.Optimize(std::move(outer_proj));
		assert(opt_plan != nullptr && opt_plan->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		const auto *l_inner = static_cast<const yaap::LogicalProjection *>(opt_plan->children[0].get());
		assert(l_inner->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(l_inner->expressions.size() == 1);

		yaap::PhysicalPlanGenerator ppg;
		auto phys = ppg.Plan(std::move(opt_plan));
		assert(phys != nullptr && phys->type == yaap::PhysicalOperatorType::PROJECTION);
		const auto *p_inner = static_cast<const yaap::PhysicalProjection *>(phys->children[0].get());
		assert(p_inner->type == yaap::PhysicalOperatorType::PROJECTION);
		assert(p_inner->select_list.size() == 1);
	}

	/* 3. Bug 3 (0803efa0ca46) & P2 hardening: FilterPushdown pushes uncorrelated
	 *    at-most-one-row JOIN_SINGLE + non-throwing filter across LOGICAL_CROSS_PRODUCT,
	 *    while refusing multi-row JOIN_SINGLE, throwing filters, and EXCEPT (null_keys_match). */
	{
		/* 3a. Positive: LIMIT 1 scalar subquery + non-throwing "=" pushes onto outer_t. */
		{
			auto left_t = make_int_get(1, "outer_t", 1);
			auto right_t = make_int_get(2, "big_t", 1);
			auto scalar_t = make_int_get(3, "scalar_subq", 1);
			auto scalar_lim = std::make_unique<yaap::LogicalLimit>();
			scalar_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
			scalar_lim->children.push_back(std::move(scalar_t));

			auto cp = std::make_unique<yaap::LogicalCrossProduct>();
			cp->children.push_back(std::move(left_t));
			cp->children.push_back(std::move(right_t));

			auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
			sj->children.push_back(std::move(cp));
			sj->children.push_back(std::move(scalar_lim));

			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
					"scalar_subq", "scalar_subq_c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
					"outer_t", "outer_t_c0", LogicalType::Integer())));
			flt->children.push_back(std::move(sj));

			yaap::SingleJoinPlacement sjp;
			auto out = sjp.Optimize(std::move(flt));
			assert(out != nullptr);
			assert(out->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
			assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
			assert(out->children[0]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
			const auto *pushed_sj = static_cast<const yaap::LogicalComparisonJoin *>(out->children[0]->children[0].get());
			assert(pushed_sj->join_type == yaap::JOIN_SINGLE);
		}

		/* 3b. Negative: bare multi-row JOIN_SINGLE (no LIMIT 1 / ungrouped agg) must NOT push
		 *     across LOGICAL_CROSS_PRODUCT (could spuriously raise SQLSTATE 21000 when big_t is empty). */
		{
			auto left_t = make_int_get(1, "outer_t", 1);
			auto right_t = make_int_get(2, "empty_t", 1);
			auto multi_scalar_t = make_int_get(3, "multi_scalar", 1);

			auto cp = std::make_unique<yaap::LogicalCrossProduct>();
			cp->children.push_back(std::move(left_t));
			cp->children.push_back(std::move(right_t));

			auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
			sj->children.push_back(std::move(cp));
			sj->children.push_back(std::move(multi_scalar_t));

			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
					"multi_scalar", "multi_scalar_c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
					"outer_t", "outer_t_c0", LogicalType::Integer())));
			flt->children.push_back(std::move(sj));

			yaap::SingleJoinPlacement sjp;
			auto out = sjp.Optimize(std::move(flt));
			assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
			assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		}

		/* 3c. Negative: throwing filter (checked division) must NOT push across LOGICAL_CROSS_PRODUCT. */
		{
			auto left_t = make_int_get(1, "outer_t", 1);
			auto right_t = make_int_get(2, "empty_t", 1);
			auto scalar_t = make_int_get(3, "scalar_subq", 1);
			auto scalar_lim = std::make_unique<yaap::LogicalLimit>();
			scalar_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
			scalar_lim->children.push_back(std::move(scalar_t));

			auto cp = std::make_unique<yaap::LogicalCrossProduct>();
			cp->children.push_back(std::move(left_t));
			cp->children.push_back(std::move(right_t));

			auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
			sj->children.push_back(std::move(cp));
			sj->children.push_back(std::move(scalar_lim));

			auto div_expr = std::make_unique<yaap::BoundFunctionExpression>("/");
			div_expr->return_type = LogicalType::Integer();
			div_expr->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kDivI32Checked, "div",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			div_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"outer_t", "outer_t_c0", LogicalType::Integer()));
			div_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"scalar_subq", "scalar_subq_c0", LogicalType::Integer()));

			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(yaap::MakeBoundComparison(
				">",
				std::move(div_expr),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));
			flt->children.push_back(std::move(sj));

			yaap::SingleJoinPlacement sjp;
			auto out = sjp.Optimize(std::move(flt));
			assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
			assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		}

		/* 3d. Negative: JOIN_ANTI with null_keys_match = true (EXCEPT) must NOT be bypassed by JOIN_SINGLE. */
		{
			auto left_t = make_int_get(1, "except_l", 1);
			auto right_t = make_int_get(2, "except_r", 1);
			auto scalar_t = make_int_get(3, "scalar_subq", 1);
			auto scalar_lim = std::make_unique<yaap::LogicalLimit>();
			scalar_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
			scalar_lim->children.push_back(std::move(scalar_t));

			auto except_join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_ANTI);
			except_join->null_keys_match = true;
			except_join->conditions.push_back(yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
					"except_l", "except_l_c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
					"except_r", "except_r_c0", LogicalType::Integer())));
			except_join->children.push_back(std::move(left_t));
			except_join->children.push_back(std::move(right_t));

			auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
			sj->children.push_back(std::move(except_join));
			sj->children.push_back(std::move(scalar_lim));

			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
					"scalar_subq", "scalar_subq_c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
					"except_l", "except_l_c0", LogicalType::Integer())));
			flt->children.push_back(std::move(sj));

			yaap::SingleJoinPlacement sjp;
			auto out = sjp.Optimize(std::move(flt));
			assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
			assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		}
	}

	/* 4. Bug 3 & 4 (0803efa0ca46 / 050150d16cdd) & P3c: DecorrelateDependentJoin flattens
	 *    LOGICAL_LIMIT over LOGICAL_PROJECTION (carrying outer refs) over uncorrelated base
	 *    WITHOUT emitting LOGICAL_WINDOW, and clamps CrossProduct cardinality by LIMIT count. */
	{
		auto outer_g = make_int_get(1, "outer_t", 1);
		outer_g->SetBaseCardinality(100);
		auto inner_g = make_int_get(2, "inner_t", 1);
		inner_g->SetBaseCardinality(50000);

		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		inner_proj->estimated_cardinality = 50000;
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"outer_t", "outer_t_c0", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"inner_t", "inner_t_c0", LogicalType::Integer()));
		inner_proj->output_names = {"o0", "i0"};
		inner_proj->children.push_back(std::move(inner_g));

		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->estimated_cardinality = 50000;
		lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(115, "115"));
		lim->children.push_back(std::move(inner_proj));

		auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DEPENDENT);
		dep->correlated_columns.push_back(yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}});
		dep->children.push_back(std::move(outer_g));
		dep->children.push_back(std::move(lim));

		bool changed = false;
		yaap::DecorrelateDependentJoin dec;
		auto out = dec.Optimize(std::move(dep), &changed);
		assert(changed && out != nullptr);

		bool saw_window = false;
		bool saw_limit = false;
		size_t cross_card = 0;
		std::vector<const yaap::LogicalOperator *> stack{out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
				saw_window = true;
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_LIMIT)
				saw_limit = true;
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
				cross_card = cur->estimated_cardinality;
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!saw_window);
		assert(saw_limit);
		assert(cross_card == 115 * 100);
	}

	/* 5. P1 & P3b regressions:
	 *    - pinned_expression_indices preserves an unreferenced BoundColumnRef produced by
	 *      a promoted multi-row/throwing JOIN_SINGLE across RemoveUnusedColumns and PhysicalPlanGenerator;
	 *    - FoldConstantNullExpr unwraps COALESCE(NULL::DECIMAL(38,2), col::DECIMAL(18,2)) -> col::DECIMAL(38,2). */
	{
		auto base_g = make_int_get(1, "base_t", 1);
		auto subq_g = make_int_get(2, "multi_subq", 1);
		auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj->children.push_back(std::move(base_g));
		sj->children.push_back(std::move(subq_g));

		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"base_t", "base_t_c0", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"multi_subq", "multi_subq_c0", LogicalType::Integer()));
		inner_proj->output_names = {"c0", "unused_subq"};
		inner_proj->children.push_back(std::move(sj));

		auto outer_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{4});
		outer_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"p3", "c0", LogicalType::Integer()));
		outer_proj->output_names = {"out0"};
		outer_proj->children.push_back(std::move(inner_proj));

		yaap::RemoveUnusedColumns ruc;
		auto opt = ruc.Optimize(std::move(outer_proj));
		assert(opt != nullptr && opt->children[0]->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		const auto *kept_inner = static_cast<const yaap::LogicalProjection *>(opt->children[0].get());
		assert(kept_inner->expressions.size() == 1);
		assert(kept_inner->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);

		yaap::PhysicalPlanGenerator ppg;
		auto phys = ppg.Plan(std::move(opt));
		assert(phys != nullptr && phys->children[0]->type == yaap::PhysicalOperatorType::PROJECTION);
		const auto *phys_inner = static_cast<const yaap::PhysicalProjection *>(phys->children[0].get());
		assert(phys_inner->select_list.size() == 1);

		/* P3b: COALESCE(NULL::DECIMAL(18, 2), col::DECIMAL(10, 2)) folds away COALESCE while
		 * preserving both outer return_type DECIMAL(18, 2) and inner producer binding DECIMAL(10, 2). */
		auto dec_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{10}, 8010u, "dec_t");
		dec_get->output_names = {"dcol"};
		dec_get->output_types = {yaap::ColumnTypeInfo{LogicalType::Decimal(10, 2)}};
		dec_get->projected_columns = {yaap::ProjectionIndex{0}};

		auto coal_dec = std::make_unique<yaap::BoundFunctionExpression>("coalesce");
		coal_dec->return_type = LogicalType::Decimal(18, 2);
		coal_dec->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Null(LogicalType::Decimal(18, 2))));
		coal_dec->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
			"dec_t", "dcol", LogicalType::Decimal(10, 2)));

		auto dec_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{11});
		dec_proj->expressions.push_back(std::move(coal_dec));
		dec_proj->output_names = {"d0"};
		dec_proj->children.push_back(std::move(dec_get));

		yaap::ConstantSimplification cs;
		auto dec_out = cs.Optimize(std::move(dec_proj));
		yaap::VerifyLogicalPlan(*dec_out, "p3b_dec_coalesce");
		const auto *dec_p = static_cast<const yaap::LogicalProjection *>(dec_out.get());
		assert(dec_p->expressions[0]->type == yaap::ExpressionType::BOUND_CAST);
		assert(dec_p->expressions[0]->return_type == LogicalType::Decimal(18, 2));
		const auto *dec_cast = static_cast<const yaap::BoundCastExpression *>(dec_p->expressions[0].get());
		assert(dec_cast->bound_fn.IsNative() &&
			   dec_cast->bound_fn.native_kernel_id == yaap::core::NativeKernelId::kCastReinterpret);
		assert(dec_cast->child != nullptr &&
			   dec_cast->child->type == yaap::ExpressionType::BOUND_COLUMN_REF &&
			   dec_cast->child->return_type == LogicalType::Decimal(10, 2));
	}

	/* 6. Regression: unfolded BOUND_CASE and COALESCE must preserve all moved children. */
	{
		auto base_get = make_int_get(20, "case_t", 2);

		auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Integer());
		auto cmp = yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}},
				"case_t", "case_t_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		case_expr->case_checks.push_back(yaap::CaseCheck{
			std::move(cmp),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}},
				"case_t", "case_t_c0", LogicalType::Integer())});
		case_expr->else_expr = std::make_unique<yaap::BoundConstantExpression>(Value::Integer(-1, "-1"));

		auto coal_expr = std::make_unique<yaap::BoundFunctionExpression>("coalesce");
		coal_expr->return_type = LogicalType::Integer();
		coal_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}},
			"case_t", "case_t_c0", LogicalType::Integer()));
		coal_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{1}},
			"case_t", "case_t_c1", LogicalType::Integer()));

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{21});
		proj->expressions.push_back(std::move(case_expr));
		proj->expressions.push_back(std::move(coal_expr));
		proj->output_names = {"c0", "c1"};
		proj->children.push_back(std::move(base_get));

		yaap::ConstantSimplification cs;
		auto out = cs.Optimize(std::move(proj));
		const auto *out_p = static_cast<const yaap::LogicalProjection *>(out.get());
		assert(out_p->expressions.size() == 2);
		assert(out_p->expressions[0]->type == yaap::ExpressionType::BOUND_CASE);
		const auto *out_case = static_cast<const yaap::BoundCaseExpression *>(out_p->expressions[0].get());
		assert(out_case->case_checks.size() == 1);
		assert(out_case->case_checks[0].when_expr != nullptr);
		assert(out_case->case_checks[0].then_expr != nullptr);
		assert(out_case->else_expr != nullptr);

		assert(out_p->expressions[1]->type == yaap::ExpressionType::BOUND_FUNCTION);
		const auto *out_coal = static_cast<const yaap::BoundFunctionExpression *>(out_p->expressions[1].get());
		assert(out_coal->children.size() == 2);
		assert(out_coal->children[0] != nullptr);
		assert(out_coal->children[1] != nullptr);
	}
}

static void
TestSqlsmithArchitecturalRemediation20261214()
{
	static_assert(yaap::core::ComputeVarianceDecimalScale(0, 0, false) == 16,
				  "integer variance keeps 16 fractional digits");
	static_assert(yaap::core::ComputeVarianceDecimalScale(10, 2, true) == 16,
				  "DECIMAL(10,2) variance keeps 16 fractional digits (2*8 + 16 <= 37)");
	static_assert(yaap::core::ComputeVarianceDecimalScale(18, 3, true) == 7,
				  "DECIMAL(18,3) variance clamps scale to 7 so 2*15 + 7 == 37 fits 128-bit bank");

	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_int_get = [](size_t tid, const char *name, size_t ncols = 2) {
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, 9000u + tid, name);
		g->SetBaseCardinality(256);
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{c});
		}
		return g;
	};

	/* 1. Shared constant/NULL folding:
	 *    - Top-level filter truth context normalizes strict comparison vs NULL into Boolean(false);
	 *    - All-NULL-branch non-throwing CASE folds to Const(NULL), whereas throwing WHEN is preserved;
	 *    - validates_const_args_on_null with non-null constant arg is preserved, while NULL-only args fold to NULL. */
	{
		std::unique_ptr<yaap::Expression> cmp_null = yaap::MakeBoundComparison(
			"<=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"t1", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		yaap::FoldConstantNullExpr(cmp_null, /*in_filter_truth_context=*/true);
		assert(cmp_null != nullptr && cmp_null->type == yaap::ExpressionType::BOUND_CONSTANT);
		const auto *cmp_c = static_cast<const yaap::BoundConstantExpression *>(cmp_null.get());
		assert(!cmp_c->IsNull() && cmp_c->val.HasInt64() && cmp_c->val.GetInt64() == 0);

		/* Non-throwing CASE WHEN c0 = 1 THEN NULL ELSE NULL END -> Const(NULL) */
		auto safe_case = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Integer());
		auto eq_cmp = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"t1", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		eq_cmp->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
		safe_case->case_checks.push_back(yaap::CaseCheck{
			std::move(eq_cmp),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
		safe_case->else_expr = std::make_unique<yaap::BoundConstantExpression>(
			Value::Null(LogicalType::Integer()));
		std::unique_ptr<yaap::Expression> safe_case_ptr = std::move(safe_case);
		yaap::FoldConstantNullExpr(safe_case_ptr, /*in_filter_truth_context=*/false);
		assert(safe_case_ptr->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(safe_case_ptr.get())->IsNull());

		/* Throwing WHEN (1 / c0 > 0) must NOT fold away */
		auto throw_div = std::make_unique<yaap::BoundFunctionExpression>("/");
		throw_div->return_type = LogicalType::Integer();
		throw_div->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		throw_div->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		throw_div->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"t1", "c0", LogicalType::Integer()));
		auto throw_when = yaap::MakeBoundComparison(
			">", std::move(throw_div),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		auto throw_case = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Integer());
		throw_case->case_checks.push_back(yaap::CaseCheck{
			std::move(throw_when),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
		throw_case->else_expr = std::make_unique<yaap::BoundConstantExpression>(
			Value::Null(LogicalType::Integer()));
		std::unique_ptr<yaap::Expression> throw_case_ptr = std::move(throw_case);
		yaap::FoldConstantNullExpr(throw_case_ptr, /*in_filter_truth_context=*/false);
		assert(throw_case_ptr->type == yaap::ExpressionType::BOUND_CASE);

		/* validates_const_args_on_null preservation vs NULL-only folding */
		BoundFunction support_fn;
		support_fn.provider = FunctionProviderKind::HOST_ADAPTER;
		support_fn.host_payload = {1};
		support_fn.signature.name = "interval_scale";
		support_fn.signature.arg_types = {LogicalType::Varchar(), LogicalType::Integer()};
		support_fn.signature.return_type = LogicalType::Varchar();
		support_fn.properties.deterministic = true;
		support_fn.properties.default_null_behavior = true;
		support_fn.properties.validates_const_args_on_null = true;

		auto fn_with_const = std::make_unique<yaap::BoundFunctionExpression>("interval");
		fn_with_const->return_type = LogicalType::Varchar();
		fn_with_const->bound_fn = support_fn;
		fn_with_const->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Varchar())));
		fn_with_const->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(40, "40")));
		std::unique_ptr<yaap::Expression> fn_const_ptr = std::move(fn_with_const);
		yaap::FoldConstantNullExpr(fn_const_ptr, /*in_filter_truth_context=*/false);
		assert(fn_const_ptr->type == yaap::ExpressionType::BOUND_FUNCTION);

		auto fn_all_null = std::make_unique<yaap::BoundFunctionExpression>("icregexeq");
		fn_all_null->return_type = LogicalType::Boolean();
		fn_all_null->bound_fn = support_fn;
		fn_all_null->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Varchar())));
		fn_all_null->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Varchar())));
		std::unique_ptr<yaap::Expression> fn_null_ptr = std::move(fn_all_null);
		yaap::FoldConstantNullExpr(fn_null_ptr, /*in_filter_truth_context=*/false);
		assert(fn_null_ptr->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(fn_null_ptr.get())->IsNull());

		/* Widening kCastIntToInt wrapping integer const must still preserve validates_const_args_on_null call */
		auto widened_tm = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundConstantExpression>(Value::Smallint(40, "40")),
			LogicalType::Integer(),
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastIntToInt, "cast_int",
				{LogicalType::Smallint()}, LogicalType::Integer()));
		auto fn_widened_cast = std::make_unique<yaap::BoundFunctionExpression>("interval");
		fn_widened_cast->return_type = LogicalType::Varchar();
		fn_widened_cast->bound_fn = support_fn;
		fn_widened_cast->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Varchar())));
		fn_widened_cast->children.push_back(std::move(widened_tm));
		std::unique_ptr<yaap::Expression> fn_cast_ptr = std::move(fn_widened_cast);
		yaap::FoldConstantNullExpr(fn_cast_ptr, /*in_filter_truth_context=*/false);
		assert(fn_cast_ptr->type == yaap::ExpressionType::BOUND_FUNCTION);
	}

	/* 2. RemoveUnusedColumns:
	 *    - Eliminates dead non-throwing LogicalWindow whose window bindings are unused;
	 *    - Compacts dead columns out of non-positional LogicalProjection and remaps bindings. */
	{
		auto g = make_int_get(1, "base_w", 3);
		auto sub_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});
		for (size_t c = 0; c < 3; ++c)
		{
			sub_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{c}},
				"base_w", "c" + std::to_string(c), LogicalType::Integer()));
			sub_proj->output_names.push_back("p" + std::to_string(c));
		}
		sub_proj->children.push_back(std::move(g));

		/* Live window referencing sub_proj col 2, topped by dead window (table 4) */
		auto live_win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{3});
		live_win->function_names.push_back("row_number");
		live_win->output_names.push_back("rn_live");
		yaap::WindowExprNode we_live;
		we_live.function_name = "row_number";
		we_live.kind = yaap::WindowFunctionKind::ROW_NUMBER;
		we_live.return_type = LogicalType::Bigint();
		live_win->window_exprs.push_back(std::move(we_live));
		live_win->partitions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{2}},
			"sub_proj", "p2", LogicalType::Integer()));
		live_win->children.push_back(std::move(sub_proj));

		auto dead_win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{4});
		dead_win->function_names.push_back("row_number");
		dead_win->output_names.push_back("rn_dead");
		yaap::WindowExprNode we_dead;
		we_dead.function_name = "row_number";
		we_dead.kind = yaap::WindowFunctionKind::ROW_NUMBER;
		we_dead.return_type = LogicalType::Bigint();
		dead_win->window_exprs.push_back(std::move(we_dead));
		dead_win->children.push_back(std::move(live_win));

		/* Root projection keeps 2 positional outputs: sub_proj.p2 and live_win.rn_live */
		auto root_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{5});
		root_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{2}},
			"sub_proj", "p2", LogicalType::Integer()));
		root_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"live_win", "rn_live", LogicalType::Bigint()));
		root_proj->output_names = {"out_p2", "out_rn"};
		root_proj->children.push_back(std::move(dead_win));

		yaap::RemoveUnusedColumns ruc;
		auto out = ruc.Optimize(std::move(root_proj));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		const auto *out_root = static_cast<const yaap::LogicalProjection *>(out.get());
		assert(out_root->expressions.size() == 2);
		/* dead_win (table 4) must be eliminated, leaving live_win (table 3) directly below root_proj */
		assert(out_root->children[0]->type == yaap::LogicalOperatorType::LOGICAL_WINDOW);
		const auto *out_win = static_cast<const yaap::LogicalWindow *>(out_root->children[0].get());
		assert(out_win->table_index.index == 3);
		/* sub_proj (table 2) must be compacted from 3 columns down to 1 column (new index 0) */
		const auto *out_sub = static_cast<const yaap::LogicalProjection *>(out_win->children[0].get());
		assert(out_sub->expressions.size() == 1);
		const auto *remapped_root_cr =
			static_cast<const yaap::BoundColumnRefExpression *>(out_root->expressions[0].get());
		assert(remapped_root_cr->binding.table_index.index == 2);
		assert(remapped_root_cr->binding.column_index.index == 0);
		const auto *remapped_win_cr =
			static_cast<const yaap::BoundColumnRefExpression *>(out_win->partitions[0].get());
		assert(remapped_win_cr->binding.table_index.index == 2);
		assert(remapped_win_cr->binding.column_index.index == 0);
	}

	/* 3. PlannerNormalizer pre-decorrelation convergence:
	 *    - Hoists outer-only filter & uncorrelated JOIN_SINGLE out of LATERAL (JOIN_INNER),
	 *      lifts outer pass-through projection columns, and converts directly into CrossProduct;
	 *    - Strips redundant LIMIT from JOIN_SEMI (EXISTS). */
	{
		auto outer_g = make_int_get(1, "outer_l", 2);
		auto inner_g = make_int_get(2, "inner_r", 1);
		auto scalar_g = make_int_get(3, "scalar_s", 1);
		auto scalar_lim = std::make_unique<yaap::LogicalLimit>();
		scalar_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
		scalar_lim->children.push_back(std::move(scalar_g));

		/* Inner filter only references outer_l.c0 */
		auto outer_only_cmp = yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"outer_l", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10")));
		outer_only_cmp->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, ">",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
		auto inner_flt = std::make_unique<yaap::LogicalFilter>();
		inner_flt->expressions.push_back(std::move(outer_only_cmp));
		inner_flt->children.push_back(std::move(inner_g));

		auto inner_sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		inner_sj->children.push_back(std::move(inner_flt));
		inner_sj->children.push_back(std::move(scalar_lim));

		/* Inner projection outputs: [outer_l.c1, scalar_s.c0, inner_r.c0] */
		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{4});
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"outer_l", "c1", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"scalar_s", "c0", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"inner_r", "c0", LogicalType::Integer()));
		inner_proj->output_names = {"o_c1", "s_c0", "i_c0"};
		inner_proj->children.push_back(std::move(inner_sj));

		auto inner_lim = std::make_unique<yaap::LogicalLimit>();
		inner_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(20, "20"));
		inner_lim->children.push_back(std::move(inner_proj));

		auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DEPENDENT);
		dep->correlated_columns.push_back(yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}});
		dep->correlated_columns.push_back(yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}});
		dep->children.push_back(std::move(outer_g));
		dep->children.push_back(std::move(inner_lim));

		/* Also wrap a conditionless SEMI join (EXISTS style) with redundant LIMIT 5 above dep */
		auto semi_rhs = make_int_get(5, "exists_t", 1);
		auto semi_lim = std::make_unique<yaap::LogicalLimit>();
		semi_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5, "5"));
		semi_lim->children.push_back(std::move(semi_rhs));
		auto semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
		semi->children.push_back(std::move(dep));
		semi->children.push_back(std::move(semi_lim));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{6});
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{4}, yaap::ProjectionIndex{0}},
			"inner_proj", "o_c1", LogicalType::Integer()));
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{4}, yaap::ProjectionIndex{1}},
			"inner_proj", "s_c0", LogicalType::Integer()));
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{4}, yaap::ProjectionIndex{2}},
			"inner_proj", "i_c0", LogicalType::Integer()));
		top_proj->output_names = {"r0", "r1", "r2"};
		top_proj->children.push_back(std::move(semi));

		yaap::LogicalPlanner normalizer;
		auto norm = normalizer.Normalize(std::move(top_proj));
		assert(norm != nullptr);

		auto inspect_tree = [](const yaap::LogicalOperator *root,
							   bool &out_dep, bool &out_dg, bool &out_win,
							   bool &out_cp, bool &out_semi_lim) {
			out_dep = out_dg = out_win = out_cp = out_semi_lim = false;
			std::vector<const yaap::LogicalOperator *> st{root};
			while (!st.empty())
			{
				const auto *cur = st.back();
				st.pop_back();
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
					static_cast<const yaap::LogicalComparisonJoin *>(cur)->IsDependent())
					out_dep = true;
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_DELIM_GET)
				out_dg = true;
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
					out_win = true;
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
					out_cp = true;
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
					static_cast<const yaap::LogicalComparisonJoin *>(cur)->join_type == yaap::JOIN_SEMI &&
					cur->children.size() == 2 &&
					cur->children[1]->type == yaap::LogicalOperatorType::LOGICAL_LIMIT)
					out_semi_lim = true;
				for (const auto &ch : cur->children)
					st.push_back(ch.get());
			}
		};

		bool has_dep_join = false;
		bool has_delim_get = false;
		bool has_window = false;
		bool has_cross_product = false;
		bool semi_has_limit = false;
		inspect_tree(norm.get(), has_dep_join, has_delim_get, has_window, has_cross_product, semi_has_limit);
		assert(!has_dep_join);
		assert(!has_delim_get);
		assert(!has_window);
		assert(has_cross_product);
		/* PlannerNormalizer strictly confines itself to correlated joins; SemiJoinSimplification owns uncorrelated SEMI/ANTI. */
		assert(semi_has_limit);

		yaap::SemiJoinSimplification sjs;
		norm = sjs.Optimize(std::move(norm));
		inspect_tree(norm.get(), has_dep_join, has_delim_get, has_window, has_cross_product, semi_has_limit);
		assert(!semi_has_limit);
	}

	/* 4. PR #79 review regressions:
	 *    - Conditioned JOIN_SEMI preserves RHS LIMIT 5;
	 *    - Un-limited / throwing JOIN_SINGLE is NOT hoisted out of LATERAL;
	 *    - Empty-prune refuses RHS containing JOIN_SINGLE(..., LIMIT 5) or throwing VALUES;
	 *    - RemapPlanColumnBindings updates MaterializedCTE output_bindings and DelimGet correlated_columns. */
	{
		/* 4a. Conditioned JOIN_SEMI preserves LIMIT 5 */
		auto left_g = make_int_get(1, "semi_l", 1);
		auto right_g = make_int_get(2, "semi_r", 1);
		auto right_lim = std::make_unique<yaap::LogicalLimit>();
		right_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5, "5"));
		right_lim->children.push_back(std::move(right_g));
		auto cond_semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
		cond_semi->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"semi_l", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"semi_r", "c0", LogicalType::Integer())));
		cond_semi->children.push_back(std::move(left_g));
		cond_semi->children.push_back(std::move(right_lim));
		yaap::LogicalPlanner normalizer;
		yaap::SemiJoinSimplification sjs;
		auto norm = sjs.Optimize(normalizer.Normalize(std::move(cond_semi)));
		assert(norm != nullptr && norm->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(norm->children.size() == 2 && norm->children[1]->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
	}
	{
		/* 4b. JOIN_SINGLE with un-limited RHS or throwing expr must NOT hoist out of LATERAL */
		for (bool test_throwing : {false, true})
		{
			auto outer_g = make_int_get(1, "outer_u", 1);
			auto inner_g = make_int_get(2, "inner_u", 1);
			auto scalar_g = make_int_get(3, "scalar_u", 1);
			std::unique_ptr<yaap::LogicalOperator> single_rhs = std::move(scalar_g);
			if (test_throwing)
			{
				auto div_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{4});
				auto div_zero = std::make_unique<yaap::BoundFunctionExpression>("/");
				div_zero->return_type = LogicalType::Integer();
				div_zero->bound_fn = freg.MakeNativeBoundFunction(
					NativeKernelId::kDivI32Checked, "div",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
				div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
				div_zero->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
					"scalar_u", "c0", LogicalType::Integer()));
				div_proj->expressions.push_back(std::move(div_zero));
				div_proj->output_names = {"d"};
				div_proj->children.push_back(std::move(single_rhs));
				auto lim1 = std::make_unique<yaap::LogicalLimit>();
				lim1->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
				lim1->children.push_back(std::move(div_proj));
				single_rhs = std::move(lim1);
			}
			auto inner_sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
			inner_sj->children.push_back(std::move(inner_g));
			inner_sj->children.push_back(std::move(single_rhs));

			/* Filter inside LATERAL referencing inner_u so hoisting would evaluate scalar_u before filter */
			auto false_flt = std::make_unique<yaap::LogicalFilter>();
			false_flt->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));
			false_flt->children.push_back(std::move(inner_sj));

			auto corr_cmp = yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
					"outer_u", "c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
					"inner_u", "c0", LogicalType::Integer()));
			corr_cmp->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
			auto corr_flt = std::make_unique<yaap::LogicalFilter>();
			corr_flt->expressions.push_back(std::move(corr_cmp));
			corr_flt->children.push_back(std::move(false_flt));

			auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{5});
			inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{test_throwing ? yaap::TableIndex{4} : yaap::TableIndex{3},
				                    yaap::ProjectionIndex{0}},
				"s", "v", LogicalType::Integer()));
			inner_proj->output_names = {"v"};
			inner_proj->children.push_back(std::move(corr_flt));

			auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DEPENDENT);
			dep->correlated_columns.push_back(yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}});
			dep->children.push_back(std::move(outer_g));
			dep->children.push_back(std::move(inner_proj));

			yaap::LogicalPlanner normalizer;
			auto norm = normalizer.Normalize(std::move(dep));
			assert(norm != nullptr);
			/* Find top join; scalar_u (JOIN_SINGLE) must remain inside children[1], never hoisted onto children[0]. */
			assert(norm->children.size() == 2);
			std::set<size_t> left_tables;
			yaap::CollectOutputTables(norm->children[0].get(), left_tables);
			assert(left_tables.count(3) == 0);
		}
	}
	{
		/* 4c. Empty-prune refuses RHS containing JOIN_SINGLE(..., LIMIT 5) or throwing VALUES(1/0) */
		auto run_empty_semi = [&](std::unique_ptr<yaap::LogicalOperator> empty_rhs) {
			auto left_g = make_int_get(1, "ep_l", 1);
			auto semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
			semi->children.push_back(std::move(left_g));
			semi->children.push_back(std::move(empty_rhs));
			yaap::LogicalPlanner normalizer;
			yaap::SemiJoinSimplification sjs;
			return sjs.Optimize(normalizer.Normalize(std::move(semi)));
		};

		/* Case A: statically empty JOIN_SEMI whose RHS has JOIN_SINGLE(..., LIMIT 5) */
		auto s_left = make_int_get(2, "ep_r", 1);
		auto s_right = make_int_get(3, "ep_s", 1);
		auto lim5 = std::make_unique<yaap::LogicalLimit>();
		lim5->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5, "5"));
		lim5->children.push_back(std::move(s_right));
		auto bad_single = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		bad_single->children.push_back(std::move(s_left));
		bad_single->children.push_back(std::move(lim5));
		auto empty_flt = std::make_unique<yaap::LogicalFilter>();
		empty_flt->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));
		empty_flt->children.push_back(std::move(bad_single));
		auto out_a = run_empty_semi(std::move(empty_flt));
		assert(out_a != nullptr && out_a->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);

		/* Case B: statically empty JOIN_SEMI whose RHS has VALUES(1/0) */
		auto vals = std::make_unique<yaap::LogicalValues>(yaap::TableIndex{4});
		vals->output_names = {"c0"};
		vals->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
		auto div_zero = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_zero->return_type = LogicalType::Integer();
		div_zero->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		std::vector<std::unique_ptr<yaap::Expression>> vrow;
		vrow.push_back(std::move(div_zero));
		vals->rows.push_back(std::move(vrow));
		auto empty_v_flt = std::make_unique<yaap::LogicalFilter>();
		empty_v_flt->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));
		empty_v_flt->children.push_back(std::move(vals));
		auto out_b = run_empty_semi(std::move(empty_v_flt));
		assert(out_b != nullptr && out_b->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
	}
	{
		/* 4d. RemapPlanColumnBindings updates MaterializedCTE::output_bindings and DelimGet::correlated_columns */
		auto cte = std::make_unique<yaap::LogicalMaterializedCTE>(yaap::TableIndex{10}, "c");
		cte->output_bindings.push_back(yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}});
		cte->output_names = {"x"};
		auto dg = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{11});
		dg->outer_bindings.push_back(yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}});
		dg->correlated_columns.push_back(yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}});
		cte->children.push_back(make_int_get(1, "cte_body", 3));
		cte->children.push_back(std::move(dg));

		std::map<std::pair<size_t, size_t>, yaap::ColumnBinding> rep;
		rep[{1, 2}] = yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}};
		yaap::RemapPlanColumnBindings(cte.get(), rep);
		assert(cte->output_bindings[0].column_index.index == 0);
		const auto *remapped_dg = static_cast<const yaap::LogicalDelimGet *>(cte->children[1].get());
		assert(remapped_dg->outer_bindings[0].column_index.index == 0);
		assert(remapped_dg->correlated_columns[0].column_index.index == 0);
	}
}

static void
TestSqlsmithRun49334757102Remediation()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_int_get = [](size_t tid, const char *name, size_t ncols = 2) {
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, 9500u + tid, name);
		g->SetBaseCardinality(512);
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{c});
		}
		return g;
	};

	/* 1. Unreferenced non-inverted JOIN_MARK must be eliminated directly
	 *    (preserving all left rows), NEVER converted to row-filtering JOIN_SEMI. */
	{
		auto left_g = make_int_get(1, "mark_left", 1);
		auto right_g = make_int_get(2, "mark_empty_right", 1);
		right_g->filters.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));

		auto mark_j = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK);
		mark_j->mark_index = yaap::TableIndex{3};
		mark_j->invert_result = false;
		mark_j->null_aware_mark = false;
		mark_j->children.push_back(std::move(left_g));
		mark_j->children.push_back(std::move(right_g));

		auto root_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{4});
		root_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"mark_left", "mark_left_c0", LogicalType::Integer()));
		root_proj->output_names = {"c0"};
		root_proj->children.push_back(std::move(mark_j));

		yaap::LogicalPlanner normalizer;
		auto out = normalizer.Normalize(std::move(root_proj));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		/* JOIN_MARK must be eliminated completely, leaving mark_left directly under root_proj */
		assert(out->children.size() == 1 && out->children[0] != nullptr);
		assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const yaap::LogicalGet *>(out->children[0].get())->table_index.index == 1);
	}

	/* 2. IsGuaranteedNonThrowingExpr for DECIMAL STDDEV_SAMP + multi-JOIN_SINGLE chain
	 *    pushdown into LOGICAL_DELIM_JOIN outer driver in FilterPushdown. */
	{
		BoundAggregateFunction stddev_fn;
		stddev_fn.canonical_name = "agg.stddev_samp";
		stddev_fn.agg_hash = 0x12345678ULL;
		stddev_fn.return_type = LogicalType::Decimal(38, 16);
		auto stddev_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"stddev_samp", stddev_fn, false, LogicalType::Decimal(38, 16));
		stddev_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"cust_dec", "acctbal", LogicalType::Decimal(12, 2)));
		assert(IsGuaranteedNonThrowingExpr(stddev_expr.get(), true, false));

		/* Multi-JOIN_SINGLE chain S2 -> S1 -> LOGICAL_DELIM_JOIN(left_driver, lateral_rhs):
		 * throwing filter referencing only left_driver + S1 + S2 pushes onto left_driver. */
		auto left_drv = make_int_get(1, "delim_drv", 1);
		auto lat_rhs = make_int_get(2, "lat_rhs", 1);
		auto delim_j = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DELIM);
		delim_j->correlated_columns.push_back(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}});
		delim_j->children.push_back(std::move(left_drv));
		delim_j->children.push_back(std::move(lat_rhs));

		auto s1_g = make_int_get(3, "init_s1", 1);
		auto s1_lim = std::make_unique<yaap::LogicalLimit>();
		s1_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
		s1_lim->children.push_back(std::move(s1_g));
		auto sj1 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj1->children.push_back(std::move(delim_j));
		sj1->children.push_back(std::move(s1_lim));

		auto s2_g = make_int_get(4, "init_s2", 1);
		auto s2_lim = std::make_unique<yaap::LogicalLimit>();
		s2_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
		s2_lim->children.push_back(std::move(s2_g));
		auto sj2 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj2->children.push_back(std::move(sj1));
		sj2->children.push_back(std::move(s2_lim));

		BoundFunction host_bpchar_fn;
		host_bpchar_fn.provider = FunctionProviderKind::HOST_ADAPTER;
		host_bpchar_fn.host_payload = {1};
		host_bpchar_fn.signature.name = "bpchar_len_check";
		host_bpchar_fn.signature.arg_types = {
			LogicalType::Integer(), LogicalType::Integer(), LogicalType::Integer()};
		host_bpchar_fn.signature.return_type = LogicalType::Boolean();
		host_bpchar_fn.properties.deterministic = true;
		host_bpchar_fn.properties.default_null_behavior = true;

		auto outer_pred = std::make_unique<yaap::BoundFunctionExpression>("bpchar_len_check");
		outer_pred->return_type = LogicalType::Boolean();
		outer_pred->bound_fn = host_bpchar_fn;
		outer_pred->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"delim_drv", "c0", LogicalType::Integer()));
		outer_pred->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"init_s1", "c0", LogicalType::Integer()));
		outer_pred->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{4}, yaap::ProjectionIndex{0}},
			"init_s2", "c0", LogicalType::Integer()));

		auto top_flt = std::make_unique<yaap::LogicalFilter>();
		top_flt->expressions.push_back(std::move(outer_pred));
		top_flt->children.push_back(std::move(sj2));

		yaap::SingleJoinPlacement sjp;
		auto out = sjp.Optimize(std::move(top_flt));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			   static_cast<const yaap::LogicalComparisonJoin *>(out.get())->IsDelim());
		/* S2 -> S1 + outer_pred must now sit inside DELIM_JOIN->children[0] */
		assert(out->children[0] != nullptr &&
			   out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
	}

	/* 3. PlannerNormalizer:
	 *    - Strips redundant DISTINCT inside JOIN_SEMI, prunes newly dead scalar
	 *      subquery before decorrelation (zero DELIM_GET), and bounds unused
	 *      uncorrelated CROSS_PRODUCT branches behind JOIN_SINGLE with LIMIT 1. */
	{
		auto outer_g = make_int_get(1, "semi_outer", 1);
		auto uncorr_a = make_int_get(2, "unused_orders", 1);
		auto uncorr_b = make_int_get(3, "unused_chunk", 1);
		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->estimated_cardinality = 512 * 512;
		cp->children.push_back(std::move(uncorr_a));
		cp->children.push_back(std::move(uncorr_b));

		auto max_g = make_int_get(4, "type_ext", 1);
		BoundAggregateFunction max_fn;
		max_fn.canonical_name = "agg.max";
		max_fn.agg_hash = 0x87654321ULL;
		max_fn.return_type = LogicalType::Integer();
		auto max_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"max", max_fn, false, LogicalType::Integer());
		max_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{4}, yaap::ProjectionIndex{0}},
			"type_ext", "type_ext_c0", LogicalType::Integer()));
		auto max_agg = std::make_unique<yaap::LogicalAggregate>(yaap::TableIndex{5}, yaap::TableIndex{6});
		max_agg->expressions.push_back(std::move(max_expr));
		max_agg->children.push_back(std::move(max_g));

		auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj->children.push_back(std::move(cp));
		sj->children.push_back(std::move(max_agg));

		auto corr_cmp = yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{6}, yaap::ProjectionIndex{0}},
				"max_agg", "max", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"semi_outer", "semi_outer_c0", LogicalType::Integer()));
		corr_cmp->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, ">",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
		auto corr_flt = std::make_unique<yaap::LogicalFilter>();
		corr_flt->expressions.push_back(std::move(corr_cmp));
		corr_flt->children.push_back(std::move(sj));

		auto sub_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{7});
		sub_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"unused_orders", "c0", LogicalType::Integer()));
		sub_proj->output_names = {"d0"};
		sub_proj->children.push_back(std::move(corr_flt));

		auto dist = std::make_unique<yaap::LogicalDistinct>();
		dist->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{7}, yaap::ProjectionIndex{0}},
			"sub_proj", "d0", LogicalType::Integer()));
		dist->children.push_back(std::move(sub_proj));

		auto dep_semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI, yaap::CorrelationMode::DEPENDENT);
		dep_semi->correlated_columns.push_back(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}});
		dep_semi->children.push_back(std::move(outer_g));
		dep_semi->children.push_back(std::move(dist));

		yaap::LogicalPlanner normalizer;
		auto norm = normalizer.Normalize(std::move(dep_semi));
		assert(norm != nullptr);

		bool has_distinct = false;
		bool has_delim_get = false;
		size_t limit_one_count = 0;
		std::vector<const yaap::LogicalOperator *> stack{norm.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_DISTINCT)
				has_distinct = true;
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_DELIM_GET)
				has_delim_get = true;
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_LIMIT)
			{
				const auto *lim = static_cast<const yaap::LogicalLimit *>(cur);
				if (lim->limit_count && lim->limit_count->type == yaap::ExpressionType::BOUND_CONSTANT &&
					static_cast<const yaap::BoundConstantExpression *>(lim->limit_count.get())->val.GetInt64() == 1)
					++limit_one_count;
			}
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!has_distinct);
		assert(!has_delim_get);
		assert(limit_one_count >= 1);
	}

	/* 4. FilterPushdown post-pushdown empty-sibling propagation:
	 *    Pushing a throwing host predicate onto left_get of CrossProduct(left_get, empty_right_get)
	 *    must preserve left_get's throwing predicate instead of overwriting it with Boolean(false). */
	{
		auto left_g = make_int_get(1, "throwing_part", 1);
		auto right_g = make_int_get(2, "empty_lateral", 1);
		right_g->filters.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));

		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->children.push_back(std::move(left_g));
		cp->children.push_back(std::move(right_g));

		BoundFunction host_throw_fn;
		host_throw_fn.provider = FunctionProviderKind::HOST_ADAPTER;
		host_throw_fn.host_payload = {1};
		host_throw_fn.signature.name = "range_parse_check";
		host_throw_fn.signature.arg_types = {LogicalType::Integer()};
		host_throw_fn.signature.return_type = LogicalType::Boolean();
		host_throw_fn.properties.deterministic = true;
		host_throw_fn.properties.default_null_behavior = true;

		auto throw_pred = std::make_unique<yaap::BoundFunctionExpression>("range_parse_check");
		throw_pred->return_type = LogicalType::Boolean();
		throw_pred->bound_fn = host_throw_fn;
		throw_pred->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"throwing_part", "throwing_part_c0", LogicalType::Integer()));

		auto top_flt = std::make_unique<yaap::LogicalFilter>();
		top_flt->expressions.push_back(std::move(throw_pred));
		top_flt->children.push_back(std::move(cp));

		yaap::FilterPushdown fp;
		yaap::EmptyResultPullup erp;
		auto out = erp.Optimize(fp.Optimize(std::move(top_flt)));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
		assert(out->children[0] != nullptr);
		if (out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER)
		{
			const auto *out_flt = static_cast<const yaap::LogicalFilter *>(out->children[0].get());
			assert(out_flt->expressions.size() == 1);
			assert(out_flt->expressions[0]->type == yaap::ExpressionType::BOUND_FUNCTION);
			const auto *out_left = static_cast<const yaap::LogicalGet *>(out_flt->children[0].get());
			assert(out_left->filters.empty());
		}
		else
		{
			const auto *out_left = static_cast<const yaap::LogicalGet *>(out->children[0].get());
			assert(out_left->filters.size() == 1);
			assert(out_left->filters[0]->type == yaap::ExpressionType::BOUND_FUNCTION);
		}
	}

	/* 5. PR #81 review regressions:
	 *    - BoundUnusedDuplicateInsensitiveBranches must NOT wrap a nested correlated
	 *      dependent-join driver in LIMIT 1 inside JOIN_SEMI;
	 *    - Unreferenced non-inverted JOIN_MARK with throwing VALUES(1/0) on RHS must NOT be pruned. */
	{
		auto outer_g = make_int_get(1, "semi_outer_corr", 1);
		auto lat_drv = make_int_get(2, "lat_driver", 1);
		auto lat_inner = make_int_get(3, "lat_inner", 1);

		auto corr_eq = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"lat_inner", "lat_inner_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"lat_driver", "lat_driver_c0", LogicalType::Integer()));
		corr_eq->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
		auto lat_flt = std::make_unique<yaap::LogicalFilter>();
		lat_flt->expressions.push_back(std::move(corr_eq));
		lat_flt->children.push_back(std::move(lat_inner));

		auto nested_dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DEPENDENT);
		nested_dep->correlated_columns.push_back(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}});
		nested_dep->children.push_back(std::move(lat_drv));
		nested_dep->children.push_back(std::move(lat_flt));

		auto top_semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
		top_semi->children.push_back(std::move(outer_g));
		top_semi->children.push_back(std::move(nested_dep));

		yaap::LogicalPlanner normalizer;
		yaap::SemiJoinSimplification sjs;
		auto norm = sjs.Optimize(normalizer.Normalize(std::move(top_semi)));
		assert(norm != nullptr);
		/* lat_driver (table 2) drives correlated lat_inner and must NOT be wrapped in LIMIT 1 */
		bool driver_bounded = false;
		std::vector<const yaap::LogicalOperator *> stack{norm.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_LIMIT && !cur->children.empty())
			{
				std::set<size_t> lim_tables;
				yaap::CollectOutputTables(const_cast<yaap::LogicalOperator *>(cur->children[0].get()), lim_tables);
				if (lim_tables.count(2) > 0 && lim_tables.count(3) == 0)
					driver_bounded = true;
			}
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!driver_bounded);

		/* Unreferenced non-inverted JOIN_MARK with throwing VALUES(1/0) must stay intact */
		auto m_left = make_int_get(10, "m_left", 1);
		auto vals = std::make_unique<yaap::LogicalValues>(yaap::TableIndex{11});
		vals->output_names = {"c0"};
		vals->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
		auto div_zero = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_zero->return_type = LogicalType::Integer();
		div_zero->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		std::vector<std::unique_ptr<yaap::Expression>> vrow;
		vrow.push_back(std::move(div_zero));
		vals->rows.push_back(std::move(vrow));
		auto m_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{12});
		m_proj->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		m_proj->output_names = {"one"};
		m_proj->children.push_back(std::move(vals));

		auto throw_mark = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK);
		throw_mark->mark_index = yaap::TableIndex{13};
		throw_mark->invert_result = false;
		throw_mark->null_aware_mark = false;
		throw_mark->children.push_back(std::move(m_left));
		throw_mark->children.push_back(std::move(m_proj));

		auto r_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{14});
		r_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
			"m_left", "m_left_c0", LogicalType::Integer()));
		r_proj->output_names = {"c0"};
		r_proj->children.push_back(std::move(throw_mark));

		auto out_mark = normalizer.Normalize(std::move(r_proj));
		assert(out_mark != nullptr && out_mark->children.size() == 1);
		assert(out_mark->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);

		/* BoundUnusedDuplicateInsensitiveBranches must preserve penetrating table references
		 * (t != proj->table_index.index) across LOGICAL_PROJECTION so a referenced branch
		 * below the projection is NOT wrapped in LIMIT 1 while its unreferenced sibling IS. */
		auto semi_l = make_int_get(20, "semi_l_pen", 1);
		auto used_r = make_int_get(21, "used_below_proj", 1);
		auto unused_r = make_int_get(22, "unused_below_proj", 1);
		auto rhs_cp = std::make_unique<yaap::LogicalCrossProduct>();
		rhs_cp->estimated_cardinality = 512 * 512;
		rhs_cp->children.push_back(std::move(used_r));
		rhs_cp->children.push_back(std::move(unused_r));

		auto pass_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{23});
		pass_proj->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		pass_proj->output_names = {"dummy"};
		pass_proj->children.push_back(std::move(rhs_cp));

		auto pen_eq = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}},
				"semi_l_pen", "semi_l_pen_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}},
				"used_below_proj", "used_below_proj_c0", LogicalType::Integer()));
		pen_eq->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());

		auto pen_semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
		pen_semi->conditions.push_back(std::move(pen_eq));
		pen_semi->children.push_back(std::move(semi_l));
		pen_semi->children.push_back(std::move(pass_proj));

		/*
		 * Note: `pen_semi` deliberately constructs a synthetic penetrating
		 * binding `(21, 0)` across `pass_proj` to exercise SemiJoinSimplification's
		 * defensive `BoundUnusedDuplicateInsensitiveBranches` guard; bypass
		 * `LogicalPlanner::Normalize` so `VerifyLogicalPlan` doesn't reject the
		 * intentionally malformed projection boundary.
		 */
		auto out_pen = sjs.Optimize(std::move(pen_semi));
		assert(out_pen != nullptr);
		bool used_branch_bounded = false;
		bool unused_branch_bounded = false;
		std::vector<const yaap::LogicalOperator *> pen_stack{out_pen.get()};
		while (!pen_stack.empty())
		{
			const auto *cur = pen_stack.back();
			pen_stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_LIMIT && !cur->children.empty())
			{
				std::set<size_t> lim_tables;
				yaap::CollectOutputTables(
					const_cast<yaap::LogicalOperator *>(cur->children[0].get()), lim_tables);
				if (lim_tables.count(21) > 0)
					used_branch_bounded = true;
				if (lim_tables.count(22) > 0 && lim_tables.count(21) == 0)
					unused_branch_bounded = true;
			}
			for (const auto &ch : cur->children)
				pen_stack.push_back(ch.get());
		}
		assert(!used_branch_bounded);
		assert(unused_branch_bounded);
	}
}

static void
TestConstantOrderPruningAndDistinctProp()
{
	/* Helper: LogicalGet -> LogicalProjection([const 'store', col1]) */
	auto make_proj_with_const = [](size_t get_tid, size_t proj_tid) {
		auto get = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{get_tid}, 9800u + get_tid, "const_ord_src");
		get->SetBaseCardinality(1000);
		get->output_names = {"k"};
		get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get->projected_columns = {yaap::ProjectionIndex{0}};

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{proj_tid});
		proj->output_names = {"channel", "k"};
		proj->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("store", LogicalType::Varchar())));
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{get_tid}, yaap::ProjectionIndex{0}},
			"const_ord_src", "k", LogicalType::Integer()));
		proj->children.push_back(std::move(get));
		return proj;
	};

	yaap::LogicalPlanner normalizer;
	yaap::ConstantSimplification fp;

	/* 1. q14b shape: ORDER BY const_col, non_const_col -> constant sort key pruned */
	{
		auto proj = make_proj_with_const(1, 2);
		auto ord = std::make_unique<yaap::LogicalOrder>();
		ord->orders.push_back(yaap::OrderByNode{
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"proj", "channel", LogicalType::Varchar()),
			true, false});
		ord->orders.push_back(yaap::OrderByNode{
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
				"proj", "k", LogicalType::Integer()),
			true, false});
		ord->children.push_back(std::move(proj));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		top_proj->output_names = {"channel", "k"};
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"proj", "channel", LogicalType::Varchar()));
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
			"proj", "k", LogicalType::Integer()));
		top_proj->children.push_back(std::move(ord));

		auto norm = normalizer.Normalize(std::move(top_proj));
		norm = fp.Optimize(std::move(norm));
		assert(norm != nullptr);

		const yaap::LogicalOrder *found_ord = nullptr;
		std::vector<const yaap::LogicalOperator *> stack{norm.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_ORDER)
				found_ord = static_cast<const yaap::LogicalOrder *>(cur);
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(found_ord != nullptr);
		assert(found_ord->orders.size() == 1);
		assert(found_ord->orders[0].expression != nullptr);
		assert(found_ord->orders[0].expression->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		const auto *kept_cr =
			static_cast<const yaap::BoundColumnRefExpression *>(found_ord->orders[0].expression.get());
		assert(kept_cr->return_type.id == LogicalTypeId::INTEGER);
		assert(kept_cr->binding.table_index.index == 2);
		assert(kept_cr->binding.column_index.index == 0);
	}

	/* 2. All-constant ORDER BY without WITH TIES -> LOGICAL_ORDER elided completely */
	{
		auto proj = make_proj_with_const(10, 11);
		auto ord = std::make_unique<yaap::LogicalOrder>();
		ord->orders.push_back(yaap::OrderByNode{
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{11}, yaap::ProjectionIndex{0}},
				"proj", "channel", LogicalType::Varchar()),
			true, false});
		ord->children.push_back(std::move(proj));

		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->limit_with_ties = false;
		lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5));
		lim->children.push_back(std::move(ord));

		auto norm = normalizer.Normalize(std::move(lim));
		norm = fp.Optimize(std::move(norm));
		assert(norm != nullptr && norm->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		bool has_order = false;
		std::vector<const yaap::LogicalOperator *> stack{norm.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_ORDER)
				has_order = true;
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!has_order);
	}

	/* 3. All-constant ORDER BY under LIMIT ... WITH TIES -> preserves one BoundColumnRefExpression */
	{
		auto proj = make_proj_with_const(20, 21);
		auto ord = std::make_unique<yaap::LogicalOrder>();
		ord->orders.push_back(yaap::OrderByNode{
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}},
				"proj", "channel", LogicalType::Varchar()),
			true, false});
		ord->children.push_back(std::move(proj));

		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->limit_with_ties = true;
		lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5));
		lim->children.push_back(std::move(ord));

		auto norm = normalizer.Normalize(std::move(lim));
		norm = fp.Optimize(std::move(norm));
		assert(norm != nullptr && norm->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		assert(!norm->children.empty() && norm->children[0] != nullptr);
		assert(norm->children[0]->type == yaap::LogicalOperatorType::LOGICAL_ORDER);
		const auto *kept_ord = static_cast<const yaap::LogicalOrder *>(norm->children[0].get());
		assert(kept_ord->orders.size() == 1);
		assert(kept_ord->orders[0].expression != nullptr);
		assert(kept_ord->orders[0].expression->type == yaap::ExpressionType::BOUND_COLUMN_REF);
	}

	/* 4. LOGICAL_DISTINCT must never rewrite bare BoundColumnRefExpression into constant */
	{
		auto proj = make_proj_with_const(30, 31);
		auto dist = std::make_unique<yaap::LogicalDistinct>();
		dist->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{31}, yaap::ProjectionIndex{0}},
			"proj", "channel", LogicalType::Varchar()));
		dist->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{31}, yaap::ProjectionIndex{1}},
			"proj", "k", LogicalType::Integer()));
		dist->children.push_back(std::move(proj));

		auto norm = normalizer.Normalize(std::move(dist));
		assert(norm != nullptr && norm->type == yaap::LogicalOperatorType::LOGICAL_DISTINCT);
		const auto *kept_dist = static_cast<const yaap::LogicalDistinct *>(norm.get());
		assert(kept_dist->expressions.size() == 2);
		assert(kept_dist->expressions[0] != nullptr &&
			   kept_dist->expressions[0]->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		assert(kept_dist->expressions[1] != nullptr &&
			   kept_dist->expressions[1]->type == yaap::ExpressionType::BOUND_COLUMN_REF);
	}

	/* 5. Folded pure-constant ORDER BY directly on LogicalOrder under LIMIT ... WITH TIES:
	 *    - positive LIMIT + OFFSET relaxes WITH TIES to post-OFFSET unbounded stream and elides ORDER;
	 *    - LIMIT 0 WITH TIES keeps LIMIT 0 without WITH TIES and elides ORDER. */
	{
		auto proj = make_proj_with_const(40, 41);
		auto ord = std::make_unique<yaap::LogicalOrder>();
		auto folded_case = std::make_unique<yaap::BoundCaseExpression>();
		folded_case->return_type = LogicalType::Varchar();
		folded_case->case_checks.push_back(yaap::CaseCheck{
			std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(true)),
			std::make_unique<yaap::BoundConstantExpression>(
				Value::Varchar("store", LogicalType::Varchar()))});
		folded_case->else_expr = std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("other", LogicalType::Varchar()));
		ord->orders.push_back(yaap::OrderByNode{std::move(folded_case), true, false});
		ord->children.push_back(std::move(proj));

		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->limit_with_ties = true;
		lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(2));
		lim->limit_offset = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1));
		lim->children.push_back(std::move(ord));

		auto norm = normalizer.Normalize(std::move(lim));
		norm = fp.Optimize(std::move(norm));
		assert(norm != nullptr && norm->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		const auto *out_lim = static_cast<const yaap::LogicalLimit *>(norm.get());
		assert(!out_lim->limit_with_ties);
		assert(out_lim->limit_count == nullptr);
		assert(out_lim->limit_offset != nullptr);
		bool has_order = false;
		std::vector<const yaap::LogicalOperator *> stack{norm.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_ORDER)
				has_order = true;
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!has_order);
	}
	{
		auto proj = make_proj_with_const(50, 51);
		auto ord = std::make_unique<yaap::LogicalOrder>();
		ord->orders.push_back(yaap::OrderByNode{
			std::make_unique<yaap::BoundConstantExpression>(
				Value::Varchar("store", LogicalType::Varchar())),
			true, false});
		ord->children.push_back(std::move(proj));

		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->limit_with_ties = true;
		lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(0));
		lim->children.push_back(std::move(ord));

		auto norm = normalizer.Normalize(std::move(lim));
		norm = fp.Optimize(std::move(norm));
		assert(norm != nullptr && norm->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		const auto *out_lim = static_cast<const yaap::LogicalLimit *>(norm.get());
		assert(!out_lim->limit_with_ties);
		assert(out_lim->limit_count != nullptr);
		assert(out_lim->children.size() == 1 &&
			   out_lim->children[0]->type != yaap::LogicalOperatorType::LOGICAL_ORDER);
	}
}

static void
TestOptimizerArchitectureRefactorInvariants()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. LogicalProperties & CardinalityBounds semantic proof layer */
	{
		yaap::LogicalDummyScan dummy(yaap::TableIndex{1});
		const auto dummy_props = yaap::AnalyzeLogicalProperties(&dummy);
		assert(dummy_props.cardinality_bounds.min_rows == 1);
		assert(dummy_props.cardinality_bounds.has_upper_bound);
		assert(dummy_props.cardinality_bounds.max_rows == 1);
		assert(dummy_props.cardinality_bounds.IsAtMostOneRow());
		assert(!dummy_props.cardinality_bounds.IsStaticallyEmpty());
		assert(!dummy_props.may_throw);

		yaap::LogicalValues empty_vals(yaap::TableIndex{2});
		const auto empty_bounds = yaap::DeriveCardinalityBounds(&empty_vals);
		assert(empty_bounds.IsStaticallyEmpty());
		assert(empty_bounds.IsAtMostOneRow());

		auto get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{3}, 9903u, "prop_src");
		get->output_names = {"a", "b"};
		get->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto lim1 = std::make_unique<yaap::LogicalLimit>();
		lim1->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
		lim1->children.push_back(std::move(get));
		const auto lim_props = yaap::AnalyzeLogicalProperties(lim1.get());
		assert(lim_props.cardinality_bounds.min_rows == 0);
		assert(lim_props.cardinality_bounds.IsAtMostOneRow());
		assert(!lim_props.may_throw);
		assert(lim_props.output_columns.size() == 2);

		/* Ungrouped aggregate guarantees [1, 1] rows; checked division marks may_throw = true */
		auto base2 = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{4}, 9904u, "agg_src");
		base2->output_names = {"x"};
		base2->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base2->projected_columns = {yaap::ProjectionIndex{0}};
		auto ungrouped_agg = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{5}, yaap::TableIndex{6});
		ungrouped_agg->children.push_back(std::move(base2));
		const auto agg_bounds = yaap::DeriveCardinalityBounds(ungrouped_agg.get());
		assert(agg_bounds.min_rows == 1 && agg_bounds.has_upper_bound && agg_bounds.max_rows == 1);

		auto throw_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{7});
		auto div_expr = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_expr->return_type = LogicalType::Integer();
		div_expr->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_expr->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10")));
		div_expr->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(2, "2")));
		throw_proj->expressions.push_back(std::move(div_expr));
		throw_proj->output_names = {"q"};
		throw_proj->children.push_back(std::move(ungrouped_agg));
		const auto throw_props = yaap::AnalyzeLogicalProperties(throw_proj.get());
		assert(throw_props.may_throw);
	}

	/* 2. Collision-safe ExprIdentitySet & ExprIdentityMap under forced identical 64-bit Hash() */
	{
		class ForcedCollisionConstExpr final : public yaap::BoundConstantExpression {
		public:
			uint64_t forced_hash;
			ForcedCollisionConstExpr(Value v, uint64_t h)
				: yaap::BoundConstantExpression(std::move(v)), forced_hash(h) {}
			uint64_t Hash() const override { return forced_hash; }
		};

		ForcedCollisionConstExpr c1(Value::Integer(11, "11"), 0xCAFEBABE12345678ULL);
		ForcedCollisionConstExpr c2(Value::Integer(22, "22"), 0xCAFEBABE12345678ULL);
		ForcedCollisionConstExpr c1_dup(Value::Integer(11, "11"), 0xCAFEBABE12345678ULL);
		assert(c1.Hash() == c2.Hash());
		assert(!yaap::ExpressionsSemanticallyEqual(&c1, &c2));
		assert(yaap::ExpressionsSemanticallyEqual(&c1, &c1_dup));

		yaap::ExprIdentitySet id_set;
		id_set.insert(&c1);
		id_set.insert(&c2);
		id_set.insert(&c1_dup);
		assert(id_set.size() == 2);
		assert(id_set.count(&c1) == 1 && id_set.count(&c2) == 1 && id_set.count(&c1_dup) == 1);

		yaap::ExprIdentityMap<int> id_map;
		id_map[&c1] = 101;
		id_map[&c2] = 202;
		assert(id_map.size() == 2);
		assert(id_map.at(&c1_dup) == 101 && id_map.at(&c2) == 202);
	}

	/* 3. Single-pass O(N) bottom-up CardinalityEstimator invokes PopulateGetStats once per leaf */
	{
		class CountingStats final : public yaap::StatsProvider {
		public:
			mutable size_t populate_calls = 0;
			bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
			{
				++populate_calls;
				out.cardinality = 10000;
				for (size_t i = 0; i < get.output_names.size(); ++i)
				{
					yaap::ColumnStats cs{};
					cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
					cs.base_cardinality = 10000;
					cs.base_table_index = get.table_index.index;
					cs.SetHasCatalogStats();
					cs.distinct.distinct_count = 500;
					cs.base_distinct_count = 500;
					cs.table_name = get.table_name;
					cs.column_name = get.output_names[i];
					out.column_stats[i] = cs;
				}
				return true;
			}
			double EstimateComparisonSelectivity(
				const yaap::ColumnStats &, const yaap::BoundConstantExpression *, const std::string &) const override
			{
				return 0.2;
			}
			double EstimateCombinedSelectivity(
				const yaap::ColumnStats &, const std::vector<yaap::ColumnFilterConstraint> &) const override
			{
				return -1.0;
			}
		};

		auto leaf = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9910u, "deep_leaf");
		leaf->output_names = {"k", "v"};
		leaf->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()}};
		leaf->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"deep_leaf", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5"))));
		flt->children.push_back(std::move(leaf));

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"deep_leaf", "v", LogicalType::Integer()));
		proj->output_names = {"v"};
		proj->children.push_back(std::move(flt));

		auto dist = std::make_unique<yaap::LogicalDistinct>();
		dist->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"proj", "v", LogicalType::Integer()));
		dist->children.push_back(std::move(proj));

		auto ord = std::make_unique<yaap::LogicalOrder>();
		ord->orders.push_back(yaap::OrderByNode{
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"proj", "v", LogicalType::Integer()),
			true, false});
		ord->children.push_back(std::move(dist));

		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(25, "25"));
		lim->children.push_back(std::move(ord));

		CountingStats cstats;
		yaap::CardinalityEstimator ce(&cstats);
		std::unique_ptr<yaap::LogicalOperator> est_plan = std::move(lim);
		ce.Estimate(*est_plan);
		assert(est_plan != nullptr);
		assert(cstats.populate_calls == 1);
		assert(est_plan->estimated_cardinality == 25);
	}

	/* 4. PhysicalPlanner accepts pure AccessPathProvider (decoupled from StatsProvider) */
	{
		class PureAccessPathMock final : public yaap::AccessPathProvider {
		public:
			bool SelectTableAccessPath(
				const yaap::TableAccessPathRequest &req,
				yaap::TableAccessPath &out_path) const override
			{
				if (req.relid != 9920u)
					return false;
				out_path.method = yaap::TableAccessMethod::INDEX_SCAN;
				out_path.index_id = 4242u;
				out_path.index_name = "idx_pure_ap_pk";
				return true;
			}
		};

		auto scan_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9920u, "ap_tbl");
		scan_get->SetBaseCardinality(64);
		scan_get->output_names = {"id"};
		scan_get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		scan_get->projected_columns = {yaap::ProjectionIndex{0}};

		PureAccessPathMock ap_mock;
		yaap::PhysicalPlanner phys_planner;
		yaap::core::TypeRegistry test_reg;
		const auto ext_lt = test_reg.RegisterExternal(
			"custom_ext", yaap::core::PhysicalType::INT32, 4,
			yaap::core::kCapByteHashEq, yaap::core::kFlagNone, 0u, 99999u, -1);
		auto phys = phys_planner.CreatePlan(std::move(scan_get), &ap_mock, std::move(test_reg));
		assert(scan_get == nullptr);
		assert(phys && !phys.Empty());
		assert(phys.root != nullptr && phys.root->type == yaap::PhysicalOperatorType::TABLE_SCAN);
		assert(phys.type_registry.Find(ext_lt.ext_handle) != nullptr);
		const auto *pscan = static_cast<const yaap::PhysicalTableScan *>(phys.root.get());
		assert(pscan->access_path.method == yaap::TableAccessMethod::INDEX_SCAN);
		assert(pscan->access_path.index_id == 4242u);
	}

	/* 5. JoinOrderOptimizer JOIN_ANTI vs JOIN_SEMI cardinality when inner relation is empty */
	{
		class EmptyInnerStats final : public yaap::StatsProvider {
		public:
			bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
			{
				const size_t card = (get.table_name == "empty_inner") ? 0 : 1000;
				out.cardinality = card;
				for (size_t i = 0; i < get.output_names.size(); ++i)
				{
					yaap::ColumnStats cs{};
					cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
					cs.base_cardinality = card;
					cs.base_table_index = get.table_index.index;
					cs.SetHasCatalogStats();
					cs.distinct.distinct_count = (card == 0) ? 0 : 100;
					cs.base_distinct_count = cs.distinct.distinct_count;
					cs.table_name = get.table_name;
					cs.column_name = get.output_names[i];
					out.column_stats[i] = cs;
				}
				return true;
			}
			double EstimateComparisonSelectivity(
				const yaap::ColumnStats &, const yaap::BoundConstantExpression *, const std::string &) const override
			{
				return 0.1;
			}
			double EstimateCombinedSelectivity(
				const yaap::ColumnStats &, const std::vector<yaap::ColumnFilterConstraint> &) const override
			{
				return -1.0;
			}
		};

		auto build_empty_rhs_join = [&](int jtype) {
			auto outer = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9931u, "outer_1k");
			outer->output_names = {"k"};
			outer->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			outer->projected_columns = {yaap::ProjectionIndex{0}};

			auto inner = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{2}, 9932u, "empty_inner");
			inner->output_names = {"k"};
			inner->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			inner->projected_columns = {yaap::ProjectionIndex{0}};

			bool found = false;
			BoundFunction bf = freg.ResolveOverload(
				"=",
				{LogicalType::Integer(), LogicalType::Integer()},
				LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ),
				&found);
			assert(found && bf.IsValid());
			auto eq = std::make_unique<yaap::BoundFunctionExpression>("=", std::move(bf), LogicalType::Boolean());
			eq->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"outer_1k", "k", LogicalType::Integer()));
			eq->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"empty_inner", "k", LogicalType::Integer()));

			auto j = std::make_unique<yaap::LogicalComparisonJoin>(jtype);
			j->conditions.push_back(std::move(eq));
			j->children.push_back(std::move(outer));
			j->children.push_back(std::move(inner));
			return j;
		};

		EmptyInnerStats estats;
		yaap::CardinalityEstimator ce(&estats);
		yaap::JoinOrderOptimizer joo(&estats);

		std::unique_ptr<yaap::LogicalOperator> anti_in = build_empty_rhs_join(yaap::JOIN_ANTI);
		ce.Estimate(*anti_in);
		auto anti_plan = joo.Optimize(std::move(anti_in));
		assert(anti_plan != nullptr && anti_plan->estimated_cardinality == 1000);

		std::unique_ptr<yaap::LogicalOperator> semi_in = build_empty_rhs_join(yaap::JOIN_SEMI);
		ce.Estimate(*semi_in);
		auto semi_plan = joo.Optimize(std::move(semi_in));
		assert(semi_plan != nullptr && semi_plan->estimated_cardinality == 0);
	}

	/* 6. StatsProvider and AccessPathProvider are strictly orthogonal base interfaces */
	static_assert(!std::is_base_of_v<yaap::AccessPathProvider, yaap::StatsProvider>,
				  "StatsProvider must not inherit AccessPathProvider");
	static_assert(!std::is_base_of_v<yaap::StatsProvider, yaap::AccessPathProvider>,
				  "AccessPathProvider must not inherit StatsProvider");

	/* 7. Complete structural DeriveCardinalityBounds & unified non-param LIMIT constant parsing */
	{
		auto make_values_n = [](size_t tid, size_t nrows) {
			auto vals = std::make_unique<yaap::LogicalValues>(yaap::TableIndex{tid});
			vals->output_names = {"v"};
			vals->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			vals->projected_columns = {yaap::ProjectionIndex{0}};
			for (size_t r = 0; r < nrows; ++r)
			{
				std::vector<std::unique_ptr<yaap::Expression>> row;
				row.push_back(std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(static_cast<int32_t>(r), std::to_string(r))));
				vals->rows.push_back(std::move(row));
			}
			return vals;
		};

		/* PROJECTION -> ORDER -> WINDOW(rank_limit = 0) -> DUMMY preserves [1, 1] */
		{
			auto dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{101});
			auto win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{102});
			win->rank_limit = 0;
			win->children.push_back(std::move(dummy));
			auto ord = std::make_unique<yaap::LogicalOrder>();
			ord->children.push_back(std::move(win));
			auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{103});
			proj->expressions.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
			proj->output_names = {"one"};
			proj->children.push_back(std::move(ord));

			const auto b = yaap::DeriveCardinalityBounds(proj.get());
			assert(b.min_rows == 1 && b.has_upper_bound && b.max_rows == 1);
			assert(b.IsAtMostOneRow() && !b.IsStaticallyEmpty());
		}

		/* WINDOW(rank_limit = 3) may filter rows, relaxing min_rows to 0 while keeping max_rows = 1 */
		{
			auto dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{104});
			auto win_rl = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{105});
			win_rl->rank_limit = 3;
			win_rl->children.push_back(std::move(dummy));
			const auto b = yaap::DeriveCardinalityBounds(win_rl.get());
			assert(b.min_rows == 0 && b.has_upper_bound && b.max_rows == 1);
		}

		/* Non-empty VALUES(3) -> [3, 3]; LIMIT 2 OFFSET 1 over VALUES(4) -> [2, 2] */
		{
			auto v3 = make_values_n(106, 3);
			const auto b3 = yaap::DeriveCardinalityBounds(v3.get());
			assert(b3.min_rows == 3 && b3.has_upper_bound && b3.max_rows == 3);

			auto lim = std::make_unique<yaap::LogicalLimit>();
			lim->limit_count =
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(2, "2"));
			lim->limit_offset =
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
			lim->children.push_back(make_values_n(107, 4));
			const auto blim = yaap::DeriveCardinalityBounds(lim.get());
			assert(blim.min_rows == 2 && blim.has_upper_bound && blim.max_rows == 2);
		}

		/* Float/Decimal LIMIT 1.0 parses cleanly across IsSubplanProvablyAtMostOneRow & DeriveCardinalityBounds */
		{
			auto scan = std::make_unique<yaap::LogicalGet>(
				yaap::TableIndex{108}, 9940u, "float_lim_src");
			scan->output_names = {"x"};
			scan->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			scan->projected_columns = {yaap::ProjectionIndex{0}};

			auto flim = std::make_unique<yaap::LogicalLimit>();
			flim->limit_count =
				std::make_unique<yaap::BoundConstantExpression>(Value::Double(1.0, "1.0"));
			flim->children.push_back(std::move(scan));

			assert(yaap::IsSubplanProvablyAtMostOneRow(flim.get()));
			const auto bf = yaap::DeriveCardinalityBounds(flim.get());
			assert(bf.min_rows == 0 && bf.has_upper_bound && bf.max_rows == 1);
			assert(yaap::IsSubplanGuaranteedNonThrowing(flim.get(), true));
		}

		/* UNION ALL ([2,2] + [2,2] -> [4,4]) vs UNION ([2,2] U [2,2] -> [1,4]) & JOIN_LEFT / JOIN_MARK */
		{
			auto u_all = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{109}, yaap::SetOperationType::UNION, /*all=*/true);
			u_all->children.push_back(make_values_n(110, 2));
			u_all->children.push_back(make_values_n(111, 2));
			const auto ba = yaap::DeriveCardinalityBounds(u_all.get());
			assert(ba.min_rows == 4 && ba.has_upper_bound && ba.max_rows == 4);

			auto u_dist = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{112}, yaap::SetOperationType::UNION, /*all=*/false);
			u_dist->children.push_back(make_values_n(113, 2));
			u_dist->children.push_back(make_values_n(114, 2));
			const auto bd = yaap::DeriveCardinalityBounds(u_dist.get());
			assert(bd.min_rows == 1 && bd.has_upper_bound && bd.max_rows == 4);

			auto lj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
			lj->children.push_back(make_values_n(115, 3));
			lj->children.push_back(make_values_n(116, 2));
			const auto blj = yaap::DeriveCardinalityBounds(lj.get());
			assert(blj.min_rows == 3 && blj.has_upper_bound && blj.max_rows == 6);

			auto mj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK);
			mj->children.push_back(make_values_n(117, 3));
			mj->children.push_back(make_values_n(118, 5));
			const auto bmj = yaap::DeriveCardinalityBounds(mj.get());
			assert(bmj.min_rows == 3 && bmj.has_upper_bound && bmj.max_rows == 3);
		}
	}

	/* 8. CardinalityEstimator CTE lexical scope isolation, min_delim_get_cardinality propagation,
	 *    and LOGICAL_SET_OPERATION saturating addition without size_t overflow */
	{
		auto make_vals = [](size_t tid, size_t nrows) {
			auto vals = std::make_unique<yaap::LogicalValues>(yaap::TableIndex{tid});
			vals->output_names = {"c0"};
			vals->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			vals->projected_columns = {yaap::ProjectionIndex{0}};
			for (size_t r = 0; r < nrows; ++r)
			{
				std::vector<std::unique_ptr<yaap::Expression>> row;
				row.push_back(std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(static_cast<int32_t>(r), std::to_string(r))));
				vals->rows.push_back(std::move(row));
			}
			return vals;
		};

		/* 8a. Shadowed inner CTE (same cte_index = 50) restores outer CTE (card = 5) on exit,
		 *     and out-of-scope sibling CTE ref (cte_index = 60) does NOT read leaked CTE card 9! */
		{
			auto outer_cte = std::make_unique<yaap::LogicalMaterializedCTE>(
				yaap::TableIndex{50}, "cte_shadow");
			outer_cte->output_bindings = {
				yaap::ColumnBinding{yaap::TableIndex{201}, yaap::ProjectionIndex{0}}};
			outer_cte->output_names = {"c0"};
			outer_cte->children.push_back(make_vals(201, 5));

			auto inner_cte = std::make_unique<yaap::LogicalMaterializedCTE>(
				yaap::TableIndex{50}, "cte_shadow_inner");
			inner_cte->output_bindings = {
				yaap::ColumnBinding{yaap::TableIndex{202}, yaap::ProjectionIndex{0}}};
			inner_cte->output_names = {"c0"};
			inner_cte->children.push_back(make_vals(202, 2));
			auto inner_ref = std::make_unique<yaap::LogicalCTERef>(
				yaap::TableIndex{203}, yaap::TableIndex{50}, "cte_shadow_inner");
			inner_ref->output_names = {"c0"};
			inner_ref->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			inner_cte->children.push_back(std::move(inner_ref));

			auto outer_ref_after = std::make_unique<yaap::LogicalCTERef>(
				yaap::TableIndex{204}, yaap::TableIndex{50}, "cte_shadow");
			outer_ref_after->output_names = {"c0"};
			outer_ref_after->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};

			auto cp_inside = std::make_unique<yaap::LogicalCrossProduct>();
			cp_inside->children.push_back(std::move(inner_cte));
			cp_inside->children.push_back(std::move(outer_ref_after));
			outer_cte->children.push_back(std::move(cp_inside));

			/* Sibling scope: left child defines CTE 60 (card = 9), right child has unbound CTERef(60) with preset card 3 */
			auto scoped_cte60 = std::make_unique<yaap::LogicalMaterializedCTE>(
				yaap::TableIndex{60}, "cte_scoped");
			scoped_cte60->output_bindings = {
				yaap::ColumnBinding{yaap::TableIndex{205}, yaap::ProjectionIndex{0}}};
			scoped_cte60->output_names = {"c0"};
			scoped_cte60->children.push_back(make_vals(205, 9));
			auto in_scope_ref60 = std::make_unique<yaap::LogicalCTERef>(
				yaap::TableIndex{206}, yaap::TableIndex{60}, "cte_scoped");
			scoped_cte60->children.push_back(std::move(in_scope_ref60));

			auto out_of_scope_ref60 = std::make_unique<yaap::LogicalCTERef>(
				yaap::TableIndex{207}, yaap::TableIndex{60}, "unrelated_ref");
			out_of_scope_ref60->estimated_cardinality = 3;

			auto sibling_cp = std::make_unique<yaap::LogicalCrossProduct>();
			sibling_cp->children.push_back(std::move(scoped_cte60));
			sibling_cp->children.push_back(std::move(out_of_scope_ref60));

			auto root_cp = std::make_unique<yaap::LogicalCrossProduct>();
			root_cp->children.push_back(std::move(outer_cte));
			root_cp->children.push_back(std::move(sibling_cp));

			yaap::CardinalityEstimator ce;
			std::unique_ptr<yaap::LogicalOperator> est = std::move(root_cp);
			ce.Estimate(*est);
			assert(est != nullptr);
			/* outer_cte consumer = inner_cte (2) * outer_ref_after (5, restored!) = 10 */
			assert(est->children[0]->estimated_cardinality == 10);
			/* sibling_cp = scoped_cte60 (9) * out_of_scope_ref60 (3, NOT leaked 9!) = 27 */
			assert(est->children[1]->estimated_cardinality == 27);
			assert(est->estimated_cardinality == 270);
		}

		/* 8b. min_delim_get_cardinality propagates through LogicalCTERef to cap grouped aggregate */
		{
			auto dg = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{210});
			dg->estimated_cardinality = 7;
			dg->correlated_columns = {
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}};
			dg->output_names = {"d0"};
			dg->output_types = {LogicalType::Integer()};

			auto big_v = make_vals(211, 50);
			auto cp = std::make_unique<yaap::LogicalCrossProduct>();
			cp->children.push_back(std::move(dg));
			cp->children.push_back(std::move(big_v));

			auto delim_cte = std::make_unique<yaap::LogicalMaterializedCTE>(
				yaap::TableIndex{70}, "cte_delim");
			delim_cte->output_bindings = {
				yaap::ColumnBinding{yaap::TableIndex{211}, yaap::ProjectionIndex{0}}};
			delim_cte->output_names = {"v0"};
			delim_cte->children.push_back(std::move(cp));

			auto cref = std::make_unique<yaap::LogicalCTERef>(
				yaap::TableIndex{212}, yaap::TableIndex{70}, "cte_delim");
			cref->output_names = {"v0"};
			cref->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};

			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{213}, yaap::TableIndex{214});
			agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{212}, yaap::ProjectionIndex{0}},
				"cte_delim", "v0", LogicalType::Integer()));
			agg->children.push_back(std::move(cref));
			delim_cte->children.push_back(std::move(agg));

			yaap::CardinalityEstimator ce;
			std::unique_ptr<yaap::LogicalOperator> est = std::move(delim_cte);
			ce.Estimate(*est);
			assert(est != nullptr);
			assert(est->estimated_cardinality <= 7);
		}

		/* 8c. LOGICAL_SET_OPERATION saturates addition at SIZE_MAX / 4 instead of wrapping */
		{
			constexpr size_t kCap = std::numeric_limits<size_t>::max() / 4;
			auto dg_l = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{220});
			dg_l->estimated_cardinality = kCap;
			auto dg_r = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{221});
			dg_r->estimated_cardinality = kCap;

			auto setop = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{222}, yaap::SetOperationType::UNION, /*all=*/true);
			setop->children.push_back(std::move(dg_l));
			setop->children.push_back(std::move(dg_r));

			yaap::CardinalityEstimator ce;
			std::unique_ptr<yaap::LogicalOperator> est = std::move(setop);
			ce.Estimate(*est);
			assert(est != nullptr);
			assert(est->estimated_cardinality == kCap);
		}

		/* 8d. RelationStatisticsHelper::Extract is self-contained on unseeded (estimated_cardinality == 0)
		 *     CrossProduct / ExpandRows / SetOperation trees, and PlannerNormalizer computes accurate
		 *     delim_get cardinality over an unseeded outer CrossProduct before decorrelation. */
		{
			auto make_leaf_get = [](size_t tidx, uint32_t relid, size_t card) {
				auto g = std::make_unique<yaap::LogicalGet>(
					yaap::TableIndex{tidx}, relid, "rel_" + std::to_string(tidx));
				g->SetBaseCardinality(card);
				g->output_names = {"k"};
				g->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
				g->projected_columns = {yaap::ProjectionIndex{0}};
				return g;
			};

			yaap::RelationStatisticsHelper helper;

			auto cp_unseeded = std::make_unique<yaap::LogicalCrossProduct>();
			/* Leave cp_unseeded->estimated_cardinality == 0 */
			cp_unseeded->children.push_back(make_leaf_get(301, 9301U, 40));
			cp_unseeded->children.push_back(make_leaf_get(302, 9302U, 25));
			assert(cp_unseeded->estimated_cardinality == 0);
			auto cp_stats = helper.Extract(*cp_unseeded);
			assert(cp_stats.cardinality == 1000);

			auto expand_unseeded = std::make_unique<yaap::LogicalExpandRows>();
			expand_unseeded->repeat_count =
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1));
			expand_unseeded->children.push_back(std::move(cp_unseeded));
			assert(expand_unseeded->estimated_cardinality == 0);
			assert(helper.Extract(*expand_unseeded).cardinality == 1000);

			auto setop_unseeded = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{303}, yaap::SetOperationType::UNION, /*all=*/true);
			setop_unseeded->output_names = {"k"};
			setop_unseeded->output_types = {LogicalType::Integer()};
			setop_unseeded->children.push_back(std::move(expand_unseeded));
			setop_unseeded->children.push_back(make_leaf_get(304, 9304U, 250));
			assert(setop_unseeded->estimated_cardinality == 0);
			assert(helper.Extract(*setop_unseeded).cardinality == 1250);

			/* Unseeded outer CrossProduct feeding a correlated scalar aggregate subquery:
			 * PlannerNormalizer must NOT collapse LogicalDelimGet::estimated_cardinality to 1. */
			auto outer_cp = std::make_unique<yaap::LogicalCrossProduct>();
			outer_cp->children.push_back(make_leaf_get(310, 9310U, 50));
			outer_cp->children.push_back(make_leaf_get(311, 9311U, 60));
			assert(outer_cp->estimated_cardinality == 0);

			auto inner_g = make_leaf_get(312, 9312U, 500);
			auto corr_flt = std::make_unique<yaap::LogicalFilter>();
			corr_flt->expressions.push_back(yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{312}, yaap::ProjectionIndex{0}},
					"rel_312", "k", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{310}, yaap::ProjectionIndex{0}},
					"rel_310", "k", LogicalType::Integer())));
			corr_flt->expressions.push_back(yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{312}, yaap::ProjectionIndex{0}},
					"rel_312", "k", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{311}, yaap::ProjectionIndex{0}},
					"rel_311", "k", LogicalType::Integer())));
			corr_flt->children.push_back(std::move(inner_g));

			const auto cnt_fn = AggregateRegistry::Instance().Resolve(
				"count", {}, true, LogicalType::Bigint());
			auto inner_agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{313}, yaap::TableIndex{314});
			inner_agg->aggregate_names = {"cnt"};
			inner_agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_fn, false, LogicalType::Bigint()));
			inner_agg->children.push_back(std::move(corr_flt));

			auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE, yaap::CorrelationMode::DEPENDENT);
			dep->correlated_columns = {
				yaap::ColumnBinding{yaap::TableIndex{310}, yaap::ProjectionIndex{0}},
				yaap::ColumnBinding{yaap::TableIndex{311}, yaap::ProjectionIndex{0}},
			};
			dep->children.push_back(std::move(outer_cp));
			dep->children.push_back(std::move(inner_agg));

			auto top_p = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{315});
			top_p->output_names = {"cnt"};
			top_p->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{314}, yaap::ProjectionIndex{0}},
				"agg", "cnt", LogicalType::Bigint()));
			top_p->children.push_back(std::move(dep));

			yaap::LogicalPlanner normalizer;
			auto norm = normalizer.Normalize(std::move(top_p));
			assert(norm != nullptr);

			size_t found_delim_card = 0;
			auto find_dg = [&](const auto &self, const yaap::LogicalOperator *op) -> void {
				if (!op)
					return;
				if (op->type == yaap::LogicalOperatorType::LOGICAL_DELIM_GET)
					found_delim_card = std::max(found_delim_card, op->estimated_cardinality);
				for (const auto &ch : op->children)
					self(self, ch.get());
			};
			find_dg(find_dg, norm.get());
			assert(found_delim_card == 3000);

			/* JoinOrderOptimizer unary recomputation preserves LOGICAL_LIMIT truncation. */
			auto lim_join = std::make_unique<yaap::LogicalCrossProduct>();
			lim_join->estimated_cardinality = 2000;
			lim_join->children.push_back(make_leaf_get(320, 9320U, 40));
			lim_join->children.push_back(make_leaf_get(321, 9321U, 50));
			auto lim_op = std::make_unique<yaap::LogicalLimit>();
			lim_op->limit_count =
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(7));
			lim_op->estimated_cardinality = 7;
			lim_op->children.push_back(std::move(lim_join));
			yaap::JoinOrderOptimizer joo;
			auto joo_out = joo.Optimize(std::move(lim_op));
			assert(joo_out != nullptr && joo_out->estimated_cardinality == 7);

			/* Promoted aggregate rewrite passes expose distinct first-class OptimizerPass IDs. */
			yaap::ScalarAggregateFusion saf;
			yaap::CorrelatedAggregateReuse car;
			yaap::SelfJoinAggregateRewrite sjar;
			yaap::CommonSubplanElimination cse;
			assert(saf.Pass() == yaap::OptimizerPass::SCALAR_AGGREGATE_FUSION);
			assert(car.Pass() == yaap::OptimizerPass::CORRELATED_AGGREGATE_REUSE);
			assert(sjar.Pass() == yaap::OptimizerPass::SELF_JOIN_AGGREGATE_REWRITE);
			assert(cse.Pass() == yaap::OptimizerPass::COMMON_SUBPLAN_ELIMINATION);

			/* Multi-pass CardinalityEstimator idempotency on LogicalGet with TABLESAMPLE + scan filters:
			 * repeated CardinalityEstimator runs (PlannerNormalizer + 4x LogicalOptimizer) must NOT
			 * compound sample_percent or filter selectivity multiple times. */
			auto sampled_g = make_leaf_get(330, 9330U, 10000);
			sampled_g->tablesample.method = yaap::TableSampleMethod::SYSTEM;
			sampled_g->tablesample.sample_percent = 10.0;
			sampled_g->filters.push_back(yaap::MakeBoundComparison(
				">",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{330}, yaap::ProjectionIndex{0}},
					"rel_330", "k", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5"))));
			yaap::CardinalityEstimator ce_idem;
			std::unique_ptr<yaap::LogicalOperator> idem_plan = std::move(sampled_g);
			ce_idem.Estimate(*idem_plan);
			const size_t first_pass_card = idem_plan->estimated_cardinality;
			assert(first_pass_card > 0 && first_pass_card < 1000);
			for (int pass = 0; pass < 4; ++pass)
			{
				ce_idem.Estimate(*idem_plan);
				assert(idem_plan->estimated_cardinality == first_pass_card);
			}

			/* Unseeded ROLLUP/GROUPING SETS MaterializedCTE -> SetOperation(UNION) -> Aggregate shape
			 * and LogicalOptimizer -> PhysicalPlanner end-to-end execution. */
			auto gset_src = make_leaf_get(340, 9340U, 400);
			auto gset_cte = std::make_unique<yaap::LogicalMaterializedCTE>(
				yaap::TableIndex{341}, "__yaap_gset_341");
			gset_cte->output_names = {"k"};
			gset_cte->output_bindings = {
				yaap::ColumnBinding{yaap::TableIndex{340}, yaap::ProjectionIndex{0}}};
			gset_cte->children.push_back(std::move(gset_src));

			auto cref1 = std::make_unique<yaap::LogicalCTERef>(
				yaap::TableIndex{342}, yaap::TableIndex{341}, "__yaap_gset_341");
			cref1->output_names = {"k"};
			cref1->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			auto agg_grouped = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{343}, yaap::TableIndex{344});
			agg_grouped->group_names = {"k"};
			agg_grouped->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{342}, yaap::ProjectionIndex{0}},
				"cte", "k", LogicalType::Integer()));
			agg_grouped->aggregate_names = {"cnt"};
			agg_grouped->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_fn, false, LogicalType::Bigint()));
			agg_grouped->children.push_back(std::move(cref1));
			auto p_b1 = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{345});
			p_b1->output_names = {"k", "cnt"};
			p_b1->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{343}, yaap::ProjectionIndex{0}},
				"grp", "k", LogicalType::Integer()));
			p_b1->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{344}, yaap::ProjectionIndex{0}},
				"agg", "cnt", LogicalType::Bigint()));
			p_b1->children.push_back(std::move(agg_grouped));

			auto cref2 = std::make_unique<yaap::LogicalCTERef>(
				yaap::TableIndex{346}, yaap::TableIndex{341}, "__yaap_gset_341");
			cref2->output_names = {"k"};
			cref2->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			auto agg_total = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{347}, yaap::TableIndex{348});
			agg_total->aggregate_names = {"cnt"};
			agg_total->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_fn, false, LogicalType::Bigint()));
			agg_total->children.push_back(std::move(cref2));
			auto p_b2 = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{349});
			p_b2->output_names = {"k", "cnt"};
			p_b2->expressions.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
			p_b2->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{348}, yaap::ProjectionIndex{0}},
				"agg", "cnt", LogicalType::Bigint()));
			p_b2->children.push_back(std::move(agg_total));

			auto gset_union = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{350}, yaap::SetOperationType::UNION, /*all=*/true);
			gset_union->output_names = {"k", "cnt"};
			gset_union->output_types = {LogicalType::Integer(), LogicalType::Bigint()};
			gset_union->children.push_back(std::move(p_b1));
			gset_union->children.push_back(std::move(p_b2));
			gset_cte->children.push_back(std::move(gset_union));

			yaap::LogicalOptimizer full_opt;
			auto opt_gset = normalizer.Normalize(std::move(gset_cte));
			opt_gset = full_opt.Optimize(std::move(opt_gset));
			assert(opt_gset != nullptr && opt_gset->estimated_cardinality == 401);
			yaap::PhysicalPlanner phys_planner;
			auto phys_gset = phys_planner.CreatePlan(std::move(opt_gset), nullptr);
			assert(phys_gset && !phys_gset.Empty());
		}
	}

	/* 9. Strict sublayer responsibility invariants:
	 *    - CardinalityEstimator is decoupled from OptimizerRule and exposes in-place Estimate();
	 *    - SemiJoinSimplification owns OptimizerPass::SEMI_JOIN_SIMPLIFICATION;
	 *    - FoldResidualInnerJoinFiltersInPlan folds Filter over CrossProduct / non-dependent InnerJoin;
	 *    - CleanupRedundantDelimJoins structurally prunes unexposed internal delim correlation equalities;
	 *    - PhysicalPlanGenerator::Plan synthesizes count_star_internal without mutating LogicalAggregate IR. */
	{
		static_assert(!std::is_base_of_v<yaap::OptimizerRule, yaap::CardinalityEstimator>,
					  "CardinalityEstimator belongs to statistics/ and must not inherit OptimizerRule");
		yaap::SemiJoinSimplification sjs_rule;
		assert(sjs_rule.Pass() == yaap::OptimizerPass::SEMI_JOIN_SIMPLIFICATION);

		auto make_scan = [](size_t tid, const char *name, size_t ncols) {
			auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, 9600u + tid, name);
			g->SetBaseCardinality(120);
			for (size_t c = 0; c < ncols; ++c)
			{
				g->output_names.push_back(std::string(name) + "_" + std::to_string(c));
				g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			}
			return g;
		};

		/* 9a. RemoveUnusedColumns populates LogicalGet::projected_columns when all_outputs_required. */
		auto bare_scan = make_scan(401, "all_req_tbl", 3);
		assert(bare_scan->projected_columns.empty());
		yaap::RemoveUnusedColumns ruc;
		std::unique_ptr<yaap::LogicalOperator> pruned_root = ruc.Optimize(std::move(bare_scan));
		assert(pruned_root != nullptr && pruned_root->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const yaap::LogicalGet *>(pruned_root.get())->projected_columns.size() == 3);

		/* 9b. FoldResidualInnerJoinFiltersInPlan folds Filter -> CrossProduct into ComparisonJoin(JOIN_INNER). */
		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->children.push_back(make_scan(402, "lhs_t", 1));
		cp->children.push_back(make_scan(403, "rhs_t", 1));
		auto flt_cp = std::make_unique<yaap::LogicalFilter>();
		flt_cp->estimated_cardinality = 42;
		flt_cp->expressions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{402}, yaap::ProjectionIndex{0}},
				"lhs_t", "lhs_t_0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{403}, yaap::ProjectionIndex{0}},
				"rhs_t", "rhs_t_0", LogicalType::Integer())));
		flt_cp->children.push_back(std::move(cp));
		std::unique_ptr<yaap::LogicalOperator> fold_plan = std::move(flt_cp);
		yaap::ResidualJoinFilterFolding rjff;
		fold_plan = rjff.Optimize(std::move(fold_plan));
		assert(fold_plan != nullptr && fold_plan->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *folded_ij = static_cast<const yaap::LogicalComparisonJoin *>(fold_plan.get());
		assert(folded_ij->join_type == yaap::JOIN_INNER && folded_ij->conditions.size() == 1);
		assert(folded_ij->estimated_cardinality == 42);

		/* 9c. CleanupRedundantDelimJoins structurally drops unexposed hidden=exposed_right equality
		 *     even when column names differ completely, while keeping outer=exposed_right equality. */
		auto outer_s = make_scan(410, "outer_d", 1);
		outer_s->projected_columns = {yaap::ProjectionIndex{0}};
		auto hidden_inner_s = make_scan(411, "hidden_i", 1);
		hidden_inner_s->projected_columns = {yaap::ProjectionIndex{0}};
		auto inner_agg = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{412}, yaap::TableIndex{413});
		inner_agg->group_names = {"completely_different_alias"};
		inner_agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{411}, yaap::ProjectionIndex{0}},
			"hidden_i", "hidden_i_0", LogicalType::Integer()));
		inner_agg->children.push_back(std::move(hidden_inner_s));

		auto delim_j = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT, yaap::CorrelationMode::DELIM);
		/* Valid outer = exposed_right condition */
		delim_j->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{410}, yaap::ProjectionIndex{0}},
				"outer_d", "outer_d_0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{412}, yaap::ProjectionIndex{0}},
				"grp", "completely_different_alias", LogicalType::Integer())));
		/* Redundant unexposed hidden_inner (411) = exposed_right (412) with distinct column names */
		delim_j->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{411}, yaap::ProjectionIndex{0}},
				"hidden_i", "alpha_name", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{412}, yaap::ProjectionIndex{0}},
				"grp", "omega_name", LogicalType::Integer())));
		delim_j->children.push_back(std::move(outer_s));
		delim_j->children.push_back(std::move(inner_agg));

		bool delim_cleaned = false;
		auto cleaned_plan = yaap::CleanupRedundantDelimJoins(std::move(delim_j), &delim_cleaned);
		assert(delim_cleaned && cleaned_plan != nullptr);
		assert(cleaned_plan->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *cleaned_cj = static_cast<const yaap::LogicalComparisonJoin *>(cleaned_plan.get());
		assert(cleaned_cj->conditions.size() == 1);

		/* 9d. PhysicalPlanGenerator::Plan consumes ownership of std::unique_ptr<LogicalOperator> by value
		 *     and still synthesizes COUNT(*) for an empty LogicalAggregate. */
		auto empty_agg_child = make_scan(420, "agg_in", 1);
		empty_agg_child->projected_columns = {yaap::ProjectionIndex{0}};
		auto empty_agg = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{421}, yaap::TableIndex{422});
		empty_agg->children.push_back(std::move(empty_agg_child));
		yaap::CardinalityEstimator ce_direct;
		ce_direct.Estimate(*empty_agg);
		assert(empty_agg->estimated_cardinality == 1);
		yaap::PhysicalPlanGenerator ppg;
		auto phys_empty_agg = ppg.Plan(std::move(empty_agg));
		assert(empty_agg == nullptr);
		assert(phys_empty_agg != nullptr && phys_empty_agg->type == yaap::PhysicalOperatorType::HASH_GROUP_BY);
		const auto *phys_ha = static_cast<const yaap::PhysicalHashAggregate *>(phys_empty_agg.get());
		assert(phys_ha->expressions.size() == 1 && phys_ha->aggregate_names.size() == 1);

		/* 9e. Static PartitionPruner runs inside LogicalOptimizer BEFORE CardinalityEstimator and JoinOrderOptimizer,
		 *     updating LogicalGet::partitions and base_cardinality so downstream costing sees surviving leaves only. */
		class MockPartitionPruner final : public yaap::PartitionPruner {
		public:
			mutable size_t calls = 0;
			std::vector<yaap::PartitionLeafSpec> PruneLogicalGet(const yaap::LogicalGet &get) const override
			{
				++calls;
				if (get.partitions.size() > 1 && !get.filters.empty())
				{
					return {get.partitions[0]};
				}
				return get.partitions;
			}
		};
		auto part_get = make_scan(430, "part_tbl", 2);
		part_get->is_partitioned = true;
		part_get->SetBaseCardinality(1000000);
		part_get->partitions = {
			yaap::PartitionLeafSpec{5001u, {1, 2}, 100u},
			yaap::PartitionLeafSpec{5002u, {1, 2}, 999900u},
		};
		auto part_flt = std::make_unique<yaap::LogicalFilter>();
		part_flt->expressions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{430}, yaap::ProjectionIndex{0}},
				"part_tbl", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
		part_flt->children.push_back(std::move(part_get));

		MockPartitionPruner mock_pruner;
		yaap::LogicalOptimizer part_opt(nullptr, &mock_pruner);
		auto part_out = part_opt.Optimize(std::move(part_flt));
		assert(mock_pruner.calls >= 1);
		assert(part_out != nullptr && part_out->type == yaap::LogicalOperatorType::LOGICAL_GET);
		const auto *pruned_get = static_cast<const yaap::LogicalGet *>(part_out.get());
		assert(pruned_get->partitions.size() == 1);
		assert(pruned_get->base_cardinality == 100);
		assert(pruned_get->estimated_cardinality <= 100);

		/* 9f. PhysicalPlanGenerator / NormalizePhysicalPlan prunes unreferenced scan columns cleanly
		 *     without fabricating passthrough columns in PhysicalProjection or re-inserting scan columns. */
		auto raw_scan = make_scan(440, "prune_src", 2);
		raw_scan->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};
		auto raw_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{441});
		raw_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{440}, yaap::ProjectionIndex{0}},
			"prune_src", "c0", LogicalType::Integer()));
		raw_proj->output_names = {"c0"};
		raw_proj->children.push_back(std::move(raw_scan));
		auto raw_top = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{442});
		raw_top->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{441}, yaap::ProjectionIndex{0}},
			"", "c0", LogicalType::Integer()));
		raw_top->output_names = {"c0"};
		raw_top->children.push_back(std::move(raw_proj));
		auto phys_pruned = ppg.Plan(std::move(raw_top));
		assert(phys_pruned != nullptr && phys_pruned->type == yaap::PhysicalOperatorType::PROJECTION);
		const auto *p_mid = static_cast<const yaap::PhysicalProjection *>(phys_pruned->children[0].get());
		const auto *p_scan = static_cast<const yaap::PhysicalTableScan *>(p_mid->children[0].get());
		assert(p_mid->select_list.size() == 1);
		assert(p_scan->projected_columns.size() == 1 && p_scan->projected_columns[0].index == 0);

		/* 9g. Host-neutral SelectOptimalTableAccessPath cost model & Bitmap AND/OR synthesis
		 *     with opaque IndexScanKeyBound::host_key_binding (zero PG catalog dependencies). */
		{
			struct MockOpaqueKeyTag {
				uint32_t tag = 0;
			};
			class MockAccessAdapter final : public yaap::AccessCatalogAdapter {
			public:
				const yaap::RelationAccessCatalogSnapshot *snap = nullptr;
				bool TryBindIndexKey(
					size_t cand_idx,
					size_t key_pos,
					const yaap::AccessAtomPredicate &atom,
					yaap::IndexScanKeyBound &out_bound) const override
				{
					if (snap == nullptr || cand_idx >= snap->candidates.size() ||
						key_pos >= snap->candidates[cand_idx].keys.size())
						return false;
					const auto &cand = snap->candidates[cand_idx];
					if (cand.keys[key_pos].table_col_idx != atom.table_col_idx)
						return false;
					if (atom.kind == yaap::AccessAtomPredicate::Kind::IS_NULL ||
						atom.kind == yaap::AccessAtomPredicate::Kind::IS_NOT_NULL)
					{
						if (!cand.supports_null_search)
							return false;
						out_bound = yaap::IndexScanKeyBound{};
						out_bound.kind = (atom.kind == yaap::AccessAtomPredicate::Kind::IS_NULL)
							? yaap::IndexKeyBoundKind::IS_NULL
							: yaap::IndexKeyBoundKind::IS_NOT_NULL;
						out_bound.index_attno = static_cast<uint16_t>(key_pos + 1);
						out_bound.table_col_idx = atom.table_col_idx;
						return true;
					}
					if (atom.kind == yaap::AccessAtomPredicate::Kind::IN_LIST &&
						!cand.supports_array_search)
						return false;
					out_bound = yaap::IndexScanKeyBound{};
					out_bound.kind = (atom.kind == yaap::AccessAtomPredicate::Kind::IN_LIST)
						? yaap::IndexKeyBoundKind::IN_LIST
						: yaap::IndexKeyBoundKind::SCALAR_CMP;
					out_bound.index_attno = static_cast<uint16_t>(key_pos + 1);
					out_bound.table_col_idx = atom.table_col_idx;
					out_bound.args = atom.args;
					out_bound.host_key_binding = std::make_shared<MockOpaqueKeyTag>(
						MockOpaqueKeyTag{static_cast<uint32_t>(1000u + cand_idx * 10u + key_pos)});
					return true;
				}
			};

			yaap::RelationAccessCatalogSnapshot snap{};
			snap.total_heap_pages = 50000.0;
			snap.total_heap_tuples = 5000000.0;
			snap.all_visible_fraction = 0.99;
			snap.default_collation_tag = 100u;
			snap.columns.resize(4);
			for (size_t c = 0; c < 4; ++c)
			{
				snap.columns[c].not_null = true;
				snap.columns[c].has_stats = true;
				snap.columns[c].null_fraction = 0.0;
				snap.columns[c].distinct_count = (c == 0) ? 5000000u : ((c == 3) ? 10000u : 50u);
				snap.columns[c].correlation = (c == 0) ? 0.95 : 0.0;
			}

			auto make_btree_cand = [](uint32_t id, const char *name, uint16_t col, bool unique) {
				yaap::CandidateIndexMeta m{};
				m.index_id = id;
				m.index_name = name;
				m.is_unique = unique;
				m.can_order = true;
				m.can_backward = true;
				m.can_parallel = true;
				m.has_tuple_scan = true;
				m.has_bitmap_scan = true;
				m.supports_array_search = true;
				m.supports_null_search = true;
				m.index_pages = 4000u;
				m.keys.push_back(yaap::CandidateIndexKeyMeta{col, 0u, false, false});
				m.all_attrs.push_back(yaap::CandidateIndexAttrMeta{col, true});
				return m;
			};
			snap.candidates.push_back(make_btree_cand(7001u, "idx_pk_c0", 0, true));
			snap.candidates.push_back(make_btree_cand(7002u, "idx_c1", 1, false));
			snap.candidates.push_back(make_btree_cand(7003u, "idx_c2", 2, false));
			snap.candidates.push_back(make_btree_cand(7004u, "idx_c3", 3, false));

			MockAccessAdapter adapter;
			adapter.snap = &snap;

			std::vector<yaap::ColumnTypeInfo> col_types{
				yaap::ColumnTypeInfo{LogicalType::Integer()},
				yaap::ColumnTypeInfo{LogicalType::Integer()},
				yaap::ColumnTypeInfo{LogicalType::Integer()},
				yaap::ColumnTypeInfo{LogicalType::Integer()},
			};

			/* Case A: Selective point lookup projecting only c0 chooses INDEX_ONLY_SCAN with opaque key handle */
			{
				auto eq_c0 = yaap::MakeBoundComparison(
					"=",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
						"t", "c0", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(42, "42")));
				std::vector<yaap::ProjectionIndex> proj_c0{yaap::ProjectionIndex{0}};
				std::vector<yaap::Expression *> flts{eq_c0.get()};
				yaap::TableAccessPathRequest req{};
				req.relid = 9900u;
				req.table_index = yaap::TableIndex{1};
				req.column_types = &col_types;
				req.projected_columns = &proj_c0;
				req.filters = &flts;
				req.estimated_output_rows = 1;

				yaap::TableAccessPath chosen{};
				assert(yaap::SelectOptimalTableAccessPath(req, snap, adapter, chosen));
				assert(chosen.method == yaap::TableAccessMethod::INDEX_ONLY_SCAN);
				assert(chosen.index_id == 7001u);
				assert(chosen.index_keys.size() == 1);
				assert(chosen.index_keys[0].host_key_binding != nullptr);
				assert(static_cast<const MockOpaqueKeyTag *>(
					chosen.index_keys[0].host_key_binding.get())->tag == 1000u);
			}

			/* Case B: Unfiltered ORDER BY c0 DESC LIMIT 10 projecting all columns chooses order-preserving BACKWARD INDEX_SCAN */
			{
				std::vector<yaap::ProjectionIndex> proj_all{
					yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}, yaap::ProjectionIndex{2}};
				yaap::IndexOrderRequirement ord_req{};
				ord_req.has_limit = true;
				ord_req.limit_rows = 10;
				ord_req.keys.push_back(yaap::IndexOrderRequirement::OrderKey{
					yaap::ProjectionIndex{0}, /*ascending=*/false, /*nulls_first=*/true, 0u});
				yaap::TableAccessPathRequest req{};
				req.relid = 9900u;
				req.table_index = yaap::TableIndex{1};
				req.column_types = &col_types;
				req.projected_columns = &proj_all;
				req.order_req = &ord_req;
				req.estimated_output_rows = 10;

				yaap::TableAccessPath chosen{};
				assert(yaap::SelectOptimalTableAccessPath(req, snap, adapter, chosen));
				assert(chosen.method == yaap::TableAccessMethod::INDEX_SCAN);
				assert(chosen.preserves_order);
				assert(chosen.direction == yaap::IndexScanDirection::BACKWARD);
				assert(chosen.index_id == 7001u);
			}

			/* Case C: Multi-column selective conjunction (c1 = 7 AND c2 = 9) synthesizes BITMAP_AND */
			{
				auto eq_c1 = yaap::MakeBoundComparison(
					"=",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
						"t", "c1", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")));
				auto eq_c2 = yaap::MakeBoundComparison(
					"=",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}},
						"t", "c2", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(9, "9")));
				std::vector<yaap::ProjectionIndex> proj_all{
					yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}, yaap::ProjectionIndex{2}};
				std::vector<yaap::Expression *> flts{eq_c1.get(), eq_c2.get()};
				yaap::TableAccessPathRequest req{};
				req.relid = 9900u;
				req.table_index = yaap::TableIndex{1};
				req.column_types = &col_types;
				req.projected_columns = &proj_all;
				req.filters = &flts;
				req.estimated_output_rows = 2000;

				yaap::TableAccessPath chosen{};
				assert(yaap::SelectOptimalTableAccessPath(req, snap, adapter, chosen));
				assert(chosen.method == yaap::TableAccessMethod::BITMAP_HEAP_SCAN);
				assert(chosen.bitmap_root < chosen.bitmap_nodes.size());
				assert(chosen.bitmap_nodes[chosen.bitmap_root].kind == yaap::BitmapNodeKind::BITMAP_AND);
				assert(chosen.bitmap_nodes[chosen.bitmap_root].children.size() == 2);
				assert(chosen.residual_filters.empty());
			}

			/* Case D: Selective cross-column disjunction (c0 = 10 OR c3 = 7) synthesizes BITMAP_OR,
			 *         while unselective disjunction touching >55% of heap pages (c0 = 10 OR c1 = 7) rejects bitmap */
			{
				std::vector<yaap::ProjectionIndex> proj_all{
					yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1},
					yaap::ProjectionIndex{2}, yaap::ProjectionIndex{3}};

				auto unsel_or = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
				unsel_or->children.push_back(yaap::MakeBoundComparison(
					"=",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
						"t", "c0", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10"))));
				unsel_or->children.push_back(yaap::MakeBoundComparison(
					"=",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
						"t", "c1", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7"))));
				std::vector<yaap::Expression *> unsel_flts{unsel_or.get()};
				yaap::TableAccessPathRequest unsel_req{};
				unsel_req.relid = 9900u;
				unsel_req.table_index = yaap::TableIndex{1};
				unsel_req.column_types = &col_types;
				unsel_req.projected_columns = &proj_all;
				unsel_req.filters = &unsel_flts;
				unsel_req.estimated_output_rows = 100001;
				yaap::TableAccessPath unsel_chosen{};
				assert(!yaap::SelectOptimalTableAccessPath(unsel_req, snap, adapter, unsel_chosen));

				auto or_conj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
				or_conj->children.push_back(yaap::MakeBoundComparison(
					"=",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
						"t", "c0", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10"))));
				or_conj->children.push_back(yaap::MakeBoundComparison(
					"=",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{3}},
						"t", "c3", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7"))));
				std::vector<yaap::Expression *> flts{or_conj.get()};
				yaap::TableAccessPathRequest req{};
				req.relid = 9900u;
				req.table_index = yaap::TableIndex{1};
				req.column_types = &col_types;
				req.projected_columns = &proj_all;
				req.filters = &flts;
				req.estimated_output_rows = 501;

				yaap::TableAccessPath chosen{};
				assert(yaap::SelectOptimalTableAccessPath(req, snap, adapter, chosen));
				assert(chosen.method == yaap::TableAccessMethod::BITMAP_HEAP_SCAN);
				assert(chosen.bitmap_root < chosen.bitmap_nodes.size());
				assert(chosen.bitmap_nodes[chosen.bitmap_root].kind == yaap::BitmapNodeKind::BITMAP_OR);
				assert(chosen.bitmap_nodes[chosen.bitmap_root].children.size() == 2);
				assert(chosen.residual_filters.empty());
			}
		}
	}
}

static void
TestSqlsmithRun49517828515Remediation()
{
	auto make_int_get = [](size_t tid, const char *name, size_t ncols = 1) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tid}, static_cast<unsigned int>(9800u + tid), name);
		g->estimated_cardinality = 64;
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{c});
		}
		return g;
	};
	const auto &freg = FunctionRegistry::Instance();

	/* 1. runtime_derived NULL (from CASE WHEN col = 1 THEN NULL ELSE NULL) and
	 *    kFuncEnvDepNullIfEq must NOT strict-NULL-fold away a throwing sibling argument,
	 *    while still folding when all sibling arguments are guaranteed non-throwing. */
	{
		BoundFunction throw_strict_fn;
		throw_strict_fn.provider = FunctionProviderKind::HOST_ADAPTER;
		throw_strict_fn.host_payload = {1};
		throw_strict_fn.signature.name = "throwing_range_op";
		throw_strict_fn.signature.arg_types = {LogicalType::Integer(), LogicalType::Integer()};
		throw_strict_fn.signature.return_type = LogicalType::Boolean();
		throw_strict_fn.properties.deterministic = true;
		throw_strict_fn.properties.default_null_behavior = true;

		BoundFunction arg_throw_fn = throw_strict_fn;
		arg_throw_fn.signature.name = "bad_range_parse";
		arg_throw_fn.signature.arg_types = {LogicalType::Integer()};
		arg_throw_fn.signature.return_type = LogicalType::Integer();

		auto throwing_lhs = std::make_unique<yaap::BoundFunctionExpression>("bad_range_parse");
		throwing_lhs->return_type = LogicalType::Integer();
		throwing_lhs->bound_fn = arg_throw_fn;
		throwing_lhs->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"t", "c0", LogicalType::Integer()));

		auto case_null = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Integer());
		auto cmp = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"t", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		cmp->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
		case_null->case_checks.push_back(yaap::CaseCheck{
			std::move(cmp),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
		case_null->else_expr =
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()));

		auto outer_call = std::make_unique<yaap::BoundFunctionExpression>("throwing_range_op");
		outer_call->return_type = LogicalType::Boolean();
		outer_call->bound_fn = throw_strict_fn;
		outer_call->children.push_back(std::move(throwing_lhs));
		outer_call->children.push_back(std::move(case_null));

		std::unique_ptr<yaap::Expression> e = std::move(outer_call);
		yaap::FoldConstantNullExpr(e, /*in_filter_truth_context=*/false);
		/* RHS CASE folded to NULL, and outer_call must NOT erase throwing_lhs. */
		assert(e != nullptr && e->type == yaap::ExpressionType::BOUND_FUNCTION);
		const auto *kept_fn = static_cast<const yaap::BoundFunctionExpression *>(e.get());
		assert(kept_fn->children.size() == 2);
		assert(kept_fn->children[1]->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(kept_fn->children[1].get())->IsNull());

		/* NULLIF equality (kFuncEnvDepNullIfEq) with plan-time NULL LHS and throwing RHS
		 * must also preserve the throwing RHS. */
		BoundFunction nullif_eq_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
		nullif_eq_fn.properties.env_deps |= yaap::core::kFuncEnvDepNullIfEq;
		auto throwing_rhs = std::make_unique<yaap::BoundFunctionExpression>("bad_range_parse");
		throwing_rhs->return_type = LogicalType::Integer();
		throwing_rhs->bound_fn = arg_throw_fn;
		throwing_rhs->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"t", "c0", LogicalType::Integer()));
		auto nullif_eq = std::make_unique<yaap::BoundFunctionExpression>("=", nullif_eq_fn, LogicalType::Boolean());
		nullif_eq->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		nullif_eq->children.push_back(std::move(throwing_rhs));
		std::unique_ptr<yaap::Expression> ne_expr = std::move(nullif_eq);
		yaap::FoldConstantNullExpr(ne_expr, /*in_filter_truth_context=*/true);
		assert(ne_expr != nullptr && ne_expr->type == yaap::ExpressionType::BOUND_FUNCTION);
	}

	/* 3. RemoveUnusedColumns must preserve unreferenced JOIN_SINGLE when RHS is not
	 *    provably <= 1 row (could raise SQLSTATE 21000), while pruning safe LIMIT 1 JOIN_SINGLE. */
	{
		auto left_multi = make_int_get(1, "outer_src", 1);
		auto right_multi = make_int_get(2, "multi_row_subq", 1);
		auto sj_multi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj_multi->children.push_back(std::move(left_multi));
		sj_multi->children.push_back(std::move(right_multi));
		auto proj_multi = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		proj_multi->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"outer_src", "outer_src_c0", LogicalType::Integer()));
		proj_multi->output_names = {"c0"};
		proj_multi->children.push_back(std::move(sj_multi));

		yaap::RemoveUnusedColumns ruc;
		auto kept_plan = ruc.Optimize(std::move(proj_multi));
		assert(kept_plan != nullptr && kept_plan->children.size() == 1);
		assert(kept_plan->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);

		auto left_one = make_int_get(10, "outer_src2", 1);
		auto right_one = make_int_get(11, "one_row_subq", 1);
		auto lim_one = std::make_unique<yaap::LogicalLimit>();
		lim_one->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
		lim_one->children.push_back(std::move(right_one));
		auto sj_one = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj_one->children.push_back(std::move(left_one));
		sj_one->children.push_back(std::move(lim_one));
		auto proj_one = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{12});
		proj_one->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
			"outer_src2", "outer_src2_c0", LogicalType::Integer()));
		proj_one->output_names = {"c0"};
		proj_one->children.push_back(std::move(sj_one));

		auto pruned_plan = ruc.Optimize(std::move(proj_one));
		assert(pruned_plan != nullptr && pruned_plan->children.size() == 1);
		assert(pruned_plan->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
	}

	/* 4. Self-comparison contradiction (c0 < c0) and pull-up-empty base vs dummy-rooted gate. */
	{
		auto g = make_int_get(1, "self_cmp_tbl", 1);
		auto self_lt = yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"self_cmp_tbl", "self_cmp_tbl_c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"self_cmp_tbl", "self_cmp_tbl_c0", LogicalType::Integer()));
		self_lt->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "<",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(std::move(self_lt));
		flt->children.push_back(std::move(g));

		yaap::FilterPushdown fp;
		yaap::EmptyResultPullup erp;
		auto out = erp.Optimize(fp.Optimize(std::move(flt)));
		assert(out != nullptr && out->estimated_cardinality == 0);
	}

	/* 5. Review hardening:
	 *    - Self-comparison with mismatched return_type (non-ExactEquals) is NOT folded to false. */
	{
		auto g = make_int_get(1, "self_mismatch_tbl", 1);
		LogicalType alt_lt = LogicalType::Varchar(100, kCapPassThroughSafe);
		LogicalType c_lt = LogicalType::Varchar(0, LogicalType::kFullCaps);
		auto mismatch_lt = yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"self_mismatch_tbl", "c0", alt_lt),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"self_mismatch_tbl", "c0", c_lt));
		mismatch_lt->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpStrOrder, "<", {alt_lt, c_lt}, LogicalType::Boolean());
		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->estimated_cardinality = 64;
		flt->expressions.push_back(std::move(mismatch_lt));
		flt->children.push_back(std::move(g));

		yaap::FilterPushdown fp;
		yaap::EmptyResultPullup erp;
		auto out = erp.Optimize(fp.Optimize(std::move(flt)));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		assert(out->estimated_cardinality == 64);
		const auto *mismatch_flt = static_cast<const yaap::LogicalFilter *>(out.get());
		assert(mismatch_flt->expressions.size() == 1 &&
			   mismatch_flt->expressions[0]->type == yaap::ExpressionType::BOUND_FUNCTION);
		assert(static_cast<const yaap::LogicalGet *>(mismatch_flt->children[0].get())->filters.empty());
	}
}

static void
TestSqlsmithRun49589314924Remediation()
{
	const auto &freg = FunctionRegistry::Instance();

	/* 1. CASE WHEN <non-const> THEN NULL ELSE NULL END folds to runtime_derived NULL
	 *    so an outer strict comparison does NOT erase a throwing sibling (#86, #94). */
	{
		auto case_null = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Integer());
		case_null->case_checks.push_back(yaap::CaseCheck{
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"t", "b", LogicalType::Boolean()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
		case_null->else_expr =
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()));

		auto div_zero = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_zero->return_type = LogicalType::Integer();
		div_zero->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		div_zero->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));

		std::unique_ptr<yaap::Expression> cmp =
			yaap::MakeBoundComparison("<=", std::move(div_zero), std::move(case_null));
		yaap::FoldConstantNullExpr(cmp, /*in_filter_truth_context=*/true);
		assert(cmp != nullptr && cmp->type == yaap::ExpressionType::BOUND_FUNCTION);
		const auto *cmp_fn = static_cast<const yaap::BoundFunctionExpression *>(cmp.get());
		assert(cmp_fn->children.size() == 2);
		assert(cmp_fn->children[1]->type == yaap::ExpressionType::BOUND_CONSTANT);
		const auto *rhs_const = static_cast<const yaap::BoundConstantExpression *>(cmp_fn->children[1].get());
		assert(rhs_const->IsNull());
	}

	/* 2. Native self-inequality (c0 < c0) folds to Boolean(false) in filter truth context
	 *    ONLY when return types ExactEquals (preserving distinct collations), and drives
	 *    LogicalGet estimated_cardinality to 0 even under catalog stats (#85 + Review P2-4). */
	{
		struct Catalog60Stats final : yaap::StatsProvider {
			bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
			{
				out.cardinality = 60;
				for (size_t i = 0; i < get.output_names.size(); ++i)
				{
					yaap::ColumnStats cs{};
					cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
					cs.base_cardinality = 60;
					cs.base_table_index = get.table_index.index;
					cs.SetHasCatalogStats();
					cs.distinct.distinct_count = 60;
					cs.base_distinct_count = 60;
					cs.table_name = get.table_name;
					cs.column_name = get.output_names[i];
					out.column_stats[i] = cs;
				}
				return true;
			}
			double EstimateComparisonSelectivity(
				const yaap::ColumnStats &, const yaap::BoundConstantExpression *, const std::string &) const override
			{
				return 0.2;
			}
			double EstimateCombinedSelectivity(
				const yaap::ColumnStats &, const std::vector<yaap::ColumnFilterConstraint> &) const override
			{
				return -1.0;
			}
		};

		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9901u, "wide_t");
		g->output_names = {"c22"};
		g->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		g->projected_columns = {yaap::ProjectionIndex{0}};

		auto self_lt = yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"wide_t", "c22", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"wide_t", "c22", LogicalType::Integer()));
		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(std::move(self_lt));
		flt->children.push_back(std::move(g));

		Catalog60Stats stats;
		yaap::LogicalOptimizer opt(&stats);
		auto out = opt.Optimize(std::move(flt));
		assert(out != nullptr);
		assert(out->estimated_cardinality == 0);

		/* Distinct collation tags on the same column binding must NOT self-fold. */
		LogicalType coll_a = LogicalType::Varchar();
		coll_a.collation_tag = 100u;
		LogicalType coll_b = LogicalType::Varchar();
		coll_b.collation_tag = 200u;
		std::unique_ptr<yaap::Expression> cross_coll = yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"t", "s", coll_a),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"t", "s", coll_b));
		yaap::FoldConstantNullExpr(cross_coll, /*in_filter_truth_context=*/true);
		assert(cross_coll != nullptr && cross_coll->type == yaap::ExpressionType::BOUND_FUNCTION);
	}

	/* 3. FilterPushdown over JOIN_SINGLE with a non-throwing guard above JOIN_SINGLE
	 *    must NOT push a throwing base-table filter below JOIN_SINGLE ahead of the guard
	 *    (882b36e90e7d). */
	{
		auto base_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9902u, "region");
		base_get->estimated_cardinality = 5;
		base_get->output_names = {"r_key"};
		base_get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base_get->projected_columns = {yaap::ProjectionIndex{0}};

		auto dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{2});
		dummy->estimated_cardinality = 1;
		auto sq_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		sq_proj->estimated_cardinality = 1;
		sq_proj->output_names = {"bit_xor"};
		sq_proj->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(99, "99")));
		sq_proj->children.push_back(std::move(dummy));

		auto single = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		single->estimated_cardinality = 5;
		single->children.push_back(std::move(base_get));
		single->children.push_back(std::move(sq_proj));

		auto safe_guard = yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"sq", "bit_xor", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"region", "r_key", LogicalType::Integer()));

		auto div_throw = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_throw->return_type = LogicalType::Integer();
		div_throw->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_throw->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		div_throw->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"region", "r_key", LogicalType::Integer()));
		auto throwing_left = yaap::MakeBoundComparison(
			">", std::move(div_throw),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));

		auto top_flt = std::make_unique<yaap::LogicalFilter>();
		top_flt->expressions.push_back(std::move(safe_guard));
		top_flt->expressions.push_back(std::move(throwing_left));
		top_flt->children.push_back(std::move(single));

		yaap::FilterPushdown fp;
		yaap::PredicateOrdering po;
		auto out = po.Optimize(fp.Optimize(std::move(top_flt)));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		const auto *kept_flt = static_cast<const yaap::LogicalFilter *>(out.get());
		assert(kept_flt->expressions.size() == 2);
		assert(yaap::core::IsGuaranteedNonThrowingExpr(kept_flt->expressions[0].get(), false, false));
	}

	/* 4. Run 49773216798 remediations:
	 *    (a) Multi-throwing-step ExprExecutor row-order error parity (7e938347e737):
	 *        row 0's later-step overflow must beat row 1's earlier-step div-by-zero;
	 *    (b) DecorrelateDependentJoin flattens LATERAL (... INNER JOIN ... LIMIT 96)
	 *        with outer-only filter without falling back to LOGICAL_WINDOW (#97);
	 *    (c) FilterPushdown over JOIN_SINGLE keeps throwing left_filter behind a
	 *        throwing keep_filter guard (9a2b0808f49f / 0b7869327ab1);
	 *    (d) FilterPushdown reduces JOIN_LEFT to JOIN_INNER when top-level WHERE
	 *        rejects NULL-extended RHS rows (dfbd01268273);
	 *    (e) ConstantNullFolding defers self-comparison (col < col) folding so
	 *        FilterPushdown extracts pulled-up JOIN_SINGLE-only throwing predicates
	 *        into a 1-row dummy gate (#100, 49120f7dd418). */
	{
		DataChunk<kDefaultChunkCapacity> chunk;
		chunk.count = 2;
		auto *c0 = chunk.col(0).EnsureWritableFlat<int32_t>(0, true);
		auto *c1 = chunk.col(1).EnsureWritableFlat<int32_t>(0, true);
		c0[0] = 10;
		c1[0] = std::numeric_limits<int32_t>::min();
		c0[1] = 0;
		c1[1] = 5;

		ExprProgram two_throw;
		const uint16_t fn_div = two_throw.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
		const uint16_t fn_neg = two_throw.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kNegI32Checked, "neg",
			{LogicalType::Integer()}, LogicalType::Integer()));

		SerializedExprStep s_div{};
		s_div.kind = StepKind::CALL_SCALAR;
		s_div.func_binding_idx = fn_div;
		s_div.out = MakeStepOperand(2, LogicalType::Integer());
		std::vector<StepOperand> a_div{
			MakeStepOperand(0, LogicalType::Integer()),
			MakeStepOperand(0, LogicalType::Integer())};
		two_throw.AppendStep(s_div, &a_div);

		SerializedExprStep s_neg{};
		s_neg.kind = StepKind::CALL_SCALAR;
		s_neg.func_binding_idx = fn_neg;
		s_neg.out = MakeStepOperand(3, LogicalType::Integer());
		std::vector<StepOperand> a_neg{MakeStepOperand(1, LogicalType::Integer())};
		two_throw.AppendStep(s_neg, &a_neg);

		two_throw.exprs.push_back(BoundExprDesc{0, 2, 3, 0, 0});
		two_throw.ResolveBindings();

		ExprScratchBank scratch;
		EvalBatchArena arena(chunk, &scratch);
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		bool caught_arith_error = false;
		try {
			ExprExecutor::Execute(ctx, batch, two_throw);
		} catch (const CoreEvalError &e) {
			assert(e.code() == CoreErrorCode::DIVISION_BY_ZERO ||
				   e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE);
			caught_arith_error = true;
		}
		assert(caught_arith_error);
	}

	{
		auto outer_g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9910u, "outer_t");
		outer_g->estimated_cardinality = 50;
		outer_g->output_names = {"o_key"};
		outer_g->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		outer_g->projected_columns = {yaap::ProjectionIndex{0}};

		auto inner_a = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{2}, 9911u, "orders");
		inner_a->estimated_cardinality = 2000;
		inner_a->output_names = {"a_key"};
		inner_a->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		inner_a->projected_columns = {yaap::ProjectionIndex{0}};

		auto inner_b = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{3}, 9912u, "lineitem");
		inner_b->estimated_cardinality = 8000;
		inner_b->output_names = {"b_key"};
		inner_b->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		inner_b->projected_columns = {yaap::ProjectionIndex{0}};

		auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij->estimated_cardinality = 8000;
		ij->children.push_back(std::move(inner_a));
		ij->children.push_back(std::move(inner_b));

		auto outer_only_flt = std::make_unique<yaap::LogicalFilter>();
		outer_only_flt->estimated_cardinality = 8000;
		outer_only_flt->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"outer_t", "o_key", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));
		outer_only_flt->children.push_back(std::move(ij));

		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{4});
		inner_proj->estimated_cardinality = 8000;
		inner_proj->output_names = {"o_key", "a_key", "b_key"};
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"outer_t", "o_key", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"orders", "a_key", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"lineitem", "b_key", LogicalType::Integer()));
		inner_proj->children.push_back(std::move(outer_only_flt));

		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->estimated_cardinality = 96;
		lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(96, "96"));
		lim->children.push_back(std::move(inner_proj));

		auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DEPENDENT);
		dep->correlated_columns.push_back(yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}});
		dep->children.push_back(std::move(outer_g));
		dep->children.push_back(std::move(lim));

		bool changed = false;
		yaap::DecorrelateDependentJoin dec;
		auto out = dec.Optimize(std::move(dep), &changed);
		assert(changed && out != nullptr);

		bool saw_window = false;
		bool saw_limit = false;
		std::vector<const yaap::LogicalOperator *> stack{out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
				saw_window = true;
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_LIMIT)
				saw_limit = true;
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!saw_window && saw_limit);
	}

	{
		auto base_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9913u, "region");
		base_get->estimated_cardinality = 5;
		base_get->output_names = {"r_key"};
		base_get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base_get->projected_columns = {yaap::ProjectionIndex{0}};

		auto dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{2});
		dummy->estimated_cardinality = 1;
		auto sq_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		sq_proj->estimated_cardinality = 1;
		sq_proj->output_names = {"sq_val"};
		sq_proj->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10")));
		sq_proj->children.push_back(std::move(dummy));

		auto single = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		single->estimated_cardinality = 5;
		single->children.push_back(std::move(base_get));
		single->children.push_back(std::move(sq_proj));

		auto guard_div = std::make_unique<yaap::BoundFunctionExpression>("/");
		guard_div->return_type = LogicalType::Integer();
		guard_div->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		guard_div->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"sq", "sq_val", LogicalType::Integer()));
		guard_div->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		auto throwing_guard = yaap::MakeBoundComparison(
			"<", std::move(guard_div),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"region", "r_key", LogicalType::Integer()));

		auto left_div = std::make_unique<yaap::BoundFunctionExpression>("/");
		left_div->return_type = LogicalType::Integer();
		left_div->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		left_div->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		left_div->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"region", "r_key", LogicalType::Integer()));
		auto throwing_left = yaap::MakeBoundComparison(
			">", std::move(left_div),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));

		auto top_flt = std::make_unique<yaap::LogicalFilter>();
		top_flt->expressions.push_back(std::move(throwing_guard));
		top_flt->expressions.push_back(std::move(throwing_left));
		top_flt->children.push_back(std::move(single));

		yaap::FilterPushdown fp;
		auto out = fp.Optimize(std::move(top_flt));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		const auto *kept_flt = static_cast<const yaap::LogicalFilter *>(out.get());
		assert(kept_flt->expressions.size() == 2);
	}

	{
		auto l_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9914u, "l_tab");
		l_get->estimated_cardinality = 10;
		l_get->output_names = {"k"};
		l_get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		l_get->projected_columns = {yaap::ProjectionIndex{0}};

		auto r_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{2}, 9915u, "r_tab");
		r_get->estimated_cardinality = 10;
		r_get->output_names = {"v"};
		r_get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		r_get->projected_columns = {yaap::ProjectionIndex{0}};

		auto lj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
		lj->estimated_cardinality = 10;
		lj->children.push_back(std::move(l_get));
		lj->children.push_back(std::move(r_get));

		auto strict_rhs_flt = std::make_unique<yaap::LogicalFilter>();
		strict_rhs_flt->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"r_tab", "v", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));
		strict_rhs_flt->children.push_back(std::move(lj));

		yaap::OuterJoinSimplification ojs;
		yaap::FilterPushdown fp;
		auto out = fp.Optimize(ojs.Optimize(std::move(strict_rhs_flt)));
		assert(out != nullptr);
		bool saw_left_join = false;
		std::vector<const yaap::LogicalOperator *> stack{out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
			{
				const auto *cj = static_cast<const yaap::LogicalComparisonJoin *>(cur);
				if (cj->join_type == yaap::JOIN_LEFT)
					saw_left_join = true;
			}
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!saw_left_join);

		std::unique_ptr<yaap::Expression> self_cmp = yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"l_tab", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"l_tab", "k", LogicalType::Integer()));
		yaap::FoldConstantNullExpr(self_cmp, /*in_filter_truth_context=*/true);
		assert(self_cmp != nullptr && self_cmp->type == yaap::ExpressionType::BOUND_FUNCTION);
	}

	/* 5. Review regressions:
	 *    (a) Star-join flattening in JoinOrderOptimizer eliminates intermediate
	 *        LOGICAL_CROSS_PRODUCT even when one dimension has a throwing filter;
	 *    (b) Disconnected LOGICAL_CROSS_PRODUCT picks the smaller-cardinality
	 *        component first even when it contains a throwing filter (no PG
	 *        NestedLoop error-order veto, matching DuckDB per Invariant #8). */
	{
		auto d1 = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9916u, "dim_throw");
		d1->estimated_cardinality = 20;
		d1->output_names = {"k1"};
		d1->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		d1->projected_columns = {yaap::ProjectionIndex{0}};
		auto d1_div = std::make_unique<yaap::BoundFunctionExpression>("/");
		d1_div->return_type = LogicalType::Integer();
		d1_div->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		d1_div->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(100, "100")));
		d1_div->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"dim_throw", "k1", LogicalType::Integer()));
		d1->filters.push_back(yaap::MakeBoundComparison(
			">", std::move(d1_div),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));

		auto d2 = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{2}, 9917u, "dim_safe");
		d2->estimated_cardinality = 30;
		d2->output_names = {"k2"};
		d2->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		d2->projected_columns = {yaap::ProjectionIndex{0}};

		auto fact = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{3}, 9918u, "fact");
		fact->estimated_cardinality = 5000;
		fact->output_names = {"fk1", "fk2"};
		fact->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()}};
		fact->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto dim_cp = std::make_unique<yaap::LogicalCrossProduct>();
		dim_cp->estimated_cardinality = 600;
		dim_cp->children.push_back(std::move(d1));
		dim_cp->children.push_back(std::move(d2));

		auto star_ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		star_ij->estimated_cardinality = 1000;
		star_ij->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"fact", "fk1", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"dim_throw", "k1", LogicalType::Integer())));
		star_ij->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{1}},
				"fact", "fk2", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"dim_safe", "k2", LogicalType::Integer())));
		star_ij->children.push_back(std::move(dim_cp));
		star_ij->children.push_back(std::move(fact));

		yaap::JoinOrderOptimizer joo(nullptr);
		auto star_out = joo.Optimize(std::move(star_ij));
		assert(star_out != nullptr);
		bool saw_star_cp = false;
		std::vector<const yaap::LogicalOperator *> stack{star_out.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT)
				saw_star_cp = true;
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!saw_star_cp);

		auto safe_big = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{10}, 9919u, "dirty_empty");
		safe_big->estimated_cardinality = 250;
		safe_big->output_names = {"id"};
		safe_big->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		safe_big->projected_columns = {yaap::ProjectionIndex{0}};

		auto throw_small = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{11}, 9920u, "lat_throw");
		throw_small->estimated_cardinality = 11;
		throw_small->output_names = {"x"};
		throw_small->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		throw_small->projected_columns = {yaap::ProjectionIndex{0}};
		auto lat_div = std::make_unique<yaap::BoundFunctionExpression>("/");
		lat_div->return_type = LogicalType::Integer();
		lat_div->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		lat_div->children.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		lat_div->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{11}, yaap::ProjectionIndex{0}},
			"lat_throw", "x", LogicalType::Integer()));
		throw_small->filters.push_back(yaap::MakeBoundComparison(
			">", std::move(lat_div),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));

		auto disc_cp = std::make_unique<yaap::LogicalCrossProduct>();
		disc_cp->estimated_cardinality = 250 * 11;
		disc_cp->children.push_back(std::move(safe_big));
		disc_cp->children.push_back(std::move(throw_small));

		auto disc_out = joo.Optimize(std::move(disc_cp));
		assert(disc_out != nullptr &&
		       disc_out->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
		assert(disc_out->children.size() == 2);
		assert(disc_out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const yaap::LogicalGet *>(disc_out->children[0].get())->table_index.index == 11);
	}
}

static void
TestSqlsmithRun49844975630Remediation()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. Issue #102 (8d2f2a5ba782): NormalizeExistsStyleMarkJoins must NOT push a
	 *    throwing left-only conjunct below JOIN_SINGLE when a sibling conjunct
	 *    references the JOIN_SINGLE RHS, so FilterPushdown keeps both conjuncts in
	 *    one LogicalFilter and orders the cheap non-throwing guard ahead of the
	 *    throwing predicate. Also verify typed is_onetime_gate projection barrier. */
	{
		auto base_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9930u, "type_extremes");
		base_get->estimated_cardinality = 10;
		base_get->output_names = {"i4", "f8"};
		base_get->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base_get->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto d1 = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{2});
		d1->estimated_cardinality = 1;
		auto sq1 = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		sq1->estimated_cardinality = 1;
		sq1->output_names = {"s1"};
		sq1->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		sq1->children.push_back(std::move(d1));

		auto single1 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		single1->estimated_cardinality = 10;
		single1->children.push_back(std::move(base_get));
		single1->children.push_back(std::move(sq1));

		auto d2 = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{4});
		d2->estimated_cardinality = 1;
		auto sq2 = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{5});
		sq2->estimated_cardinality = 1;
		sq2->output_names = {"s2"};
		sq2->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(99, "99")));
		sq2->children.push_back(std::move(d2));

		auto single2 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		single2->estimated_cardinality = 10;
		single2->children.push_back(std::move(single1));
		single2->children.push_back(std::move(sq2));

		auto left_div = std::make_unique<yaap::BoundFunctionExpression>("/");
		left_div->return_type = LogicalType::Integer();
		left_div->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		left_div->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"type_extremes", "i4", LogicalType::Integer()));
		left_div->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"sq1", "s1", LogicalType::Integer()));
		auto throwing_left = yaap::MakeBoundComparison(
			">", std::move(left_div),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));

		auto safe_single2_guard = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{5}, yaap::ProjectionIndex{0}},
				"sq2", "s2", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
				"type_extremes", "f8", LogicalType::Integer()));

		auto top_flt = std::make_unique<yaap::LogicalFilter>();
		top_flt->expressions.push_back(std::move(throwing_left));
		top_flt->expressions.push_back(std::move(safe_single2_guard));
		top_flt->children.push_back(std::move(single2));

		bool norm_changed = false;
		auto norm_out = yaap::NormalizeExistsStyleMarkJoins(std::move(top_flt), &norm_changed);
		assert(norm_out != nullptr && norm_out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		assert(static_cast<const yaap::LogicalFilter *>(norm_out.get())->expressions.size() == 2);

		yaap::FilterPushdown fp;
		yaap::PredicateOrdering po;
		auto fp_out = po.Optimize(fp.Optimize(std::move(norm_out)));
		assert(fp_out != nullptr && fp_out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		const auto *kept_flt = static_cast<const yaap::LogicalFilter *>(fp_out.get());
		assert(kept_flt->expressions.size() == 2);
		assert(IsGuaranteedNonThrowingExpr(kept_flt->expressions[0].get(), true, false));
		assert(!IsGuaranteedNonThrowingExpr(kept_flt->expressions[1].get(), true, false));


	}

	/* 1b. DisableMarkJoinConversionForConsumedMarkers single-pass liveness:
	 *     allow a single ancestor standalone filter, but reject double filters
	 *     across a LIMIT barrier and sibling-branch standalone filters. */
	{
		auto make_mark_join = [](size_t mark_tbl, size_t lhs_tbl, size_t rhs_tbl) {
			auto lhs = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{lhs_tbl});
			auto rhs = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{rhs_tbl});
			auto mj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK);
			mj->mark_index = yaap::TableIndex{mark_tbl};
			mj->convert_mark_to_semi = true;
			mj->children.push_back(std::move(lhs));
			mj->children.push_back(std::move(rhs));
			return mj;
		};
		auto make_mark_filter = [](size_t mark_tbl, std::unique_ptr<yaap::LogicalOperator> child) {
			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{mark_tbl}, yaap::ProjectionIndex{0}},
				"mark", "m", LogicalType::Boolean()));
			flt->children.push_back(std::move(child));
			return flt;
		};

		/* (a) Single ancestor standalone filter -> conversion stays allowed. */
		{
			auto mj = make_mark_join(90, 1, 2);
			auto *mj_ptr = mj.get();
			auto root = make_mark_filter(90, std::move(mj));
			yaap::DisableMarkJoinConversionForConsumedMarkers(root.get(), {}, true);
			assert(mj_ptr->convert_mark_to_semi);
		}
		/* (b) Two ancestor standalone filters separated by LIMIT -> disabled. */
		{
			auto mj = make_mark_join(91, 1, 2);
			auto *mj_ptr = mj.get();
			auto inner_flt = make_mark_filter(91, std::move(mj));
			auto lim = std::make_unique<yaap::LogicalLimit>();
			lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"));
			lim->children.push_back(std::move(inner_flt));
			auto outer_flt = make_mark_filter(91, std::move(lim));
			yaap::DisableMarkJoinConversionForConsumedMarkers(outer_flt.get(), {}, true);
			assert(!mj_ptr->convert_mark_to_semi);
		}
		/* (c) Sibling branch standalone filter under CROSS_PRODUCT -> disabled. */
		{
			auto mj = make_mark_join(92, 1, 2);
			auto *mj_ptr = mj.get();
			auto other_leaf = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{3});
			auto sibling_flt = make_mark_filter(92, std::move(other_leaf));
			auto cp = std::make_unique<yaap::LogicalCrossProduct>();
			cp->children.push_back(std::move(mj));
			cp->children.push_back(std::move(sibling_flt));
			yaap::DisableMarkJoinConversionForConsumedMarkers(cp.get(), {}, true);
			assert(!mj_ptr->convert_mark_to_semi);
		}
	}

	/* 2. Issue #103 (9210111d3f35): JoinOrderOptimizer must keep a disconnected
	 *    <= 1-row component as the seed rather than replacing it with a huge
	 *    residual-filter pair (A x B). */
	{
		auto tiny_dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{1});
		tiny_dummy->estimated_cardinality = 1;

		auto big_a = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{2}, 9931u, "big_a");
		big_a->estimated_cardinality = 50000;
		big_a->output_names = {"a"};
		big_a->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		big_a->projected_columns = {yaap::ProjectionIndex{0}};

		auto big_b = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{3}, 9932u, "big_b");
		big_b->estimated_cardinality = 50000;
		big_b->output_names = {"b"};
		big_b->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		big_b->projected_columns = {yaap::ProjectionIndex{0}};

		auto cp1 = std::make_unique<yaap::LogicalCrossProduct>();
		cp1->estimated_cardinality = 50000;
		cp1->children.push_back(std::move(tiny_dummy));
		cp1->children.push_back(std::move(big_a));

		auto residual_ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		residual_ij->estimated_cardinality = 2500000000ULL;
		residual_ij->conditions.push_back(yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"big_a", "a", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"big_b", "b", LogicalType::Integer())));
		residual_ij->children.push_back(std::move(cp1));
		residual_ij->children.push_back(std::move(big_b));

		yaap::JoinOrderOptimizer joo(nullptr);
		auto out = joo.Optimize(std::move(residual_ij));
		assert(out != nullptr);
		const yaap::LogicalOperator *leftmost = out.get();
		while (!leftmost->children.empty() && leftmost->children[0] != nullptr)
			leftmost = leftmost->children[0].get();
		assert(leftmost->type == yaap::LogicalOperatorType::LOGICAL_DUMMY);
	}

	/* 3. Issue #104 (cedbaddf61e8): RemoveUnusedColumns prunes an unreferenced
	 *    non-throwing LOGICAL_WINDOW even when its input contains a LOGICAL_DUMMY
	 *    one-time gate, while retaining a throwing NTILE window referenced by a
	 *    preserve_throwing_expressions projection. */
	{
		auto base_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9933u, "base_t");
		base_get->estimated_cardinality = 100;
		base_get->output_names = {"k", "v"};
		base_get->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base_get->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto gate_dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{2});
		gate_dummy->estimated_cardinality = 1;
		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->estimated_cardinality = 100;
		cp->children.push_back(std::move(base_get));
		cp->children.push_back(std::move(gate_dummy));

		auto win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{3});
		win->estimated_cardinality = 100;
		yaap::WindowExprNode we;
		we.function_name = "row_number";
		we.kind = yaap::WindowFunctionKind::ROW_NUMBER;
		we.return_type = LogicalType::Bigint();
		win->window_exprs.push_back(std::move(we));
		win->children.push_back(std::move(cp));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{4});
		top_proj->estimated_cardinality = 100;
		top_proj->output_names = {"k"};
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"base_t", "k", LogicalType::Integer()));
		top_proj->children.push_back(std::move(win));

		yaap::RemoveUnusedColumns ruc;
		auto pruned = ruc.Optimize(std::move(top_proj));
		assert(pruned != nullptr);
		bool saw_window = false;
		std::vector<const yaap::LogicalOperator *> stack{pruned.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
				saw_window = true;
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!saw_window);

		/* Now verify a throwing NTILE window referenced by preserve_throwing_expressions is kept. */
		auto g2 = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{10}, 9934u, "base_t2");
		g2->estimated_cardinality = 10;
		g2->output_names = {"k", "n"};
		g2->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()}};
		g2->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto ntile_win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{11});
		ntile_win->estimated_cardinality = 10;
		yaap::WindowExprNode ntile_we;
		ntile_we.function_name = "ntile";
		ntile_we.kind = yaap::WindowFunctionKind::NTILE;
		ntile_we.return_type = LogicalType::Integer();
		ntile_we.args.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{1}},
			"base_t2", "n", LogicalType::Integer()));
		ntile_win->window_exprs.push_back(std::move(ntile_we));
		ntile_win->children.push_back(std::move(g2));

		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{12});
		inner_proj->estimated_cardinality = 10;
		inner_proj->output_names = {"k", "nt"};
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
			"base_t2", "k", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{11}, yaap::ProjectionIndex{0}},
			"win", "ntile", LogicalType::Integer()));
		inner_proj->children.push_back(std::move(ntile_win));

		auto outer_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{13});
		outer_proj->estimated_cardinality = 10;
		outer_proj->output_names = {"k"};
		outer_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{12}, yaap::ProjectionIndex{0}},
			"inner", "k", LogicalType::Integer()));
		outer_proj->children.push_back(std::move(inner_proj));

		auto kept = ruc.Optimize(std::move(outer_proj));
		assert(kept != nullptr);
		bool saw_ntile_win = false;
		stack = {kept.get()};
		while (!stack.empty())
		{
			const auto *cur = stack.back();
			stack.pop_back();
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
				saw_ntile_win = true;
			for (const auto &ch : cur->children)
				stack.push_back(ch.get());
		}
		assert(!saw_ntile_win);
	}

	/* 4. Review regressions (R1 & R3):
	 *    - R1: EXTERNAL / HOST_ADAPTER constant equality (e.g. geometric lseg containing NaN)
	 *      must NOT fold `c = c` to Boolean(true), while native scalar `42 = 42` folds to true;
	 *    - R3: When FilterPushdown::Optimize is invoked on a root plan whose positional output
	 *      is JOIN_SINGLE(proj, sq) without an outer projection above it, proj must NOT hoist
	 *      above JOIN_SINGLE and drop sq's output table from root outputs. */
	{
		const LogicalType ext_lseg = LogicalType::External(
			kFirstExternalTypeHandle, PhysicalType::FIXED_BYTES, 32, kCapPassThroughSafe);
		BoundFunction host_eq;
		host_eq.provider = FunctionProviderKind::HOST_ADAPTER;
		host_eq.host_payload = {1};
		host_eq.signature.name = "lseg_eq";
		host_eq.signature.arg_types = {ext_lseg, ext_lseg};
		host_eq.signature.return_type = LogicalType::Boolean();
		host_eq.properties.deterministic = true;
		host_eq.properties.default_null_behavior = true;

		auto geo_eq = std::make_unique<yaap::BoundFunctionExpression>("=", host_eq, LogicalType::Boolean());
		geo_eq->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			"[(NaN,0),(1,1)]", false, ext_lseg));
		geo_eq->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			"[(NaN,0),(1,1)]", false, ext_lseg));
		std::unique_ptr<yaap::Expression> geo_expr = std::move(geo_eq);
		yaap::FoldConstantNullExpr(geo_expr, /*in_filter_truth_context=*/true);
		assert(geo_expr != nullptr && geo_expr->type == yaap::ExpressionType::BOUND_FUNCTION);

		std::unique_ptr<yaap::Expression> int_eq = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(42, "42")),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(42, "42")));
		yaap::FoldConstantNullExpr(int_eq, /*in_filter_truth_context=*/true);
		assert(int_eq != nullptr && int_eq->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(int_eq.get())->val.GetInt64() == 1);

		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{20}, 9935u, "root_pos_t");
		g->estimated_cardinality = 10;
		g->output_names = {"x"};
		g->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		g->projected_columns = {yaap::ProjectionIndex{0}};

		auto p = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{21});
		p->estimated_cardinality = 10;
		p->output_names = {"px"};
		p->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}},
			"root_pos_t", "x", LogicalType::Integer()));
		p->children.push_back(std::move(g));

		auto d = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{22});
		d->estimated_cardinality = 1;
		auto sq = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{23});
		sq->estimated_cardinality = 1;
		sq->output_names = {"sv"};
		sq->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5")));
		sq->children.push_back(std::move(d));

		auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj->estimated_cardinality = 10;
		sj->children.push_back(std::move(p));
		sj->children.push_back(std::move(sq));

		auto root_flt = std::make_unique<yaap::LogicalFilter>();
		root_flt->expressions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}},
				"p", "px", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{23}, yaap::ProjectionIndex{0}},
				"sq", "sv", LogicalType::Integer())));
		root_flt->children.push_back(std::move(sj));

		yaap::SingleJoinPlacement sjp;
		auto root_out = sjp.Optimize(std::move(root_flt));
		assert(root_out != nullptr);
		std::set<size_t> root_tables;
		yaap::CollectOutputTables(root_out.get(), root_tables);
		assert(root_tables.count(21) == 1 && root_tables.count(23) == 1);
	}
}

static void
TestPhysicalPlanValidatorUnsupportedVsInvariant()
{
	auto make_get = [](size_t tid, const char *name) {
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid},
													static_cast<unsigned int>(9950u + tid), name);
		g->estimated_cardinality = 10;
		g->output_names = {"x"};
		g->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		g->projected_columns = {yaap::ProjectionIndex{0}};
		return g;
	};

	yaap::PhysicalPlanGenerator ppg;

	/* 1. Un-decorrelated dependent join (with outer column ref in inner scan filter)
	 *    must classify as UnsupportedQueryException, never InternalPlanInvariantException. */
	{
		auto outer = make_get(1, "outer_t");
		auto inner = make_get(2, "inner_t");
		inner->filters.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"inner_t", "x", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"outer_t", "x", LogicalType::Integer())));
		auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE, yaap::CorrelationMode::DEPENDENT);
		dep->children.push_back(std::move(outer));
		dep->children.push_back(std::move(inner));

		bool caught_unsupported = false;
		try {
			(void) ppg.Plan(std::move(dep));
		} catch (const yaap::UnsupportedQueryException &) {
			caught_unsupported = true;
		}
		assert(caught_unsupported);
	}

	/* 2. Surviving unlowered BoundSubqueryExpression (referencing inner plan table)
	 *    must classify as UnsupportedQueryException, never InternalPlanInvariantException. */
	{
		auto outer = make_get(1, "outer_t");
		auto sub_inner = make_get(2, "sub_t");
		auto sq = std::make_unique<yaap::BoundSubqueryExpression>(1, "ALL");
		sq->return_type = LogicalType::Boolean();
		sq->subquery_plan = std::move(sub_inner);
		outer->filters.push_back(std::move(sq));

		bool caught_unsupported = false;
		try {
			(void) ppg.Plan(std::move(outer));
		} catch (const yaap::UnsupportedQueryException &) {
			caught_unsupported = true;
		}
		assert(caught_unsupported);
	}

	/* 3. Genuinely broken column binding in a lowered physical plan
	 *    must throw InternalPlanInvariantException. */
	{
		auto base = make_get(1, "base_t");
		auto bad_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});
		bad_proj->output_names = {"dangling"};
		bad_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{999}, yaap::ProjectionIndex{0}},
			"ghost", "col", LogicalType::Integer()));
		bad_proj->children.push_back(std::move(base));

		bool caught_invariant = false;
		try {
			(void) ppg.Plan(std::move(bad_proj));
		} catch (const yaap::InternalPlanInvariantException &) {
			caught_invariant = true;
		}
		assert(caught_invariant);
	}
}

static void
TestSqlsmithRun50274457533Remediation()
{
	/* 1. CollectOutputTables includes JOIN_MARK mark_index (7fed94f418d4). */
	{
		auto left = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9981u, "mark_l");
		left->output_names = {"x"};
		left->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		auto right = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{2}, 9982u, "mark_r");
		right->output_names = {"y"};
		right->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};

		auto mj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK);
		mj->mark_index = yaap::TableIndex{42};
		mj->children.push_back(std::move(left));
		mj->children.push_back(std::move(right));

		std::set<size_t> tables;
		yaap::CollectOutputTables(mj.get(), tables);
		assert(tables.count(1) == 1);
		assert(tables.count(2) == 1);
		assert(tables.count(42) == 1);
	}

	/* 2. Syntactically unreferenced LOGICAL_WINDOW over a base-rel const-NULL filter is pruned
	 *    during up-front pruning (0b7869327ab1), while dummy-rooted or post-folding windows keep
	 *    the pull-up barrier (r49589). */
	{
		auto make_win_over_base = []() {
			auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9983u, "win_base");
			g->output_names = {"x"};
			g->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			g->filters.push_back(std::make_unique<yaap::BoundConstantExpression>(
				Value::Null(LogicalType::Boolean())));

			auto w = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{2});
			yaap::WindowExprNode we;
			we.function_name = "max";
			we.kind = yaap::WindowFunctionKind::MAX;
			we.return_type = LogicalType::Varchar();
			we.args.push_back(std::make_unique<yaap::BoundConstantExpression>(
				Value::Null(LogicalType::Varchar())));
			w->function_names.push_back("max");
			w->output_names.push_back("w");
			w->window_exprs.push_back(std::move(we));
			w->children.push_back(std::move(g));

			auto p = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
			p->output_names = {"c"};
			p->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(
				Value::Integer(1, "1")));
			p->children.push_back(std::move(w));
			return p;
		};

		/* Unused non-throwing LOGICAL_WINDOW (rank_limit == 0) is pruned cleanly regardless of
		 * underlying relation type or PG-specific pull-up heuristics, while rank_limit > 0
		 * windows are preserved because they filter rows. */
		std::unique_ptr<yaap::LogicalOperator> post_fold =
			yaap::PruneUnusedColumnsInPlan(make_win_over_base(), /*allow_unsafe_single_prune=*/false);
		assert(post_fold != nullptr && post_fold->children.size() == 1);
		assert(post_fold->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);

		std::unique_ptr<yaap::LogicalOperator> upfront_base =
			yaap::PruneUnusedColumnsInPlan(make_win_over_base(), /*allow_unsafe_single_prune=*/true);
		assert(upfront_base != nullptr && upfront_base->children.size() == 1);
		assert(upfront_base->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);

		/* A window with rank_limit > 0 affects output cardinality and must not be dropped. */
		auto ranked_plan = make_win_over_base();
		static_cast<yaap::LogicalWindow *>(ranked_plan->children[0].get())->rank_limit = 5;
		std::unique_ptr<yaap::LogicalOperator> kept_ranked =
			yaap::PruneUnusedColumnsInPlan(std::move(ranked_plan), /*allow_unsafe_single_prune=*/true);
		assert(kept_ranked != nullptr && kept_ranked->children.size() == 1);
		assert(kept_ranked->children[0]->type == yaap::LogicalOperatorType::LOGICAL_WINDOW);
	}

	/* 3. FoldConstantNullExpressionsInPlan folds always-NULL window outputs so non-empty
	 *    LOGICAL_WINDOW is pruned (0e68c94fc041). */
	{
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9984u, "win_live");
		g->output_names = {"x"};
		g->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};

		auto w = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{2});
		yaap::WindowExprNode we1;
		we1.function_name = "max";
		we1.kind = yaap::WindowFunctionKind::MAX;
		we1.return_type = LogicalType::Varchar();
		we1.args.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Null(LogicalType::Varchar())));
		w->function_names.push_back("max");
		w->output_names.push_back("w1");
		w->window_exprs.push_back(std::move(we1));
		w->children.push_back(std::move(g));

		auto p = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		p->output_names = {"w1_out"};
		p->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"w", "w1", LogicalType::Varchar()));
		p->children.push_back(std::move(w));

		std::unique_ptr<yaap::LogicalOperator> root = std::move(p);
		yaap::FoldConstantNullExpressionsInPlan(root.get());
		auto *proj = static_cast<yaap::LogicalProjection *>(root.get());
		assert(proj->expressions.size() == 1 &&
			   proj->expressions[0]->type == yaap::ExpressionType::BOUND_CONSTANT);
		const auto *folded_c =
			static_cast<const yaap::BoundConstantExpression *>(proj->expressions[0].get());
		assert(folded_c->IsNull());

		root = yaap::PruneUnusedColumnsInPlan(std::move(root), /*allow_unsafe_single_prune=*/false);
		assert(root != nullptr && root->children.size() == 1);
		assert(root->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
	}

	/* 8. Issue #146: FilterPushdown preserves ancestor_referenced_tables_ across
	 *    JOIN_SINGLE pushdown with remaining_filters so an inner projection does not
	 *    swallow a JOIN_SINGLE table still referenced by outer filters. */
	{
		auto get_a = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{10}, 9101u, "a");
		get_a->estimated_cardinality = 50;
		get_a->output_names = {"a0"};
		get_a->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_a->projected_columns = {yaap::ProjectionIndex{0}};

		auto proj_a = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{11});
		proj_a->estimated_cardinality = 50;
		proj_a->output_names = {"pa0"};
		proj_a->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
			"a", "a0", LogicalType::Integer()));
		proj_a->children.push_back(std::move(get_a));

		auto get_b = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{12}, 9102u, "b");
		get_b->estimated_cardinality = 50;
		get_b->output_names = {"b0"};
		get_b->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_b->projected_columns = {yaap::ProjectionIndex{0}};

		auto inner_join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		inner_join->estimated_cardinality = 50;
		inner_join->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{11}, yaap::ProjectionIndex{0}},
				"pa", "pa0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{12}, yaap::ProjectionIndex{0}},
				"b", "b0", LogicalType::Integer())));
		inner_join->children.push_back(std::move(proj_a));
		inner_join->children.push_back(std::move(get_b));

		auto dummy_s = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{13});
		dummy_s->estimated_cardinality = 1;
		auto proj_s = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{14});
		proj_s->estimated_cardinality = 1;
		proj_s->output_names = {"s0"};
		proj_s->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")));
		proj_s->children.push_back(std::move(dummy_s));

		auto single_j = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		single_j->estimated_cardinality = 50;
		single_j->children.push_back(std::move(inner_join));
		single_j->children.push_back(std::move(proj_s));

		/* Filter 1 touches (pa0, s0) -> pushed with single_j into left arm proj_a;
		 * Filter 2 touches (b0, s0) -> remains above inner_join and STILL needs table 14! */
		auto top_flt = std::make_unique<yaap::LogicalFilter>();
		top_flt->expressions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{11}, yaap::ProjectionIndex{0}},
				"pa", "pa0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{14}, yaap::ProjectionIndex{0}},
				"s", "s0", LogicalType::Integer())));
		top_flt->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{12}, yaap::ProjectionIndex{0}},
				"b", "b0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{14}, yaap::ProjectionIndex{0}},
				"s", "s0", LogicalType::Integer())));
		top_flt->children.push_back(std::move(single_j));

		yaap::FilterPushdown fp;
		yaap::SingleJoinPlacement sjp;
		auto out = fp.Optimize(sjp.Optimize(fp.Optimize(std::move(top_flt))));
		assert(out != nullptr);

		/* Verify every FILTER/JOIN expression in the rewritten tree only references
		 * tables actually produced by its children (no dangling table 14 binding). */
		std::function<void(const yaap::LogicalOperator *)> verify_bindings =
			[&](const yaap::LogicalOperator *op) {
				if (!op)
					return;
				std::set<size_t> child_tables;
				for (const auto &ch : op->children)
					yaap::CollectOutputTables(ch.get(), child_tables);
				if (op->type == yaap::LogicalOperatorType::LOGICAL_FILTER)
				{
					for (const auto &fe : static_cast<const yaap::LogicalFilter *>(op)->expressions)
					{
						std::set<size_t> refs;
						yaap::CollectReferencedTables(fe.get(), refs);
						for (size_t t : refs)
							assert(child_tables.count(t) != 0);
					}
				}
				else if (op->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
				{
					for (const auto &jc : static_cast<const yaap::LogicalComparisonJoin *>(op)->conditions)
					{
						std::set<size_t> refs;
						yaap::CollectReferencedTables(jc.get(), refs);
						for (size_t t : refs)
							assert(child_tables.count(t) != 0);
					}
				}
				for (const auto &ch : op->children)
					verify_bindings(ch.get());
			};
		verify_bindings(out.get());
	}
}

void
TestSqlsmithRuns50778731128And50844617547Remediation()
{
	using yaap::core::LogicalType;
	using yaap::core::Value;

	auto verify_all_bindings = [](const yaap::LogicalOperator *root) {
		std::function<void(const yaap::LogicalOperator *)> walk =
			[&](const yaap::LogicalOperator *op) {
				if (!op)
					return;
				std::set<size_t> child_tables;
				for (const auto &ch : op->children)
					yaap::CollectOutputTables(ch.get(), child_tables);
				if (op->type == yaap::LogicalOperatorType::LOGICAL_FILTER)
				{
					for (const auto &fe : static_cast<const yaap::LogicalFilter *>(op)->expressions)
					{
						std::set<size_t> refs;
						yaap::CollectReferencedTables(fe.get(), refs);
						for (size_t t : refs)
							assert(child_tables.count(t) != 0);
					}
				}
				else if (op->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
				{
					for (const auto &jc : static_cast<const yaap::LogicalComparisonJoin *>(op)->conditions)
					{
						std::set<size_t> refs;
						yaap::CollectReferencedTables(jc.get(), refs);
						for (size_t t : refs)
							assert(child_tables.count(t) != 0);
					}
				}
				for (const auto &ch : op->children)
					walk(ch.get());
			};
		walk(root);
	};

	/* 1. #159: JOIN_SINGLE pushdown into inner_plan must preserve tables
	 *    referenced by inner_plan->conditions while rewriting the target arm. */
	{
		auto get_a = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{30}, 9201u, "a");
		get_a->estimated_cardinality = 50;
		get_a->output_names = {"a0"};
		get_a->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_a->projected_columns = {yaap::ProjectionIndex{0}};

		auto dummy_inner_s = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{31});
		dummy_inner_s->estimated_cardinality = 1;
		auto proj_inner_s = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{32});
		proj_inner_s->estimated_cardinality = 1;
		proj_inner_s->output_names = {"is0"};
		proj_inner_s->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5")));
		proj_inner_s->children.push_back(std::move(dummy_inner_s));

		auto inner_single = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		inner_single->estimated_cardinality = 50;
		inner_single->children.push_back(std::move(get_a));
		inner_single->children.push_back(std::move(proj_inner_s));

		/* Left arm is a projection over inner_single that passes a0 through,
		 * while inner_join->conditions references table 32 (is0) directly! */
		auto get_b = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{33}, 9202u, "b");
		get_b->estimated_cardinality = 50;
		get_b->output_names = {"b0"};
		get_b->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_b->projected_columns = {yaap::ProjectionIndex{0}};

		auto inner_join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		inner_join->estimated_cardinality = 50;
		inner_join->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{32}, yaap::ProjectionIndex{0}},
				"is", "is0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{33}, yaap::ProjectionIndex{0}},
				"b", "b0", LogicalType::Integer())));
		inner_join->children.push_back(std::move(inner_single));
		inner_join->children.push_back(std::move(get_b));

		auto dummy_outer_s = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{34});
		dummy_outer_s->estimated_cardinality = 1;
		auto proj_outer_s = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{35});
		proj_outer_s->estimated_cardinality = 1;
		proj_outer_s->output_names = {"os0"};
		proj_outer_s->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(9, "9")));
		proj_outer_s->children.push_back(std::move(dummy_outer_s));

		auto outer_single = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		outer_single->estimated_cardinality = 50;
		outer_single->children.push_back(std::move(inner_join));
		outer_single->children.push_back(std::move(proj_outer_s));

		auto top_flt = std::make_unique<yaap::LogicalFilter>();
		top_flt->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{30}, yaap::ProjectionIndex{0}},
				"a", "a0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{35}, yaap::ProjectionIndex{0}},
				"os", "os0", LogicalType::Integer())));
		top_flt->children.push_back(std::move(outer_single));

		yaap::FilterPushdown fp;
		yaap::SingleJoinPlacement sjp;
		auto out = fp.Optimize(sjp.Optimize(fp.Optimize(std::move(top_flt))));
		assert(out != nullptr);
		verify_all_bindings(out.get());
	}

	/* 2. #163: Outer LOGICAL_FILTER must keep its own referenced tables in
	 *    ancestor_referenced_tables_ while rewriting its child subtree. */
	{
		auto get_t = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{40}, 9203u, "t");
		get_t->estimated_cardinality = 100;
		get_t->output_names = {"k"};
		get_t->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_t->projected_columns = {yaap::ProjectionIndex{0}};

		auto proj_t = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{41});
		proj_t->estimated_cardinality = 100;
		proj_t->output_names = {"k1"};
		proj_t->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{40}, yaap::ProjectionIndex{0}},
			"t", "k", LogicalType::Integer()));
		proj_t->children.push_back(std::move(get_t));

		auto dummy_s = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{42});
		dummy_s->estimated_cardinality = 1;
		auto proj_s = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{43});
		proj_s->estimated_cardinality = 1;
		proj_s->output_names = {"s0"};
		proj_s->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(42, "42")));
		proj_s->children.push_back(std::move(dummy_s));

		auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj->estimated_cardinality = 100;
		sj->children.push_back(std::move(proj_t));
		sj->children.push_back(std::move(proj_s));

		auto inner_flt = std::make_unique<yaap::LogicalFilter>();
		inner_flt->expressions.push_back(yaap::MakeBoundComparison(
			"<",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{41}, yaap::ProjectionIndex{0}},
				"pt", "k1", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{43}, yaap::ProjectionIndex{0}},
				"s", "s0", LogicalType::Integer())));
		inner_flt->children.push_back(std::move(sj));

		auto outer_flt = std::make_unique<yaap::LogicalFilter>();
		outer_flt->expressions.push_back(yaap::MakeBoundComparison(
			"<>",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{43}, yaap::ProjectionIndex{0}},
				"s", "s0", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));
		outer_flt->children.push_back(std::move(inner_flt));

		yaap::FilterPushdown fp;
		yaap::OnetimeGateExtraction oge;
		yaap::SingleJoinPlacement sjp;
		assert(oge.Pass() == yaap::OptimizerPass::ONETIME_GATE_EXTRACTION);
		assert(sjp.Pass() == yaap::OptimizerPass::SINGLE_JOIN_PLACEMENT);
		auto out = fp.Optimize(sjp.Optimize(oge.Optimize(fp.Optimize(std::move(outer_flt)))));
		assert(out != nullptr);
		verify_all_bindings(out.get());
	}

	/* 3. #160: Empty-RHS JOIN_MARK propagates constant FALSE into outer filters
	 *    even when RHS has HOST_ADAPTER predicates (function ACLs are enforced
	 *    uniformly in the PG host layer from the parse tree). */
	{
		auto lhs = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{60}, 9205u, "lhs");
		lhs->estimated_cardinality = 10000;
		lhs->output_names = {"id"};
		lhs->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		lhs->projected_columns = {yaap::ProjectionIndex{0}};

		auto rhs = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{61}, 9206u, "rhs");
		rhs->estimated_cardinality = 0;
		rhs->output_names = {"id"};
		rhs->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		rhs->projected_columns = {yaap::ProjectionIndex{0}};
		rhs->filters.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));
		yaap::core::BoundFunction bf{};
		bf.provider = yaap::core::FunctionProviderKind::HOST_ADAPTER;
		bf.host_payload = {1};
		auto host_fn = std::make_unique<yaap::BoundFunctionExpression>(
			"~*", std::move(bf), LogicalType::Boolean());
		rhs->filters.push_back(std::move(host_fn));

		auto mj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK);
		mj->mark_index = yaap::TableIndex{62};
		mj->invert_result = false;
		mj->children.push_back(std::move(lhs));
		mj->children.push_back(std::move(rhs));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{62}, yaap::ProjectionIndex{0}},
			"mark", "mark", LogicalType::Boolean()));
		flt->children.push_back(std::move(mj));

		bool changed = false;
		yaap::PropagateNonNullableProjectionConstants(flt.get(), changed);
		assert(changed);
		assert(yaap::IsSubtreeStaticallyEmpty(flt.get()));
	}

	/* 5. #161: CompactDeadProjectionColumns deduplicates duplicate pass-through
	 *    BoundColumnRefExpression columns in non-positional projections. */
	{
		auto get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{70}, 9207u, "wide_src");
		get->estimated_cardinality = 1000;
		get->output_names = {"id", "big_txt"};
		get->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Varchar()},
		};
		get->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{71});
		inner_proj->output_names = {"id", "c7", "c8"};
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{70}, yaap::ProjectionIndex{0}},
			"wide_src", "id", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{70}, yaap::ProjectionIndex{1}},
			"wide_src", "big_txt", LogicalType::Varchar()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{70}, yaap::ProjectionIndex{1}},
			"wide_src", "big_txt", LogicalType::Varchar()));
		inner_proj->children.push_back(std::move(get));

		/* Root positional projection references BOTH c7 and c8 -> inner_proj must
		 * deduplicate c8 into c7 while root preserves its 2 positional outputs. */
		auto root_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{72});
		root_proj->output_names = {"out_a", "out_b"};
		root_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{71}, yaap::ProjectionIndex{1}},
			"inner", "c7", LogicalType::Varchar()));
		root_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{71}, yaap::ProjectionIndex{2}},
			"inner", "c8", LogicalType::Varchar()));
		root_proj->children.push_back(std::move(inner_proj));

		auto pruned = yaap::PruneUnusedColumnsInPlan(std::move(root_proj));
		assert(pruned && pruned->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		auto *rp = static_cast<yaap::LogicalProjection *>(pruned.get());
		assert(rp->expressions.size() == 2);
		assert(rp->children.size() == 1 &&
			   rp->children[0]->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		auto *ip = static_cast<yaap::LogicalProjection *>(rp->children[0].get());
		assert(ip->expressions.size() == 1);
		auto *r0 = static_cast<yaap::BoundColumnRefExpression *>(rp->expressions[0].get());
		auto *r1 = static_cast<yaap::BoundColumnRefExpression *>(rp->expressions[1].get());
		assert(r0->binding.table_index.index == 71 && r0->binding.column_index.index == 0);
		assert(r1->binding.table_index.index == 71 && r1->binding.column_index.index == 0);
	}
}

void
TestSqlsmithOpenIssues147To152Remediation()
{
	using yaap::core::LogicalType;
	using yaap::core::Value;

	/* 1. #147: IsExpressionStaticallyTrue recognizes Boolean(true) constants;
	 *    FilterPushdown strips TRUE conjuncts from FILTER and JOIN_INNER
	 *    (converting it to CROSS_PRODUCT) and pushes uncorrelated JOIN_SINGLE
	 *    predicates below CROSS_PRODUCT onto the referenced arm. */
	{
		auto t_true = std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(true));
		auto t_false = std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false));
		auto t_null = std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Boolean()));
		assert(yaap::IsExpressionStaticallyTrue(t_true.get()));
		assert(!yaap::IsExpressionStaticallyTrue(t_false.get()));
		assert(!yaap::IsExpressionStaticallyTrue(t_null.get()));

		auto get_a = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{80}, 9301u, "a");
		get_a->estimated_cardinality = 2000;
		get_a->output_names = {"val"};
		get_a->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_a->projected_columns = {yaap::ProjectionIndex{0}};

		auto get_b = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{81}, 9302u, "b");
		get_b->estimated_cardinality = 2000;
		get_b->output_names = {"val"};
		get_b->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_b->projected_columns = {yaap::ProjectionIndex{0}};

		auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij->estimated_cardinality = 4000000;
		ij->conditions.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(true)));
		ij->children.push_back(std::move(get_a));
		ij->children.push_back(std::move(get_b));

		auto get_s = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{82}, 9303u, "s");
		get_s->estimated_cardinality = 6;
		get_s->output_names = {"i2"};
		get_s->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_s->projected_columns = {yaap::ProjectionIndex{0}};
		auto lim_s = std::make_unique<yaap::LogicalLimit>();
		lim_s->estimated_cardinality = 1;
		lim_s->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1));
		lim_s->children.push_back(std::move(get_s));

		auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj->estimated_cardinality = 4000000;
		sj->children.push_back(std::move(ij));
		sj->children.push_back(std::move(lim_s));

		auto top_flt = std::make_unique<yaap::LogicalFilter>();
		top_flt->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{82}, yaap::ProjectionIndex{0}},
				"s", "i2", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{80}, yaap::ProjectionIndex{0}},
				"a", "val", LogicalType::Integer())));
		top_flt->children.push_back(std::move(sj));

		yaap::FilterPushdown fp;
		yaap::SingleJoinPlacement sjp;
		auto out = sjp.Optimize(fp.Optimize(std::move(top_flt)));
		assert(out != nullptr);
		assert(out->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
		/* JOIN_SINGLE + filter must now sit on the left arm (below CROSS_PRODUCT). */
		assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		assert(out->children[0]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const yaap::LogicalComparisonJoin *>(out->children[0]->children[0].get())->join_type ==
			   yaap::JOIN_SINGLE);
	}

	/* 2. #148: PhysicalPlanNormalizer prunes unused child columns from PhysicalWindow
	 *    so wide/unreferenced columns are not buffered into window TupleDataLayout. */
	{
		auto get_w = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{85}, 9304u, "wsrc");
		get_w->estimated_cardinality = 500;
		get_w->output_names = {"p", "o", "v", "unused_wide"};
		get_w->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Varchar()},
		};
		get_w->projected_columns = {
			yaap::ProjectionIndex{0},
			yaap::ProjectionIndex{1},
			yaap::ProjectionIndex{2},
			yaap::ProjectionIndex{3},
		};

		/* Pass through an opaque filter referencing unused_wide so the scan keeps it,
		 * while the window above only needs p, o, v (not unused_wide). */
		auto flt_w = std::make_unique<yaap::LogicalFilter>();
		flt_w->estimated_cardinality = 500;
		flt_w->expressions.push_back(yaap::MakeBoundComparison(
			"<>",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{85}, yaap::ProjectionIndex{3}},
				"wsrc", "unused_wide", LogicalType::Varchar()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Varchar("x"))));
		flt_w->children.push_back(std::move(get_w));

		auto win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{86});
		win->estimated_cardinality = 500;
		yaap::WindowExprNode wn;
		wn.function_name = "min";
		wn.kind = yaap::WindowFunctionKind::MIN;
		wn.return_type = LogicalType::Integer();
		wn.output_name = "wmin";
		wn.args.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{85}, yaap::ProjectionIndex{2}},
			"wsrc", "v", LogicalType::Integer()));
		win->function_names.push_back("min");
		win->output_names.push_back("wmin");
		win->window_exprs.push_back(std::move(wn));
		win->partitions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{85}, yaap::ProjectionIndex{0}},
			"wsrc", "p", LogicalType::Integer()));
		yaap::OrderByNode ob;
		ob.expression = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{85}, yaap::ProjectionIndex{1}},
			"wsrc", "o", LogicalType::Integer());
		win->orders.push_back(std::move(ob));
		win->children.push_back(std::move(flt_w));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{87});
		top_proj->estimated_cardinality = 500;
		top_proj->output_names = {"wmin"};
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{86}, yaap::ProjectionIndex{0}},
			"window", "wmin", LogicalType::Integer()));
		top_proj->children.push_back(std::move(win));

		yaap::PhysicalPlanGenerator ppg;
		auto phys = ppg.Plan(std::move(top_proj));
		assert(phys && phys->type == yaap::PhysicalOperatorType::PROJECTION);
		assert(phys->children.size() == 1 && phys->children[0]->type == yaap::PhysicalOperatorType::WINDOW);
		const auto *pwin = static_cast<const yaap::PhysicalWindow *>(phys->children[0].get());
		/* PhysicalWindow::outputs exposes strictly requested pass-through cols (0) + own window outputs (1),
		 * while pruning unused column 3 from the child filter/scan without any side-channel vector! */
		assert(pwin->outputs.size() == 1);
		assert(pwin->outputs[0].binding.table_index.index == 86 &&
		       pwin->outputs[0].binding.column_index.index == 0);
		/* Child filter still outputs col 3 for its own predicate, while PhysicalWindow::outputs
		 * drops col 3 completely so CompileWindowNode buffers only {0, 1, 2} in Window TDC! */
		assert(pwin->children.size() == 1 && pwin->children[0]->outputs.size() == 4);
		for (const auto &oc : pwin->outputs)
			assert(!(oc.binding.table_index.index == 85 && oc.binding.column_index.index == 3));
	}

	/* 3. #151: FilterPushdown caps both sides of CROSS_PRODUCT(U, C) below an
	 *    unordered ROW_NUMBER() OVER (PARTITION BY c.k) <= K window, and is idempotent. */
	{
		auto get_u = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{90}, 9305u, "u");
		get_u->estimated_cardinality = 240;
		get_u->output_names = {"u0"};
		get_u->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		get_u->projected_columns = {yaap::ProjectionIndex{0}};

		auto get_c = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{91}, 9306u, "c");
		get_c->estimated_cardinality = 100000;
		get_c->output_names = {"ck", "cv"};
		get_c->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
		};
		get_c->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->estimated_cardinality = 24000000;
		cp->children.push_back(std::move(get_u));
		cp->children.push_back(std::move(get_c));

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{92});
		proj->estimated_cardinality = 24000000;
		proj->output_names = {"ck", "u0", "cv"};
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{91}, yaap::ProjectionIndex{0}},
			"c", "ck", LogicalType::Integer()));
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{90}, yaap::ProjectionIndex{0}},
			"u", "u0", LogicalType::Integer()));
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{91}, yaap::ProjectionIndex{1}},
			"c", "cv", LogicalType::Integer()));
		proj->children.push_back(std::move(cp));

		auto win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{93});
		win->estimated_cardinality = 24000000;
		yaap::WindowExprNode wn;
		wn.function_name = "row_number";
		wn.kind = yaap::WindowFunctionKind::ROW_NUMBER;
		wn.return_type = LogicalType::Bigint();
		wn.output_name = "rn";
		win->function_names.push_back("row_number");
		win->output_names.push_back("rn");
		win->window_exprs.push_back(std::move(wn));
		win->partitions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{92}, yaap::ProjectionIndex{0}},
			"p", "ck", LogicalType::Integer()));
		win->children.push_back(std::move(proj));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->estimated_cardinality = 12000;
		flt->expressions.push_back(yaap::MakeBoundComparison(
			"<=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{93}, yaap::ProjectionIndex{0}},
				"window", "rn", LogicalType::Bigint()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(12))));
		flt->children.push_back(std::move(win));

		yaap::WindowRankPushdown wrp;
		assert(wrp.Pass() == yaap::OptimizerPass::WINDOW_RANK_PUSHDOWN);
		auto out1 = wrp.Optimize(std::move(flt));
		assert(out1 && out1->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		auto *w1 = static_cast<yaap::LogicalWindow *>(out1->children[0].get());
		assert(w1->rank_limit == 12);
		auto *p1 = static_cast<yaap::LogicalProjection *>(w1->children[0].get());
		auto *cp1 = static_cast<yaap::LogicalCrossProduct *>(p1->children[0].get());
		assert(cp1->children[0]->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		assert(cp1->children[1]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		assert(cp1->children[1]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_WINDOW);
		assert(static_cast<const yaap::LogicalWindow *>(cp1->children[1]->children[0].get())->rank_limit == 12);

		/* Running WindowRankPushdown (and full LogicalOptimizer) a second time must be idempotent. */
		auto out2 = wrp.Optimize(std::move(out1));
		auto *cp2 = static_cast<yaap::LogicalCrossProduct *>(
			out2->children[0]->children[0]->children[0].get());
		assert(cp2->children[0]->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		assert(cp2->children[0]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(cp2->children[1]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		assert(cp2->children[1]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_WINDOW);
		assert(cp2->children[1]->children[0]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
	}

	/* 4. #152: PushIntoProjection substitutes single-use non-volatile scalar
	 *    expressions into outer filters when the rewritten filter references only
	 *    one side of an underlying INNER JOIN / CROSS_PRODUCT. */
	{
		auto get_l = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{95}, 9307u, "toast_hot");
		get_l->estimated_cardinality = 240;
		get_l->output_names = {"big_txt"};
		get_l->output_types = {yaap::ColumnTypeInfo{LogicalType::Varchar()}};
		get_l->projected_columns = {yaap::ProjectionIndex{0}};

		auto get_r = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{96}, 9308u, "orders");
		get_r->estimated_cardinality = 240;
		get_r->output_names = {"status"};
		get_r->output_types = {yaap::ColumnTypeInfo{LogicalType::Varchar()}};
		get_r->projected_columns = {yaap::ProjectionIndex{0}};

		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->estimated_cardinality = 57600;
		cp->children.push_back(std::move(get_l));
		cp->children.push_back(std::move(get_r));

		auto scalar_fn = std::make_unique<yaap::BoundFunctionExpression>("phraseto_tsquery");
		scalar_fn->return_type = LogicalType::Varchar();
		scalar_fn->bound_fn.provider = yaap::core::FunctionProviderKind::HOST_ADAPTER;
		scalar_fn->bound_fn.properties.deterministic = false;
		scalar_fn->bound_fn.properties.env_deps = yaap::core::kFuncEnvDepSessionGuc;
		scalar_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{95}, yaap::ProjectionIndex{0}},
			"toast_hot", "big_txt", LogicalType::Varchar()));

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{97});
		proj->estimated_cardinality = 57600;
		proj->output_names = {"c0", "c2"};
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{96}, yaap::ProjectionIndex{0}},
			"orders", "status", LogicalType::Varchar()));
		proj->expressions.push_back(std::move(scalar_fn));
		proj->children.push_back(std::move(cp));

		auto is_not_null = std::make_unique<yaap::BoundFunctionExpression>("IS NOT NULL");
		is_not_null->return_type = LogicalType::Boolean();
		is_not_null->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{97}, yaap::ProjectionIndex{1}},
			"subq", "c2", LogicalType::Varchar()));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(std::move(is_not_null));
		flt->children.push_back(std::move(proj));

		yaap::FilterPushdown fp;
		auto out = fp.Optimize(std::move(flt));
		assert(out && out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
		/* Filter must be pushed onto the left arm (toast_hot) below CROSS_PRODUCT. */
		assert(out->children[0]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		assert(out->children[0]->children[1]->type == yaap::LogicalOperatorType::LOGICAL_GET);
	}
}

void
TestSqlsmithRun51108224250Remediation()
{
	using yaap::core::LogicalType;

	/* #173: PruneUnusedColumnsInPlan inlines a pure column-ref projection over an
	 * uncorrelated JOIN_SEMI(CROSS_PRODUCT(U, C), R), and JoinOrderOptimizer pushes
	 * the uncorrelated SEMI onto the smaller arm so DP joins A with C directly
	 * instead of multiplying U into the join predicate. */
	auto make_str_get = [](size_t tid, const char *name, size_t est) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tid}, static_cast<unsigned int>(9400u + tid), name);
		g->estimated_cardinality = est;
		g->output_names = {"k", "v"};
		g->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Varchar()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
		};
		g->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};
		return g;
	};

	auto get_a = make_str_get(100, "a", 2047);
	auto get_u = make_str_get(101, "u", 240);
	auto get_c = make_str_get(102, "c", 720);
	auto get_r = make_str_get(103, "r", 8);

	auto cp = std::make_unique<yaap::LogicalCrossProduct>();
	cp->estimated_cardinality = 240 * 720;
	cp->children.push_back(std::move(get_u));
	cp->children.push_back(std::move(get_c));

	auto semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
	semi->estimated_cardinality = 34560;
	semi->children.push_back(std::move(cp));
	semi->children.push_back(std::move(get_r));

	auto mid_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{104});
	mid_proj->estimated_cardinality = 34560;
	mid_proj->output_names = {"u_v", "c_k"};
	mid_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{101}, yaap::ProjectionIndex{1}},
		"u", "v", LogicalType::Integer()));
	mid_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{102}, yaap::ProjectionIndex{0}},
		"c", "k", LogicalType::Varchar()));
	mid_proj->children.push_back(std::move(semi));

	auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
	ij->estimated_cardinality = 1000000;
	ij->conditions.push_back(yaap::MakeBoundComparison(
		"=",
		std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{104}, yaap::ProjectionIndex{1}},
			"subq", "c_k", LogicalType::Varchar()),
		std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{100}, yaap::ProjectionIndex{0}},
			"a", "k", LogicalType::Varchar())));
	ij->children.push_back(std::move(get_a));
	ij->children.push_back(std::move(mid_proj));

	auto top = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{105});
	top->output_names = {"u_v", "a_v"};
	top->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{104}, yaap::ProjectionIndex{0}},
		"subq", "u_v", LogicalType::Integer()));
	top->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{100}, yaap::ProjectionIndex{1}},
		"a", "v", LogicalType::Integer()));
	top->children.push_back(std::move(ij));

	yaap::EmptyProjectionElimination epe;
	auto pruned = epe.Optimize(yaap::PruneUnusedColumnsInPlan(std::move(top)));
	assert(pruned && pruned->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
	/* mid_proj (table 104) must have been inlined directly above the SEMI join. */
	assert(pruned->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
	assert(pruned->children[0]->children[1]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);

	yaap::JoinOrderOptimizer jo(nullptr);
	auto reordered = jo.Optimize(std::move(pruned));
	assert(reordered && reordered->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
	/* Top join below projection must be CROSS_PRODUCT separating U (with pushed SEMI)
	 * from INNER_JOIN(A, C). */
	const auto *top_join = reordered->children[0].get();
	assert(top_join->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
	bool found_inner_ac = false;
	bool found_semi_u = false;
	for (const auto &ch : top_join->children)
	{
		if (ch->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
		{
			const auto *cj = static_cast<const yaap::LogicalComparisonJoin *>(ch.get());
			if (cj->join_type == yaap::JOIN_INNER)
				found_inner_ac = true;
			else if (cj->join_type == yaap::JOIN_SEMI)
				found_semi_u = true;
		}
	}
	assert(found_inner_ac && found_semi_u);
}

static void
TestPostPr166ArchitectureCleanupRegressions()
{
	/* 1. 0-key, 0-arg ROW_NUMBER() OVER () over wide scan (col 0 = VARCHAR, col 1 = INT32):
	 *    PhysicalWindow::outputs keeps only [rn] (0 pass-through cols), and PhysicalTableScan
	 *    selects narrow fixed-width column 1 (INT32) instead of wide column 0 (VARCHAR)! */
	{
		auto wide_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{50}, 9550u, "wide_src");
		wide_get->estimated_cardinality = 1000;
		wide_get->output_names = {"wide_toast", "small_id"};
		wide_get->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Varchar()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
		};
		wide_get->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{51});
		win->estimated_cardinality = 1000;
		yaap::WindowExprNode wn;
		wn.function_name = "row_number";
		wn.kind = yaap::WindowFunctionKind::ROW_NUMBER;
		wn.return_type = LogicalType::Bigint();
		wn.output_name = "rn";
		win->function_names.push_back("row_number");
		win->output_names.push_back("rn");
		win->window_exprs.push_back(std::move(wn));
		win->children.push_back(std::move(wide_get));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{52});
		top_proj->estimated_cardinality = 1000;
		top_proj->output_names = {"rn"};
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{51}, yaap::ProjectionIndex{0}},
			"window", "rn", LogicalType::Bigint()));
		top_proj->children.push_back(std::move(win));

		yaap::PhysicalPlanGenerator ppg;
		auto phys = ppg.Plan(std::move(top_proj));
		assert(phys && phys->type == yaap::PhysicalOperatorType::PROJECTION);
		const auto *pwin = static_cast<const yaap::PhysicalWindow *>(phys->children[0].get());
		assert(pwin->outputs.size() == 1);
		assert(pwin->outputs[0].binding.table_index.index == 51);
		const auto *pscan = static_cast<const yaap::PhysicalTableScan *>(pwin->children[0].get());
		assert(pscan->projected_columns.size() == 1);
		assert(pscan->projected_columns[0].index == 1);
		assert(pscan->outputs.size() == 1 && pscan->outputs[0].logical_type.id == LogicalTypeId::INTEGER);
	}

	/* 2. Stateless FilterPushdown reuse across independent plans (no leaked ancestor_referenced_tables_):
	 *    First run on a bare positional scan referencing table 70, then reuse the SAME FilterPushdown
	 *    instance on a plan where JOIN_SINGLE produces table 70 unused above inner projection — the
	 *    second call must still push the filter through inner projection cleanly! */
	{
		yaap::SingleJoinPlacement shared_fp;

		auto pos_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{70}, 9570u, "pos_t");
		pos_get->estimated_cardinality = 10;
		pos_get->output_names = {"k"};
		pos_get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		pos_get->projected_columns = {yaap::ProjectionIndex{0}};
		auto pos_out = shared_fp.Optimize(std::move(pos_get));
		assert(pos_out && pos_out->type == yaap::LogicalOperatorType::LOGICAL_GET);

		auto base = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{60}, 9560u, "base_t");
		base->estimated_cardinality = 100;
		base->output_names = {"b0"};
		base->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base->projected_columns = {yaap::ProjectionIndex{0}};

		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{61});
		inner_proj->estimated_cardinality = 100;
		inner_proj->output_names = {"p0"};
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{60}, yaap::ProjectionIndex{0}},
			"base_t", "b0", LogicalType::Integer()));
		inner_proj->children.push_back(std::move(base));

		auto sq_dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{69});
		sq_dummy->estimated_cardinality = 1;
		auto sq_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{70});
		sq_proj->estimated_cardinality = 1;
		sq_proj->output_names = {"s0"};
		sq_proj->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5")));
		sq_proj->children.push_back(std::move(sq_dummy));

		auto single = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		single->estimated_cardinality = 100;
		single->children.push_back(std::move(inner_proj));
		single->children.push_back(std::move(sq_proj));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{61}, yaap::ProjectionIndex{0}},
				"p", "p0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{70}, yaap::ProjectionIndex{0}},
				"sq", "s0", LogicalType::Integer())));
		flt->children.push_back(std::move(single));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{71});
		top_proj->output_names = {"p0"};
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{61}, yaap::ProjectionIndex{0}},
			"p", "p0", LogicalType::Integer()));
		top_proj->children.push_back(std::move(flt));

		auto reused_out = shared_fp.Optimize(std::move(top_proj));
		assert(reused_out && reused_out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		/* Filter + JOIN_SINGLE must push below inner_proj (table 61)! */
		assert(reused_out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(static_cast<const yaap::LogicalProjection *>(reused_out->children[0].get())->table_index.index == 61);
	}

	/* 4. Pre-Rewrite PushSelectiveSemiJoinsDown must prune dangling semi references
	 *    before destructive DP Rewrite() frees the original JOIN_SEMI node, and
	 *    generalized InlinePassThroughProjections must inline derived-table
	 *    projections over FILTER -> CROSS_PRODUCT subtrees as well. */
	{
		using yaap::core::LogicalType;
		auto make_int_get = [](size_t tid, const char *name, size_t est) {
			auto g = std::make_unique<yaap::LogicalGet>(
				yaap::TableIndex{tid},
				static_cast<unsigned int>(9600u + tid), name);
			g->estimated_cardinality = est;
			g->output_names = {"k", "v"};
			g->output_types = {
				yaap::ColumnTypeInfo{LogicalType::Integer()},
				yaap::ColumnTypeInfo{LogicalType::Integer()},
			};
			g->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};
			return g;
		};

		auto g_a = make_int_get(120, "a", 1000);
		auto g_b = make_int_get(121, "b", 50);
		auto g_c = make_int_get(122, "c", 500);
		auto g_s = make_int_get(123, "s", 5);

		auto cp_bc = std::make_unique<yaap::LogicalCrossProduct>();
		cp_bc->estimated_cardinality = 50 * 500;
		cp_bc->children.push_back(std::move(g_b));
		cp_bc->children.push_back(std::move(g_c));

		auto flt_bc = std::make_unique<yaap::LogicalFilter>();
		flt_bc->estimated_cardinality = 25000;
		flt_bc->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{121}, yaap::ProjectionIndex{1}},
				"b", "v", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(
				yaap::core::Value::Integer(0, "0"))));
		flt_bc->children.push_back(std::move(cp_bc));

		auto subq_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{124});
		subq_proj->estimated_cardinality = 25000;
		subq_proj->output_names = {"b_k", "c_k"};
		subq_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{121}, yaap::ProjectionIndex{0}},
			"b", "k", LogicalType::Integer()));
		subq_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{122}, yaap::ProjectionIndex{0}},
			"c", "k", LogicalType::Integer()));
		subq_proj->children.push_back(std::move(flt_bc));

		auto semi = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
		semi->estimated_cardinality = 2500;
		semi->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{124}, yaap::ProjectionIndex{0}},
				"sub", "b_k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{123}, yaap::ProjectionIndex{0}},
				"s", "k", LogicalType::Integer())));
		semi->children.push_back(std::move(subq_proj));
		semi->children.push_back(std::move(g_s));

		auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij->estimated_cardinality = 50000;
		ij->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{120}, yaap::ProjectionIndex{0}},
				"a", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{124}, yaap::ProjectionIndex{1}},
				"sub", "c_k", LogicalType::Integer())));
		ij->children.push_back(std::move(g_a));
		ij->children.push_back(std::move(semi));

		auto top = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{125});
		top->output_names = {"a_k", "b_k"};
		top->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{120}, yaap::ProjectionIndex{0}},
			"a", "k", LogicalType::Integer()));
		top->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{124}, yaap::ProjectionIndex{0}},
			"sub", "b_k", LogicalType::Integer()));
		top->children.push_back(std::move(ij));

		yaap::EmptyProjectionElimination epe;
		auto pruned = epe.Optimize(yaap::PruneUnusedColumnsInPlan(std::move(top)));
		/* subq_proj (table 124) over FILTER -> CROSS_PRODUCT must be inlined! */
		std::set<yaap::BindingKey> surviving_refs;
		yaap::CollectSubtreeBindings(pruned.get(), surviving_refs);
		for (const auto &bk : surviving_refs)
			assert(bk.first != 124u);

		yaap::JoinOrderOptimizer jo(nullptr);
		auto reordered = jo.Optimize(std::move(pruned));
		assert(reordered && reordered->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		/* The A.k = C.k equality condition on JOIN_INNER must never be wiped out! */
		bool found_ac_eq = false;
		auto walk_joins = [&](auto &&self, const yaap::LogicalOperator *node) -> void {
			if (!node)
				return;
			if (node->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
			{
				const auto *cj = static_cast<const yaap::LogicalComparisonJoin *>(node);
				if (cj->join_type == yaap::JOIN_INNER && !cj->conditions.empty())
					found_ac_eq = true;
			}
			for (const auto &ch : node->children)
				self(self, ch.get());
		};
		walk_joins(walk_joins, reordered.get());
		assert(found_ac_eq);
	}

	/* 5. PushUnorderedLimitsThroughSingleJoins pushes LIMIT K (offset 0) through
	 *    1-to-1 projections onto the outer input of uncorrelated JOIN_SINGLE. */
	{
		using yaap::core::LogicalType;
		using yaap::core::Value;
		auto outer_get = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{130}, 9730u, "big_outer");
		outer_get->estimated_cardinality = 1200000;
		outer_get->output_names = {"id"};
		outer_get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		outer_get->projected_columns = {yaap::ProjectionIndex{0}};

		auto scalar_dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{131});
		scalar_dummy->estimated_cardinality = 1;
		auto scalar_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{132});
		scalar_proj->estimated_cardinality = 1;
		scalar_proj->output_names = {"s"};
		scalar_proj->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")));
		scalar_proj->children.push_back(std::move(scalar_dummy));

		auto single = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		single->estimated_cardinality = 1200000;
		single->children.push_back(std::move(outer_get));
		single->children.push_back(std::move(scalar_proj));

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{133});
		proj->estimated_cardinality = 1200000;
		proj->output_names = {"id", "s"};
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{130}, yaap::ProjectionIndex{0}},
			"big_outer", "id", LogicalType::Integer()));
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{132}, yaap::ProjectionIndex{0}},
			"sq", "s", LogicalType::Integer()));
		proj->children.push_back(std::move(single));

		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->estimated_cardinality = 25;
		lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(
			Value::Bigint(25, "25"));
		lim->children.push_back(std::move(proj));

		std::unique_ptr<yaap::LogicalOperator> root = std::move(lim);
		yaap::LimitPushdown lp;
		root = lp.Optimize(std::move(root));
		assert(root && root->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(root->estimated_cardinality == 25);
		assert(root->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(root->children[0]->estimated_cardinality == 25);
		assert(root->children[0]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		assert(root->children[0]->children[0]->estimated_cardinality == 25);
	}
}

void
TestSingleResponsibilityOptimizerPassDecoupling()
{
	using yaap::core::LogicalType;
	using yaap::core::Value;

	auto make_get = [](size_t tid, const char *name) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tid}, static_cast<unsigned>(9800u + tid), name);
		g->estimated_cardinality = 50;
		g->output_names = {"k"};
		g->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		g->projected_columns = {yaap::ProjectionIndex{0}};
		return g;
	};

	/* 1. OuterJoinSimplification reduces JOIN_LEFT through intermediate Projection
	 *    and upper JOIN_INNER condition, and reduces JOIN_FULL one-sidedly. */
	{
		auto lj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
		lj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"a", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"b", "k", LogicalType::Integer())));
		lj->children.push_back(make_get(1, "a"));
		lj->children.push_back(make_get(2, "b"));

		auto mid_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{10});
		mid_proj->output_names = {"ak", "bk"};
		mid_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"a", "k", LogicalType::Integer()));
		mid_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"b", "k", LogicalType::Integer()));
		mid_proj->children.push_back(std::move(lj));

		auto upper_ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		upper_ij->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{1}},
				"p", "bk", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"c", "k", LogicalType::Integer())));
		upper_ij->children.push_back(std::move(mid_proj));
		upper_ij->children.push_back(make_get(3, "c"));

		yaap::OuterJoinSimplification ojs;
		auto out = ojs.Optimize(std::move(upper_ij));
		assert(out && out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *inner_j =
			static_cast<const yaap::LogicalComparisonJoin *>(out->children[0]->children[0].get());
		assert(inner_j->join_type == yaap::JOIN_INNER);

		auto fj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_FULL);
		fj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{4}, yaap::ProjectionIndex{0}},
				"l", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{5}, yaap::ProjectionIndex{0}},
				"r", "k", LogicalType::Integer())));
		fj->children.push_back(make_get(4, "l"));
		fj->children.push_back(make_get(5, "r"));
		auto fj_flt = std::make_unique<yaap::LogicalFilter>();
		fj_flt->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{5}, yaap::ProjectionIndex{0}},
				"r", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));
		fj_flt->children.push_back(std::move(fj));
		auto fj_out = ojs.Optimize(std::move(fj_flt));
		assert(fj_out && fj_out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const yaap::LogicalComparisonJoin *>(fj_out->children[0].get())->join_type ==
			   yaap::JOIN_RIGHT);
	}

	/* 2. EmptyResultPullup eliminates a statically false UNION ALL branch. */
	{
		auto b0 = make_get(20, "u0");
		auto f0 = std::make_unique<yaap::LogicalFilter>();
		f0->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));
		f0->children.push_back(std::move(b0));

		auto b1 = make_get(21, "u1");
		auto setop = std::make_unique<yaap::LogicalSetOperation>(
			yaap::TableIndex{22}, yaap::SetOperationType::UNION, /*all=*/true);
		setop->output_names = {"k"};
		setop->children.push_back(std::move(f0));
		setop->children.push_back(std::move(b1));

		yaap::EmptyResultPullup erp;
		auto out = erp.Optimize(std::move(setop));
		assert(out && out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(static_cast<const yaap::LogicalProjection *>(out.get())->table_index.index == 22);
		assert(out->children.size() == 1 &&
			   out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
	}

	/* 3. PredicatePropagation derives RHS constant filter across JOIN_LEFT. */
	{
		auto l = make_get(30, "l");
		l->filters.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{30}, yaap::ProjectionIndex{0}},
				"l", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(42, "42"))));
		auto r = make_get(31, "r");
		auto lj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
		lj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{30}, yaap::ProjectionIndex{0}},
				"l", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{31}, yaap::ProjectionIndex{0}},
				"r", "k", LogicalType::Integer())));
		lj->children.push_back(std::move(l));
		lj->children.push_back(std::move(r));

		yaap::PredicatePropagation pp;
		auto out = pp.Optimize(std::move(lj));
		assert(out && out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(out->children[1]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
	}

	/* 4. PhysicalPlanNormalizer lowers non-key '=' predicates on null_keys_match
	 *    PhysicalHashJoin into explicit IS NOT DISTINCT FROM expressions while
	 *    keeping cross-side hash keys as BOUND_FUNCTION("="). */
	{
		auto gl = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{40}, 9840u, "l");
		gl->estimated_cardinality = 100;
		gl->output_names = {"k", "v"};
		gl->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
		};
		gl->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto gr = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{41}, 9841u, "r");
		gr->estimated_cardinality = 20;
		gr->output_names = {"k"};
		gr->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		gr->projected_columns = {yaap::ProjectionIndex{0}};

		auto aj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_ANTI);
		aj->estimated_cardinality = 80;
		aj->null_keys_match = true;
		aj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{40}, yaap::ProjectionIndex{0}},
				"l", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{41}, yaap::ProjectionIndex{0}},
				"r", "k", LogicalType::Integer())));
		aj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{40}, yaap::ProjectionIndex{1}},
				"l", "v", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()))));
		aj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{40}, yaap::ProjectionIndex{0}},
				"l", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{40}, yaap::ProjectionIndex{1}},
				"l", "v", LogicalType::Integer())));
		aj->children.push_back(std::move(gl));
		aj->children.push_back(std::move(gr));

		yaap::PhysicalPlanGenerator ppg;
		auto phys = ppg.Plan(std::move(aj));
		assert(phys && phys->type == yaap::PhysicalOperatorType::HASH_JOIN);
		const auto *hj = static_cast<const yaap::PhysicalHashJoin *>(phys.get());
		assert(hj->conditions.size() == 3);
		assert(hj->conditions[0]->type == yaap::ExpressionType::BOUND_FUNCTION &&
			   static_cast<const yaap::BoundFunctionExpression *>(hj->conditions[0])->function_name == "=");
		assert(hj->conditions[1]->type == yaap::ExpressionType::BOUND_FUNCTION &&
			   static_cast<const yaap::BoundFunctionExpression *>(hj->conditions[1])->function_name == "is_null");
		assert(hj->conditions[2]->type == yaap::ExpressionType::BOUND_CASE);
	}
}

static void
TestRound2HostBoundaryAndTypedSemanticsInvariants()
{
	const auto &freg = FunctionRegistry::Instance();

	/* 1. Value::FromText binary canonicalization matches typed constructors on Equals() & Hash(). */
	{
		const Value bt = Value::FromText(LogicalType::Boolean(), "true");
		const Value bf = Value::FromText(LogicalType::Boolean(), "f");
		assert(bt.HasInt64() && bt.GetInt64() == 1 && bt.Equals(Value::Boolean(true)));
		assert(bt.Hash() == Value::Boolean(true).Hash());
		assert(bf.HasInt64() && bf.GetInt64() == 0 && bf.Equals(Value::Boolean(false)));
		assert(bf.Hash() == Value::Boolean(false).Hash());

		const Value i32 = Value::FromText(LogicalType::Integer(), " -42 ");
		assert(i32.HasInt64() && i32.GetInt64() == -42 && i32.Equals(Value::Integer(-42)));
		assert(i32.Hash() == Value::Integer(-42).Hash());

		const Value u32 = Value::FromText(LogicalType::UInteger(), "4000000000");
		assert(u32.HasInt64() && u32.Equals(Value::UInteger(4000000000U)));
		assert(u32.Hash() == Value::UInteger(4000000000U).Hash());

		const Value d64 = Value::FromText(LogicalType::Double(), "3.5");
		assert(d64.HasFloat64() && d64.Equals(Value::Double(3.5)));
		assert(d64.Hash() == Value::Double(3.5).Hash());

		const Value dnan = Value::FromText(LogicalType::Double(), "NaN");
		assert(dnan.HasFloat64() &&
			   dnan.Equals(Value::Double(std::numeric_limits<double>::quiet_NaN())));
	}

	/* 2. Typed IsFunctionNonStrict, IsBoundCastLikeFunction, and TryEvalStaticBool3Val. */
	{
		auto cmp_lt = std::make_unique<yaap::BoundFunctionExpression>("<");
		cmp_lt->return_type = LogicalType::Boolean();
		cmp_lt->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "<",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::LT));
		cmp_lt->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1)));
		cmp_lt->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(2)));
		assert(!yaap::IsFunctionNonStrict(cmp_lt.get()));

		auto cmp_dist = std::make_unique<yaap::BoundFunctionExpression>("is_distinct");
		cmp_dist->return_type = LogicalType::Boolean();
		cmp_dist->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "is_distinct",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::IS_DISTINCT));
		cmp_dist->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1)));
		cmp_dist->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		assert(yaap::IsFunctionNonStrict(cmp_dist.get()));

		BoundFunction host_nonstrict;
		host_nonstrict.provider = FunctionProviderKind::HOST_ADAPTER;
		host_nonstrict.host_payload = {1};
		host_nonstrict.signature.name = "custom_nonstrict";
		host_nonstrict.signature.arg_types = {LogicalType::Integer()};
		host_nonstrict.signature.return_type = LogicalType::Integer();
		host_nonstrict.properties.default_null_behavior = false;
		auto host_fn = std::make_unique<yaap::BoundFunctionExpression>("custom_nonstrict");
		host_fn->bound_fn = host_nonstrict;
		host_fn->return_type = LogicalType::Integer();
		host_fn->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		assert(yaap::IsFunctionNonStrict(host_fn.get()));

		auto typed_cast_fn = std::make_unique<yaap::BoundFunctionExpression>("any_host_cast_alias");
		typed_cast_fn->return_type = LogicalType::Bigint();
		typed_cast_fn->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToInt, "cast_i32_i64",
			{LogicalType::Integer()}, LogicalType::Bigint());
		typed_cast_fn->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7)));
		assert(IsBoundCastLikeFunction(typed_cast_fn.get()));
		assert(IsTransparentCastExprNode(typed_cast_fn.get()));

		/* Static 3-valued boolean short-circuit: FALSE AND <deterministic col_ref> -> FALSE */
		auto and_short = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
		and_short->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));
		and_short->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"t", "b", LogicalType::Boolean()));
		bool is_null = true, val = true;
		assert(yaap::TryEvalStaticBool3Val(and_short.get(), is_null, val));
		assert(!is_null && !val);
	}

	/* 3. OnetimeGateExtraction owns LogicalDummyScan gate extraction separately from SingleJoinPlacement. */
	{
		size_t next_tid = 10;
		yaap::OnetimeGateExtraction oge(&next_tid);
		yaap::SingleJoinPlacement sjp;
		assert(oge.Pass() == yaap::OptimizerPass::ONETIME_GATE_EXTRACTION);
		assert(sjp.Pass() == yaap::OptimizerPass::SINGLE_JOIN_PLACEMENT);

		auto base = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 9951u, "gate_base");
		base->SetBaseCardinality(100);
		base->output_names = {"x"};
		base->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base->projected_columns = {yaap::ProjectionIndex{0}};

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});
		proj->estimated_cardinality = 100;
		proj->output_names = {"c_zero", "x"};
		proj->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0)));
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"gate_base", "x", LogicalType::Integer()));
		proj->children.push_back(std::move(base));

		auto throw_div = std::make_unique<yaap::BoundFunctionExpression>("/");
		throw_div->return_type = LogicalType::Integer();
		throw_div->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		throw_div->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1)));
		throw_div->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"proj", "c_zero", LogicalType::Integer()));
		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->estimated_cardinality = 100;
		flt->expressions.push_back(yaap::MakeBoundComparison(
			">", std::move(throw_div),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0))));
		flt->children.push_back(std::move(proj));

		auto gated = oge.Optimize(std::move(flt));
		assert(gated && gated->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(gated->children.size() == 1 &&
			   gated->children[0]->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
		assert(next_tid > 10);
	}

	/* 4. ForceSubtreeScansEmpty & OnetimeGateExtraction handle VALUES and DUMMY leaves on empty base. */
	{
		/* 4a. ForceSubtreeScansEmpty(false) clears LogicalValues::rows and gates LogicalDummyScan. */
		auto vals = std::make_unique<yaap::LogicalValues>(yaap::TableIndex{30});
		vals->output_names = {"z"};
		vals->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		std::vector<std::unique_ptr<yaap::Expression>> row0;
		row0.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0)));
		vals->rows.push_back(std::move(row0));
		yaap::ForceSubtreeScansEmpty(vals.get(), /*preserve_limit_barrier=*/false);
		assert(vals->rows.empty());
		assert(vals->estimated_cardinality == 0);

		auto dummy_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{31});
		dummy_proj->output_names = {"v"};
		dummy_proj->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1)));
		dummy_proj->children.push_back(std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{32}));
		yaap::ForceSubtreeScansEmpty(dummy_proj.get(), /*preserve_limit_barrier=*/false);
		assert(dummy_proj->children.size() == 1 &&
			   dummy_proj->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);

		/* 4b. Unreferenced extracted JOIN_SINGLE over VALUES on statically empty base is dropped. */
		auto make_empty_base_with_values_single = [&](bool reference_single_in_proj) {
			auto base = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{40}, 9952u, "base_t");
			base->SetBaseCardinality(100);
			base->output_names = {"id"};
			base->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			base->projected_columns = {yaap::ProjectionIndex{0}};

			auto rhs_vals = std::make_unique<yaap::LogicalValues>(yaap::TableIndex{41});
			rhs_vals->output_names = {"z"};
			rhs_vals->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
			for (int v : {0, 1})
			{
				std::vector<std::unique_ptr<yaap::Expression>> r;
				r.push_back(std::make_unique<yaap::BoundConstantExpression>(Value::Integer(v)));
				rhs_vals->rows.push_back(std::move(r));
			}

			auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
			sj->children.push_back(std::move(base));
			sj->children.push_back(std::move(rhs_vals));

			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{40}, yaap::ProjectionIndex{0}},
					"base_t", "id", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1))));
			flt->expressions.push_back(yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{40}, yaap::ProjectionIndex{0}},
					"base_t", "id", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(2))));
			flt->expressions.push_back(yaap::MakeBoundComparison(
				">",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{41}, yaap::ProjectionIndex{0}},
					"v", "z", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0))));
			flt->children.push_back(std::move(sj));

			auto top = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{42});
			top->output_names = {"id"};
			top->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{40}, yaap::ProjectionIndex{0}},
				"base_t", "id", LogicalType::Integer()));
			if (reference_single_in_proj)
			{
				top->output_names.push_back("z");
				top->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{41}, yaap::ProjectionIndex{0}},
					"v", "z", LogicalType::Integer()));
			}
			top->children.push_back(std::move(flt));
			return top;
		};

		size_t tid_unreferenced = 50;
		yaap::OnetimeGateExtraction oge_unref(&tid_unreferenced);
		auto out_unref = oge_unref.Optimize(make_empty_base_with_values_single(false));
		assert(out_unref && out_unref->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(out_unref->children.size() == 1 &&
			   out_unref->children[0]->type != yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);

		/* 4c. Referenced extracted JOIN_SINGLE keeps CROSS_PRODUCT but clears VALUES rows. */
		size_t tid_referenced = 60;
		yaap::OnetimeGateExtraction oge_ref(&tid_referenced);
		auto out_ref = oge_ref.Optimize(make_empty_base_with_values_single(true));
		assert(out_ref && out_ref->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(out_ref->children.size() == 1 &&
			   out_ref->children[0]->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
		bool found_values = false;
		std::function<void(const yaap::LogicalOperator *)> check_vals =
			[&](const yaap::LogicalOperator *n) {
				if (!n)
					return;
				if (n->type == yaap::LogicalOperatorType::LOGICAL_VALUES)
				{
					found_values = true;
					assert(static_cast<const yaap::LogicalValues *>(n)->rows.empty());
				}
				for (const auto &c : n->children)
					check_vals(c.get());
			};
		check_vals(out_ref->children[0]->children[1].get());
		assert(found_values);
	}
}

static void
TestVarNumericCompareAndHash()
{
	using yaap::core::CompareVarNumericBytes;
	using yaap::core::HashVarNumericBytes;
	using yaap::core::IsVarNumericNaNBytes;

	auto make_short = [](uint16_t header, std::initializer_list<uint16_t> digits) {
		std::string b(2 + digits.size() * 2, '\0');
		std::memcpy(&b[0], &header, 2);
		size_t off = 2;
		for (uint16_t d : digits)
		{
			std::memcpy(&b[off], &d, 2);
			off += 2;
		}
		return b;
	};

	const std::string pos_1_2   = make_short(static_cast<uint16_t>(0x8000u | (1u << 7) | 0u), {1, 2000});
	const std::string pos_1_200 = make_short(static_cast<uint16_t>(0x8000u | (3u << 7) | 0u), {1, 2000, 0});
	const std::string pos_zero  = make_short(static_cast<uint16_t>(0x8000u | (2u << 7) | 0u), {});
	const std::string neg_zero  = make_short(static_cast<uint16_t>(0x8000u | 0x2000u | (4u << 7) | 0u), {0});
	const std::string neg_5     = make_short(static_cast<uint16_t>(0x8000u | 0x2000u | 0u), {5});
	const std::string nan_v     = make_short(0xC000u, {});
	const std::string pinf_v    = make_short(0xD000u, {});
	const std::string ninf_v    = make_short(0xF000u, {});

	if (CompareVarNumericBytes(pos_1_2.data(), pos_1_2.size(), pos_1_200.data(), pos_1_200.size()) != 0 ||
		HashVarNumericBytes(pos_1_2.data(), pos_1_2.size()) != HashVarNumericBytes(pos_1_200.data(), pos_1_200.size()))
		throw std::runtime_error("VarNumeric 1.2 vs 1.200 equality/hash failed");
	if (CompareVarNumericBytes(pos_zero.data(), pos_zero.size(), neg_zero.data(), neg_zero.size()) != 0 ||
		HashVarNumericBytes(pos_zero.data(), pos_zero.size()) != HashVarNumericBytes(neg_zero.data(), neg_zero.size()))
		throw std::runtime_error("VarNumeric +0 vs -0 equality/hash failed");
	if (!(CompareVarNumericBytes(ninf_v.data(), ninf_v.size(), neg_5.data(), neg_5.size()) < 0 &&
		  CompareVarNumericBytes(neg_5.data(), neg_5.size(), pos_zero.data(), pos_zero.size()) < 0 &&
		  CompareVarNumericBytes(pos_zero.data(), pos_zero.size(), pos_1_2.data(), pos_1_2.size()) < 0 &&
		  CompareVarNumericBytes(pos_1_2.data(), pos_1_2.size(), pinf_v.data(), pinf_v.size()) < 0 &&
		  CompareVarNumericBytes(pinf_v.data(), pinf_v.size(), nan_v.data(), nan_v.size()) < 0 &&
		  CompareVarNumericBytes(nan_v.data(), nan_v.size(), nan_v.data(), nan_v.size()) == 0 &&
		  IsVarNumericNaNBytes(nan_v.data(), nan_v.size()) &&
		  !IsVarNumericNaNBytes(pinf_v.data(), pinf_v.size())))
		throw std::runtime_error("VarNumeric total ordering / NaN check failed");
}

static void
TestStandaloneExecutorCompilerWithoutPgHeaders()
{
	/*
	 * End-to-end pure-C++ pipeline compiler verification (compiled with
	 * yaap_core_cpp_args, ZERO PostgreSQL headers and ZERO backend process):
	 *   SELECT region, COUNT(*), SUM(amount)
	 *   FROM sales
	 *   WHERE qty > 5 AND amount > $1
	 *   GROUP BY region
	 *   ORDER BY region ASC NULLS LAST
	 *   LIMIT 10
	 */
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const LogicalType dec12_2 = LogicalType::Decimal(12, 2);
	const LogicalType dec38_2 = LogicalType::Decimal(38, 2);

	auto scan = std::make_unique<yaap::LogicalGet>(
		yaap::TableIndex{1}, 42001u, "sales");
	scan->SetBaseCardinality(50000);
	scan->output_names = {"region", "qty", "amount"};
	scan->output_types = {
		yaap::ColumnTypeInfo{LogicalType::Varchar()},
		yaap::ColumnTypeInfo{LogicalType::Integer()},
		yaap::ColumnTypeInfo{dec12_2},
	};
	scan->projected_columns = {
		yaap::ProjectionIndex{0},
		yaap::ProjectionIndex{1},
		yaap::ProjectionIndex{2},
	};

	auto qty_gt = yaap::MakeBoundComparison(
		">",
		std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"sales", "qty", LogicalType::Integer()),
		std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5")));
	qty_gt->bound_fn = freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpI32, ">",
		{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
		KernelBindData::Cmp(CmpKind::GT));

	auto amt_gt_param = yaap::MakeBoundComparison(
		">",
		std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}},
			"sales", "amount", dec12_2),
		std::make_unique<yaap::BoundParamExpression>(
			1, 1700u, -1, 0u, "$1", dec12_2));
	amt_gt_param->bound_fn = freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpDec, ">",
		{dec12_2, dec12_2}, LogicalType::Boolean(),
		KernelBindData::Cmp(CmpKind::GT));

	auto flt = std::make_unique<yaap::LogicalFilter>();
	flt->expressions.push_back(std::move(qty_gt));
	flt->expressions.push_back(std::move(amt_gt_param));
	flt->children.push_back(std::move(scan));

	const auto cnt_fn = AggregateRegistry::Instance().Resolve(
		"count", {}, true, LogicalType::Bigint());
	const auto sum_fn = AggregateRegistry::Instance().Resolve(
		"sum", {dec12_2}, false, dec38_2);

	auto agg = std::make_unique<yaap::LogicalAggregate>(
		yaap::TableIndex{2}, yaap::TableIndex{3});
	agg->group_names = {"region"};
	agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
		"sales", "region", LogicalType::Varchar()));
	agg->aggregate_names = {"cnt", "total_amt"};
	agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
		"count", cnt_fn, false, LogicalType::Bigint()));
	auto sum_expr = std::make_unique<yaap::BoundAggregateExpression>(
		"sum", sum_fn, false, dec38_2);
	sum_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}},
		"sales", "amount", dec12_2));
	agg->expressions.push_back(std::move(sum_expr));
	agg->children.push_back(std::move(flt));

	auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{4});
	proj->output_names = {"region", "cnt", "total_amt"};
	proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
		"grp", "region", LogicalType::Varchar()));
	proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
		"agg", "cnt", LogicalType::Bigint()));
	proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{1}},
		"agg", "total_amt", dec38_2));
	proj->children.push_back(std::move(agg));

	auto ord = std::make_unique<yaap::LogicalOrder>();
	ord->orders.push_back(yaap::OrderByNode{
		std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{4}, yaap::ProjectionIndex{0}},
			"proj", "region", LogicalType::Varchar()),
		/*is_asc=*/true,
		/*nulls_first=*/false});
	ord->children.push_back(std::move(proj));

	auto lim = std::make_unique<yaap::LogicalLimit>();
	lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(
		Value::Bigint(10, "10"));
	lim->children.push_back(std::move(ord));

	yaap::LogicalPlanner normalizer;
	yaap::LogicalOptimizer optimizer;
	auto logical = optimizer.Optimize(normalizer.Normalize(std::move(lim)));
	assert(logical != nullptr);

	yaap::PhysicalPlanner phys_planner;
	auto phys = phys_planner.CreatePlan(std::move(logical), nullptr);
	assert(phys && !phys.Empty());
	yaap::NormalizePhysicalPlan(*phys.root);

	static_assert(std::is_move_constructible_v<yaap::core::TypeRegistry> &&
	              std::is_move_assignable_v<yaap::core::TypeRegistry> &&
	              !std::is_copy_constructible_v<yaap::core::TypeRegistry> &&
	              !std::is_copy_assignable_v<yaap::core::TypeRegistry>,
	              "TypeRegistry must be move-only");
	static_assert(std::is_move_constructible_v<yaap::PhysicalPlan> &&
	              std::is_move_assignable_v<yaap::PhysicalPlan> &&
	              !std::is_copy_constructible_v<yaap::PhysicalPlan>,
	              "PhysicalPlan must be move-only");

	pg_yaap::OptimizerPlanBundle bundle;
	bundle.physical_plan = std::move(phys);
	assert(phys.Empty());
	assert(!bundle.physical_plan.Empty());

	std::string fail_reason;
	assert(pg_yaap::PreCompileOptimizerPlan(bundle, &fail_reason));
	assert(fail_reason.empty());
	assert(bundle.precompiled_cache != nullptr);

	const std::string explain_text = pg_yaap::DescribeOptimizerPlan(bundle);
	assert(!explain_text.empty());

	std::vector<RuntimeParamSpec> param_specs;
	FrozenCompiledPlan frozen = pg_yaap::CompileOptimizerPlan(
		bundle,
		/*runtime_resolver=*/nullptr,
		param_specs,
		&fail_reason);
	assert(!frozen.empty());
	assert(fail_reason.empty());
	assert(param_specs.size() == 1 && param_specs[0].param_id_or_op == 1u);

	/* Relocate frozen image and destroy bundle before inspecting arena slices */
	FrozenCompiledPlan relocated = frozen.Clone();
	bundle = pg_yaap::OptimizerPlanBundle{};
	frozen = FrozenCompiledPlan{};

	const void *base = relocated.data();
	const uint32_t total_bytes = relocated.size();
	assert(total_bytes > sizeof(pg_yaap::pipeline::CompiledPlanHeader));
	const auto *hdr = static_cast<const pg_yaap::pipeline::CompiledPlanHeader *>(base);
	assert(hdr->magic == kCompiledPlanMagic);
	assert(hdr->binary_abi_tag == pg_yaap::pipeline::kCompiledPlanBinaryAbiTag);
	assert(hdr->total_bytes == total_bytes);
	assert(hdr->num_pipelines >= 2);
	assert(hdr->num_meta_pipelines >= 1);
	assert(hdr->num_events >= 2);
	assert(hdr->num_stages >= 4);

	const auto *pipelines = hdr->pipelines.Resolve(base, total_bytes);
	const auto *meta_pipelines = hdr->meta_pipelines.Resolve(base, total_bytes);
	const auto *events = hdr->events.Resolve(base, total_bytes);
	const auto *stages = hdr->stages.Resolve(base, total_bytes);
	assert(pipelines != nullptr && meta_pipelines != nullptr &&
		   events != nullptr && stages != nullptr);

	bool saw_seq_scan = false;
	bool saw_hash_agg = false;
	bool saw_sort_or_topn = false;
	bool saw_output = false;
	for (uint32_t i = 0; i < hdr->num_stages; ++i)
	{
		const auto &st = stages[i];
		switch (st.kind)
		{
			case pg_yaap::pipeline::OpKind::SEQ_SCAN:
			{
				saw_seq_scan = true;
				assert(st.body.seq_scan.relid == 42001u);
				const auto *sc = pg_yaap::pipeline::ResolveArenaSchema(
					base, total_bytes, st.body.seq_scan.output_schema);
				assert(sc != nullptr && sc->n_columns >= 2);
				break;
			}
			case pg_yaap::pipeline::OpKind::HASH_AGGREGATE:
			case pg_yaap::pipeline::OpKind::PERFECT_HASH_AGGREGATE:
			{
				saw_hash_agg = true;
				const auto *lay = pg_yaap::pipeline::ResolveArenaLayout(
					base, total_bytes, st.body.hash_agg.layout);
				assert(lay != nullptr && lay->column_count == 1 && lay->aggregate_count == 2);
				break;
			}
			case pg_yaap::pipeline::OpKind::TOP_N:
			case pg_yaap::pipeline::OpKind::ORDER:
				saw_sort_or_topn = true;
				break;
			case pg_yaap::pipeline::OpKind::OUTPUT:
			{
				saw_output = true;
				const auto *sc = pg_yaap::pipeline::ResolveArenaSchema(
					base, total_bytes, st.body.output.input_schema);
				assert(sc != nullptr && sc->n_columns == 3);
				break;
			}
			default:
				break;
		}
	}
	assert(saw_seq_scan && saw_hash_agg && saw_sort_or_topn && saw_output);

	/* FETCH FIRST 0 ROWS WITH TIES: eliding ORDER_BY under static LIMIT 0 must clear
	 * PhysicalLimit::with_ties so host capability validation does not reject a
	 * standalone PhysicalLimit(with_ties=true) without an ORDER_BY child. */
	{
		auto g0 = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 42002u, "t_ties0");
		g0->SetBaseCardinality(16);
		g0->output_names = {"id", "val"};
		g0->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Bigint()},
		};
		g0->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

		auto ord0 = std::make_unique<yaap::LogicalOrder>();
		ord0->orders.push_back(yaap::OrderByNode{
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
				"t_ties0", "val", LogicalType::Bigint()),
			/*ascending=*/true,
			/*nulls_first=*/false});
		ord0->children.push_back(std::move(g0));

		auto lim0 = std::make_unique<yaap::LogicalLimit>();
		lim0->limit_with_ties = true;
		lim0->limit_count =
			std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(0, "0"));
		lim0->children.push_back(std::move(ord0));

		yaap::PhysicalPlanner planner0;
		auto phys0 = planner0.CreatePlan(std::move(lim0), nullptr);
		assert(phys0 && phys0.root->type == yaap::PhysicalOperatorType::LIMIT);
		const auto &plim0 = static_cast<const yaap::PhysicalLimit &>(*phys0.root);
		assert(!plim0.with_ties);
		assert(plim0.children.size() == 1 && plim0.children[0] != nullptr &&
		       plim0.children[0]->type == yaap::PhysicalOperatorType::TABLE_SCAN);

		pg_yaap::OptimizerPlanBundle bundle0;
		bundle0.physical_plan = std::move(phys0);
		std::string fail0;
		assert(pg_yaap::PreCompileOptimizerPlan(bundle0, &fail0));
		assert(fail0.empty() && bundle0.precompiled_cache != nullptr);
	}
}

static void
TestAggregateHavingPushdownAndSingleJoinPlacement()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_scan = [](size_t tid, const char *name) {
		auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, 45000u + tid, name);
		g->SetBaseCardinality(128);
		g->output_names = {"k", "v"};
		g->output_types = {
			yaap::ColumnTypeInfo{LogicalType::Integer()},
			yaap::ColumnTypeInfo{LogicalType::Integer()},
		};
		g->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};
		return g;
	};

	/* 1. FilterPushdown::PushIntoAggregate:
	 *    - Deterministic group-key filter (k > 10) and 0-table filter ($1 = 1) push below
	 *      grouped LogicalAggregate;
	 *    - Volatile group-key filter (volatile_fn(k) > 0) and aggregate filter (count(*) > 1)
	 *      remain above LogicalAggregate;
	 *    - Filter referencing a volatile group key expression stays above LogicalAggregate. */
	{
		auto g = make_scan(1, "agg_push_t");
		const auto cnt_fn = AggregateRegistry::Instance().Resolve(
			"count", {}, true, LogicalType::Bigint());

		auto agg = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{2}, yaap::TableIndex{3});
		agg->group_names = {"k"};
		agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"agg_push_t", "k", LogicalType::Integer()));
		agg->aggregate_names = {"cnt"};
		agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_fn, false, LogicalType::Bigint()));
		agg->children.push_back(std::move(g));

		BoundFunction vol_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "vol_add",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		vol_fn.properties.deterministic = false;

		auto det_grp_pred = yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"grp", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10")));

		auto zero_tbl_pred = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundParamExpression>(
				1, 23, -1, 0, "$1", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));

		auto vol_call = std::make_unique<yaap::BoundFunctionExpression>(
			"vol_add", vol_fn, LogicalType::Integer());
		vol_call->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"grp", "k", LogicalType::Integer()));
		vol_call->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		auto vol_pred = yaap::MakeBoundComparison(
			">",
			std::move(vol_call),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));

		auto agg_pred = yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"agg", "cnt", LogicalType::Bigint()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1")));

		auto having_flt = std::make_unique<yaap::LogicalFilter>();
		having_flt->expressions.push_back(std::move(det_grp_pred));
		having_flt->expressions.push_back(std::move(zero_tbl_pred));
		having_flt->expressions.push_back(std::move(vol_pred));
		having_flt->expressions.push_back(std::move(agg_pred));
		having_flt->children.push_back(std::move(agg));

		yaap::FilterPushdown fp;
		auto out = fp.Optimize(std::move(having_flt));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		const auto *top_flt = static_cast<const yaap::LogicalFilter *>(out.get());
		/* Only vol_pred and agg_pred stay above LogicalAggregate */
		assert(top_flt->expressions.size() == 2);
		assert(top_flt->children[0]->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
		const auto *kept_agg =
			static_cast<const yaap::LogicalAggregate *>(top_flt->children[0].get());
		/* det_grp_pred and zero_tbl_pred pushed below LogicalAggregate */
		size_t pushed_count = 0;
		const yaap::LogicalOperator *below = kept_agg->children[0].get();
		if (below->type == yaap::LogicalOperatorType::LOGICAL_FILTER)
		{
			pushed_count += static_cast<const yaap::LogicalFilter *>(below)->expressions.size();
			below = below->children[0].get();
		}
		if (below->type == yaap::LogicalOperatorType::LOGICAL_GET)
			pushed_count += static_cast<const yaap::LogicalGet *>(below)->filters.size();
		assert(pushed_count == 2);

		/* Volatile group-key expression blocks group-key predicate pushdown */
		auto g_vol = make_scan(10, "agg_vol_grp");
		auto agg_vol = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{11}, yaap::TableIndex{12});
		agg_vol->group_names = {"vk"};
		auto vol_grp_expr = std::make_unique<yaap::BoundFunctionExpression>(
			"vol_add", vol_fn, LogicalType::Integer());
		vol_grp_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
			"agg_vol_grp", "k", LogicalType::Integer()));
		vol_grp_expr->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
		agg_vol->groups.push_back(std::move(vol_grp_expr));
		agg_vol->children.push_back(std::move(g_vol));

		auto flt_vol_grp = std::make_unique<yaap::LogicalFilter>();
		flt_vol_grp->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{11}, yaap::ProjectionIndex{0}},
				"grp", "vk", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5"))));
		flt_vol_grp->children.push_back(std::move(agg_vol));

		auto out_vol = fp.Optimize(std::move(flt_vol_grp));
		assert(out_vol != nullptr && out_vol->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		assert(static_cast<const yaap::LogicalFilter *>(out_vol.get())->expressions.size() == 1);
	}

	/* 2. SingleJoinPlacement Step 1b:
	 *    - Uncorrelated JOIN_SINGLE + group-key filter above (non-throwing agg filter ->)?
	 *      grouped LogicalAggregate pushes JOIN_SINGLE + group-key filter below LogicalAggregate;
	 *    - Throwing post-aggregate filter blocks pushing JOIN_SINGLE below LogicalAggregate. */
	for (bool post_agg_throws : {false, true})
	{
		auto base_g = make_scan(20, "having_base");
		const auto sum_fn = AggregateRegistry::Instance().Resolve(
			"sum", {LogicalType::Integer()}, false, LogicalType::Bigint());

		auto agg = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{21}, yaap::TableIndex{22});
		agg->group_names = {"k"};
		agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}},
			"having_base", "k", LogicalType::Integer()));
		agg->aggregate_names = {"s"};
		auto sum_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"sum", sum_fn, false, LogicalType::Bigint());
		sum_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{1}},
			"having_base", "v", LogicalType::Integer()));
		agg->expressions.push_back(std::move(sum_expr));
		agg->children.push_back(std::move(base_g));

		auto agg_flt = std::make_unique<yaap::LogicalFilter>();
		if (post_agg_throws)
		{
			auto div_agg = std::make_unique<yaap::BoundFunctionExpression>("/");
			div_agg->return_type = LogicalType::Bigint();
			div_agg->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kDivI64Checked, "div64",
				{LogicalType::Bigint(), LogicalType::Bigint()}, LogicalType::Bigint());
			div_agg->children.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(100, "100")));
			div_agg->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{22}, yaap::ProjectionIndex{0}},
				"agg", "s", LogicalType::Bigint()));
			agg_flt->expressions.push_back(yaap::MakeBoundComparison(
				">",
				std::move(div_agg),
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(0, "0"))));
		}
		else
		{
			auto safe_cmp = yaap::MakeBoundComparison(
				">",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{22}, yaap::ProjectionIndex{0}},
					"agg", "s", LogicalType::Bigint()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(0, "0")));
			safe_cmp->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI64, ">",
				{LogicalType::Bigint(), LogicalType::Bigint()}, LogicalType::Boolean());
			agg_flt->expressions.push_back(std::move(safe_cmp));
		}
		agg_flt->children.push_back(std::move(agg));

		/* Uncorrelated multi-row scalar subquery (may raise SQLSTATE 21000) */
		auto subq_g = make_scan(23, "uncorr_subq");
		auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj->children.push_back(std::move(agg_flt));
		sj->children.push_back(std::move(subq_g));

		auto eq_grp_subq = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}},
				"grp", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{23}, yaap::ProjectionIndex{0}},
				"uncorr_subq", "k", LogicalType::Integer()));
		eq_grp_subq->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());

		auto outer_flt = std::make_unique<yaap::LogicalFilter>();
		outer_flt->expressions.push_back(std::move(eq_grp_subq));
		outer_flt->children.push_back(std::move(sj));

		auto root_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{24});
		root_proj->output_names = {"k", "s"};
		root_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}},
			"grp", "k", LogicalType::Integer()));
		root_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{22}, yaap::ProjectionIndex{0}},
			"agg", "s", LogicalType::Bigint()));
		root_proj->children.push_back(std::move(outer_flt));

		yaap::SingleJoinPlacement sjp;
		auto root_out = sjp.Optimize(std::move(root_proj));
		assert(root_out != nullptr && root_out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		const yaap::LogicalOperator *out = root_out->children[0].get();
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		if (!post_agg_throws)
		{
			/* JOIN_SINGLE + group-key filter pushed below LogicalAggregate! */
			assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
			const auto *pushed_agg =
				static_cast<const yaap::LogicalAggregate *>(out->children[0].get());
			assert(pushed_agg->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
			assert(pushed_agg->children[0]->children[0]->type ==
				   yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		}
		else
		{
			/* Throwing post-aggregate filter keeps JOIN_SINGLE above LogicalAggregate */
			assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		}
	}

	/* 3. PropagateNonNullableProjectionConstants across LogicalAggregate & INTERSECT ALL:
	 *    - Constant group key from child LogicalProjection preserves bare BOUND_COLUMN_REF
	 *      in agg->groups[0] while propagating upward into parent LogicalProjection;
	 *    - null_keys_match = true (INTERSECT ALL / EXCEPT ALL) preserves all key equalities
	 *      (including constant NULL group keys) across ConstantSimplification without
	 *      strict-NULL-folding NULL = NULL to Boolean(false). */
	{
		auto g = make_scan(30, "const_grp_t");
		auto child_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{31});
		child_proj->output_names = {"const_g", "v"};
		child_proj->expressions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(42, "42")));
		child_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{30}, yaap::ProjectionIndex{1}},
			"const_grp_t", "v", LogicalType::Integer()));
		child_proj->children.push_back(std::move(g));

		auto agg = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{32}, yaap::TableIndex{33});
		agg->group_names = {"const_g"};
		agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{31}, yaap::ProjectionIndex{0}},
			"child_proj", "const_g", LogicalType::Integer()));
		agg->children.push_back(std::move(child_proj));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{34});
		top_proj->output_names = {"out_g"};
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{32}, yaap::ProjectionIndex{0}},
			"grp", "const_g", LogicalType::Integer()));
		top_proj->children.push_back(std::move(agg));

		bool changed = false;
		(void) yaap::PropagateNonNullableProjectionConstants(top_proj.get(), changed);
		assert(changed);
		const auto *kept_agg =
			static_cast<const yaap::LogicalAggregate *>(top_proj->children[0].get());
		assert(kept_agg->groups[0]->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		assert(top_proj->expressions[0]->type == yaap::ExpressionType::BOUND_CONSTANT);
		const auto *top_c =
			static_cast<const yaap::BoundConstantExpression *>(top_proj->expressions[0].get());
		assert(!top_c->IsNull() && top_c->val.GetInt64() == 42);

		/* INTERSECT ALL shape: constant non-null + constant NULL + base column group keys */
		const auto cnt_fn = AggregateRegistry::Instance().Resolve(
			"count", {}, true, LogicalType::Bigint());
		auto make_intersect_branch = [&](size_t scan_tid, size_t proj_tid,
										 size_t grp_tid, size_t agg_tid,
										 const char *tname) {
			auto sg = make_scan(scan_tid, tname);
			auto sp = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{proj_tid});
			sp->output_names = {"tag", "n", "a"};
			sp->expressions.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")));
			sp->expressions.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer())));
			sp->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{scan_tid}, yaap::ProjectionIndex{0}},
				tname, "k", LogicalType::Integer()));
			sp->children.push_back(std::move(sg));

			auto bagg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{grp_tid}, yaap::TableIndex{agg_tid});
			bagg->group_names = {"tag", "n", "a"};
			for (size_t idx = 0; idx < 3; ++idx)
			{
				bagg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{proj_tid}, yaap::ProjectionIndex{idx}},
					"sp", sp->output_names[idx], LogicalType::Integer()));
			}
			bagg->aggregate_names = {"__setop_cnt"};
			bagg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_fn, false, LogicalType::Bigint()));
			bagg->children.push_back(std::move(sp));
			return bagg;
		};

		auto agg_l = make_intersect_branch(40, 41, 42, 43, "isect_s1");
		auto agg_r = make_intersect_branch(44, 45, 46, 47, "isect_s2");
		auto isect_join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		isect_join->null_keys_match = true;
		for (size_t idx = 0; idx < 3; ++idx)
		{
			auto eq = yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{42}, yaap::ProjectionIndex{idx}},
					"setop_l", "c", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{46}, yaap::ProjectionIndex{idx}},
					"setop_r", "c", LogicalType::Integer()));
			eq->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ));
			isect_join->conditions.push_back(std::move(eq));
		}
		isect_join->children.push_back(std::move(agg_l));
		isect_join->children.push_back(std::move(agg_r));

		yaap::ConstantSimplification cs;
		auto simplified = cs.Optimize(std::move(isect_join));
		assert(simplified != nullptr &&
			   simplified->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *kept_join =
			static_cast<const yaap::LogicalComparisonJoin *>(simplified.get());
		assert(kept_join->null_keys_match && kept_join->conditions.size() == 3);
		for (const auto &cond : kept_join->conditions)
		{
			assert(cond != nullptr && cond->type == yaap::ExpressionType::BOUND_FUNCTION);
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(cond.get());
			assert(fn->children.size() == 2 &&
				   fn->children[0]->type == yaap::ExpressionType::BOUND_COLUMN_REF &&
				   fn->children[1]->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		}
	}
}

static void
TestTpcdsQ14AndQ23OptimizerFixes()
{
	/* 1. HAVING count(*) > k must not collapse to 0 rows when avg group size lambda <= k-1. */
	{
		yaap::RelationStatisticsHelper helper(nullptr);
		auto run_count_gt_filter = [&](size_t input_rows, size_t group_rows, int64_t threshold) {
			yaap::RelationStats stats;
			stats.cardinality = group_rows;
			stats.stats_initialized = true;
			yaap::AggregateOutputStats agg_stats;
			agg_stats.kind = yaap::AggregateOutputKind::COUNT_STAR;
			agg_stats.input_cardinality = input_rows;
			agg_stats.effective_input_cardinality = input_rows;
			agg_stats.group_cardinality = group_rows;
			const yaap::ColumnBinding bind{yaap::TableIndex{10}, yaap::ProjectionIndex{0}};
			stats.aggregate_output_stats[yaap::MakeColumnBindingKey(bind)] = agg_stats;

			std::vector<std::unique_ptr<yaap::Expression>> filters;
			filters.push_back(yaap::MakeBoundComparison(
				">",
				std::make_unique<yaap::BoundColumnRefExpression>(
					bind, "agg", "cnt", LogicalType::Bigint()),
				std::make_unique<yaap::BoundConstantExpression>(
					Value::Bigint(threshold, std::to_string(threshold)))));
			return helper.EstimateFilterCardinality(stats, filters);
		};

		/* Poisson(1.0) P(X >= 5) ~= 0.00366 -> ~838K rows */
		const size_t est_q23 = run_count_gt_filter(229174018, 229174018, 4);
		assert(est_q23 > 500000 && est_q23 < 2000000);

		/* Impossible threshold (k > input) must still yield 0. */
		assert(run_count_gt_filter(3, 3, 4) == 0);

		/* Large k with k <= input preserves a 1-row floor. */
		assert(run_count_gt_filter(1000, 1000, 99) >= 1);
	}

	/* 2. CommonSubplanElimination handles LOGICAL_DISTINCT (as agg breaker) and null_keys_match. */
	{
		const FunctionRegistry &freg = FunctionRegistry::Instance();
		auto make_get = [](size_t tid, unsigned int relid, size_t rows, const char *name) {
			auto g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{tid}, relid, name);
			g->output_names.push_back("k");
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{0});
			g->SetBaseCardinality(rows);
			return g;
		};
		auto make_col = [](size_t tid, const char *tname) {
			return std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{tid}, yaap::ProjectionIndex{0}},
				tname, "k", LogicalType::Integer());
		};
		auto make_eq = [&](size_t ltid, size_t rtid) {
			bool found = false;
			BoundFunction eq_fn = freg.ResolveOverload(
				"=",
				{LogicalType::Integer(), LogicalType::Integer()},
				LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ),
				&found);
			assert(found && eq_fn.IsValid());
			auto expr = std::make_unique<yaap::BoundFunctionExpression>(
				"=", std::move(eq_fn), LogicalType::Boolean());
			expr->children.push_back(make_col(ltid, "l"));
			expr->children.push_back(make_col(rtid, "r"));
			return expr;
		};
		auto build_root = [&](bool left_nkm, bool right_nkm) {
			auto make_branch = [&](size_t ltid, size_t rtid, bool nkm) {
				auto j = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI);
				j->null_keys_match = nkm;
				j->conditions.push_back(make_eq(ltid, rtid));
				j->children.push_back(make_get(ltid, 9101u, 15000000, "big_a"));
				j->children.push_back(make_get(rtid, 9102u, 15000000, "big_b"));
				j->estimated_cardinality = 204000;
				auto dist = std::make_unique<yaap::LogicalDistinct>();
				dist->expressions.push_back(make_col(ltid, "big_a"));
				dist->children.push_back(std::move(j));
				dist->estimated_cardinality = 204000;
				return dist;
			};
			auto top = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			top->conditions.push_back(make_eq(1, 3));
			top->children.push_back(make_branch(1, 2, left_nkm));
			top->children.push_back(make_branch(3, 4, right_nkm));
			top->estimated_cardinality = 204000;
			return top;
		};

		yaap::CommonSubplanElimination cse;
		auto matched = cse.Optimize(build_root(/*left_nkm=*/true, /*right_nkm=*/true));
		assert(matched != nullptr &&
			   matched->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);

		auto mismatched = cse.Optimize(build_root(/*left_nkm=*/true, /*right_nkm=*/false));
		assert(mismatched != nullptr &&
			   mismatched->type != yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
	}
}

void
TestSqlsmithRun52136697312Remediation()
{
	using yaap::core::LogicalType;

	auto make_int_get = [](size_t tid, const char *name, size_t ncols = 3) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tid}, static_cast<unsigned int>(9600u + tid), name);
		g->estimated_cardinality = 100;
		for (size_t i = 0; i < ncols; ++i) {
			g->output_names.push_back("c" + std::to_string(i));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{i});
		}
		return g;
	};

	/* #246: PrepareDependentJoinsForDecorrelation records lifted_replacements;
	 * BoundAllSemiAntiMarkUnusedBranches must run after RemapPlanColumnBindings
	 * has resolved them so a RIGHT JOIN nullable side (sample_0) referenced
	 * only via the lifted lateral binding (subq_1.c2 -> sample_0.val) is not
	 * treated as unused and dropped. */
	{
		auto outer = make_int_get(0, "subq_0", 1);
		auto sample_0 = make_int_get(2, "sample_0", 3);
		auto ref_3 = make_int_get(3, "ref_3", 1);

		auto rj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_RIGHT);
		rj->estimated_cardinality = 100;
		rj->conditions.push_back(
			std::make_unique<yaap::BoundConstantExpression>(
				yaap::core::Value::Null(LogicalType::Boolean())));
		rj->children.push_back(std::move(sample_0));
		rj->children.push_back(std::move(ref_3));

		auto dummy = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{4});
		auto lat_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{5});
		lat_proj->output_names = {"c1", "c2"};
		lat_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}},
			"subq_0", "c0", LogicalType::Integer()));
		lat_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{2}},
			"sample_0", "c2", LogicalType::Integer()));
		lat_proj->children.push_back(std::move(dummy));

		auto inner_dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DEPENDENT);
		inner_dep->correlated_columns.push_back(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{2}});
		inner_dep->children.push_back(std::move(rj));
		inner_dep->children.push_back(std::move(lat_proj));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(yaap::MakeBoundComparison(
			"<=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"ref_3", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{5}, yaap::ProjectionIndex{1}},
				"subq_1", "c2", LogicalType::Integer())));
		flt->children.push_back(std::move(inner_dep));

		auto mark = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK, yaap::CorrelationMode::DEPENDENT);
		mark->mark_index = yaap::TableIndex{6};
		mark->correlated_columns.push_back(
			yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}});
		mark->children.push_back(std::move(outer));
		mark->children.push_back(std::move(flt));

		std::unique_ptr<yaap::LogicalOperator> plan = std::move(mark);
		std::map<yaap::BindingKey, yaap::ColumnBinding> replacements;
		bool changed = false;
		yaap::PrepareDependentJoinsForDecorrelation(plan, {}, replacements, changed);
		if (!replacements.empty()) {
			yaap::RemapPlanColumnBindings(plan.get(), replacements);
		}
		yaap::BoundAllSemiAntiMarkUnusedBranches(plan, changed);
		assert(plan != nullptr);
		std::set<size_t> right_exposed;
		yaap::CollectExposedOutputTables(plan->children[1].get(), right_exposed);
		assert(right_exposed.count(2) == 1);
	}

	/* #247: Same pending-replacement ordering hazard for INNER JOIN -> JOIN_SEMI
	 * downgrade when an enclosing projection references a lifted lateral binding
	 * (subq_1.c0 -> sample_2.p_partkey). */
	{
		auto outer = make_int_get(0, "subq_0", 1);
		auto sample_1 = make_int_get(2, "sample_1", 2);
		auto sample_2 = make_int_get(3, "sample_2", 1);

		auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij->estimated_cardinality = 100;
		ij->children.push_back(std::move(sample_1));
		ij->children.push_back(std::move(sample_2));

		auto lat_get = make_int_get(4, "ref_0", 1);
		auto lat_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{9});
		lat_proj->output_names = {"c0"};
		lat_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
			"sample_2", "c0", LogicalType::Integer()));
		lat_proj->children.push_back(std::move(lat_get));

		auto inner_dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DEPENDENT);
		inner_dep->correlated_columns.push_back(
			yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}});
		inner_dep->children.push_back(std::move(ij));
		inner_dep->children.push_back(std::move(lat_proj));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{12});
		top_proj->output_names = {"c2"};
		top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{9}, yaap::ProjectionIndex{0}},
			"subq_1", "c0", LogicalType::Integer()));
		top_proj->children.push_back(std::move(inner_dep));

		auto mark = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK, yaap::CorrelationMode::DEPENDENT);
		mark->mark_index = yaap::TableIndex{13};
		mark->children.push_back(std::move(outer));
		mark->children.push_back(std::move(top_proj));

		std::unique_ptr<yaap::LogicalOperator> plan = std::move(mark);
		std::map<yaap::BindingKey, yaap::ColumnBinding> replacements;
		bool changed = false;
		yaap::PrepareDependentJoinsForDecorrelation(plan, {}, replacements, changed);
		if (!replacements.empty()) {
			yaap::RemapPlanColumnBindings(plan.get(), replacements);
		}
		yaap::BoundAllSemiAntiMarkUnusedBranches(plan, changed);
		assert(plan != nullptr);
		std::set<size_t> child_exposed;
		yaap::CollectExposedOutputTables(plan->children[1].get(), child_exposed);
		assert(child_exposed.count(3) == 1);
	}

	/* #248/#249: FilterPushdown rewrites delim-equal right columns to outer left
	 * columns on a flattened INNER LOGICAL_DELIM_JOIN (null_keys_match = true)
	 * so expensive outer predicates push down to the left side instead of running
	 * per expanded delim/cross-product row. */
	{
		auto make_txt_get = [](size_t tid, const char *name) {
			auto g = std::make_unique<yaap::LogicalGet>(
				yaap::TableIndex{tid}, static_cast<unsigned int>(9700u + tid), name);
			g->estimated_cardinality = 240;
			g->output_names = {"big_txt"};
			g->output_types = {yaap::ColumnTypeInfo{LogicalType::Varchar()}};
			g->projected_columns = {yaap::ProjectionIndex{0}};
			return g;
		};
		auto outer = make_txt_get(20, "ref_0");
		auto delim = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{21});
		delim->output_names = {"big_txt"};
		delim->output_types = {LogicalType::Varchar()};
		delim->correlated_columns = {
			yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}}};
		delim->outer_bindings = {
			yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}}};

		auto inner_lim = std::make_unique<yaap::LogicalLimit>();
		inner_lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(
			yaap::core::Value::Bigint(92));
		inner_lim->children.push_back(make_txt_get(22, "sample_0"));

		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->children.push_back(std::move(delim));
		cp->children.push_back(std::move(inner_lim));

		auto dj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER, yaap::CorrelationMode::DELIM);
		dj->null_keys_match = true;
		dj->correlated_columns = {
			yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}}};
		dj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{20}, yaap::ProjectionIndex{0}},
				"ref_0", "big_txt", LogicalType::Varchar()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}},
				"delim", "big_txt", LogicalType::Varchar())));
		dj->children.push_back(std::move(outer));
		dj->children.push_back(std::move(cp));

		auto flt = std::make_unique<yaap::LogicalFilter>();
		flt->expressions.push_back(yaap::MakeBoundComparison(
			"<>",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{21}, yaap::ProjectionIndex{0}},
				"delim", "big_txt", LogicalType::Varchar()),
			std::make_unique<yaap::BoundConstantExpression>(
				yaap::core::Value::Varchar("abc"))));
		flt->children.push_back(std::move(dj));

		yaap::FilterPushdown fp;
		auto out = fp.Optimize(std::move(flt));
		assert(out != nullptr);
		assert(out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			   static_cast<const yaap::LogicalComparisonJoin *>(out.get())->IsDelim());
		assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		const auto *pushed_flt = static_cast<const yaap::LogicalFilter *>(out->children[0].get());
		assert(pushed_flt->children.size() == 1 &&
			   pushed_flt->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(pushed_flt->expressions.size() == 1);
		std::set<yaap::BindingKey> frefs;
		yaap::CollectExpressionBindings(pushed_flt->expressions[0].get(), frefs);
		assert(frefs.size() == 1 && frefs.begin()->first == 20 && frefs.begin()->second == 0);
	}
}

static void
TestOptimizerAuditReviews1And2Remediation()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_int_get = [](size_t tid, const char *name, size_t est, size_t ncols = 2) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tid}, static_cast<unsigned int>(9900u + tid), name);
		g->estimated_cardinality = est;
		g->SetBaseCardinality(est);
		for (size_t i = 0; i < ncols; ++i) {
			g->output_names.push_back("c" + std::to_string(i));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{i});
		}
		return g;
	};

	/* 1. NEW-02 / OPT-03: 3-table join with BOTH binary equalities (a.c0 = b.c0, a.c0 = c.c0)
	 *    AND a 3-table hyperedge predicate (a.c1 + b.c1 = c.c1). JoinOrderOptimizer must
	 *    preserve the 3-table hyperedge predicate even when DP selects the binary edge first,
	 *    and never emit duplicate conditions. */
	{
		auto ga = make_int_get(1, "a", 100);
		auto gb = make_int_get(2, "b", 100);
		auto gc = make_int_get(3, "c", 100);

		auto ij1 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij1->estimated_cardinality = 100;
		ij1->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"a", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"b", "c0", LogicalType::Integer())));
		ij1->children.push_back(std::move(ga));
		ij1->children.push_back(std::move(gb));

		auto add_ab = std::make_unique<yaap::BoundFunctionExpression>("+");
		add_ab->return_type = LogicalType::Integer();
		add_ab->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		add_ab->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"a", "c1", LogicalType::Integer()));
		add_ab->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
			"b", "c1", LogicalType::Integer()));

		auto ij2 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij2->estimated_cardinality = 100;
		ij2->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"a", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"c", "c0", LogicalType::Integer())));
		ij2->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::move(add_ab),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{1}},
				"c", "c1", LogicalType::Integer())));
		ij2->children.push_back(std::move(ij1));
		ij2->children.push_back(std::move(gc));

		yaap::JoinOrderOptimizer joo(nullptr);
		auto out = joo.Optimize(std::move(ij2));
		assert(out != nullptr);

		size_t total_predicates = 0;
		size_t hyperedge_predicates = 0;
		std::function<void(const yaap::LogicalOperator *)> count_preds =
			[&](const yaap::LogicalOperator *op) {
				if (!op)
					return;
				if (op->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
					const auto *cj = static_cast<const yaap::LogicalComparisonJoin *>(op);
					for (const auto &cond : cj->conditions) {
						++total_predicates;
						std::set<size_t> tbls;
						yaap::CollectReferencedTables(cond.get(), tbls);
						if (tbls.size() == 3) {
							++hyperedge_predicates;
						}
					}
				} else if (op->type == yaap::LogicalOperatorType::LOGICAL_FILTER) {
					const auto *fl = static_cast<const yaap::LogicalFilter *>(op);
					for (const auto &e : fl->expressions) {
						++total_predicates;
						std::set<size_t> tbls;
						yaap::CollectReferencedTables(e.get(), tbls);
						if (tbls.size() == 3) {
							++hyperedge_predicates;
						}
					}
				}
				for (const auto &ch : op->children)
					count_preds(ch.get());
			};
		count_preds(out.get());
		assert(hyperedge_predicates == 1);
		assert(total_predicates == 3);
	}

	/* 2. O2 / O3: DecorrelateDependentJoin transactional rollback on partial pushdown failure.
	 *    Left branch of CROSS_PRODUCT has liftable `a.c0 = outer.c0`, while right branch is a
	 *    LOGICAL_DISTINCT with non-equality correlation `b1.c1 > outer.c1` that fails
	 *    PushDownDistinct and falls back to FlattenDependentJoinWithDelimGet.
	 *    BOTH correlated predicates must be restored and preserved across DelimGet lowering! */
	{
		auto outer = make_int_get(10, "outer", 50);
		auto left_a = make_int_get(11, "a", 50);
		left_a->filters.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{11}, yaap::ProjectionIndex{0}},
				"a", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
				"outer", "c0", LogicalType::Integer())));

		auto fb1 = make_int_get(12, "b1", 20);
		fb1->filters.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{12}, yaap::ProjectionIndex{1}},
				"b1", "c1", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{1}},
				"outer", "c1", LogicalType::Integer())));
		auto right_dist = std::make_unique<yaap::LogicalDistinct>();
		right_dist->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{12}, yaap::ProjectionIndex{0}},
			"b1", "c0", LogicalType::Integer()));
		right_dist->children.push_back(std::move(fb1));

		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->children.push_back(std::move(left_a));
		cp->children.push_back(std::move(right_dist));

		auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SEMI, yaap::CorrelationMode::DEPENDENT);
		dep->correlated_columns = {
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
			yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{1}},
		};
		dep->children.push_back(std::move(outer));
		dep->children.push_back(std::move(cp));

		yaap::DecorrelateDependentJoin dec;
		auto rewritten = dec.Optimize(std::move(dep));
		assert(rewritten != nullptr);

		bool found_table_11_predicate = false;
		bool found_table_12_predicate = false;
		bool found_delim_get = false;
		std::function<void(const yaap::LogicalOperator *)> inspect =
			[&](const yaap::LogicalOperator *op) {
				if (!op)
					return;
				if (op->type == yaap::LogicalOperatorType::LOGICAL_DELIM_GET) {
					found_delim_get = true;
				} else if (op->type == yaap::LogicalOperatorType::LOGICAL_FILTER) {
					for (const auto &e : static_cast<const yaap::LogicalFilter *>(op)->expressions) {
						std::set<size_t> refs;
						yaap::CollectReferencedTables(e.get(), refs);
						if (refs.count(11) != 0 && refs.size() >= 2)
							found_table_11_predicate = true;
						if (refs.count(12) != 0 && refs.size() >= 2)
							found_table_12_predicate = true;
					}
				} else if (op->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
					for (const auto &e : static_cast<const yaap::LogicalComparisonJoin *>(op)->conditions) {
						std::set<size_t> refs;
						yaap::CollectReferencedTables(e.get(), refs);
						if (refs.count(11) != 0 && refs.size() >= 2)
							found_table_11_predicate = true;
						if (refs.count(12) != 0 && refs.size() >= 2)
							found_table_12_predicate = true;
					}
				}
				for (const auto &ch : op->children)
					inspect(ch.get());
			};
		inspect(rewritten.get());
		assert(found_delim_get);
		assert(found_table_11_predicate);
		assert(found_table_12_predicate);
	}

	/* 3. NEW-07 / O1: PushInnerJoinsBelowLeftJoins must NOT push an INNER JOIN with a
	 *    throwing condition (100 / a.c1 > c.c1) below a LEFT JOIN + wrap_filter. */
	{
		auto ga = make_int_get(30, "a", 1000);
		auto gb = make_int_get(31, "b", 1000);
		auto gc = make_int_get(32, "c", 5);

		auto lj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
		lj->estimated_cardinality = 1000;
		lj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{30}, yaap::ProjectionIndex{0}},
				"a", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{31}, yaap::ProjectionIndex{0}},
				"b", "c0", LogicalType::Integer())));
		lj->children.push_back(std::move(ga));
		lj->children.push_back(std::move(gb));

		auto wrap_flt = std::make_unique<yaap::LogicalFilter>();
		wrap_flt->estimated_cardinality = 500;
		wrap_flt->expressions.push_back(yaap::MakeBoundComparison(
			">",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{30}, yaap::ProjectionIndex{1}},
				"a", "c1", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));
		wrap_flt->children.push_back(std::move(lj));

		auto div_expr = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_expr->return_type = LogicalType::Integer();
		div_expr->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_expr->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(100, "100")));
		div_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{30}, yaap::ProjectionIndex{1}},
			"a", "c1", LogicalType::Integer()));

		auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij->estimated_cardinality = 5;
		ij->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{30}, yaap::ProjectionIndex{0}},
				"a", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{32}, yaap::ProjectionIndex{0}},
				"c", "c0", LogicalType::Integer())));
		ij->conditions.push_back(yaap::MakeBoundComparison(
			">",
			std::move(div_expr),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{32}, yaap::ProjectionIndex{1}},
				"c", "c1", LogicalType::Integer())));
		ij->children.push_back(std::move(wrap_flt));
		ij->children.push_back(std::move(gc));

		yaap::JoinOrderOptimizer joo(nullptr);
		auto out = joo.Optimize(std::move(ij));
		assert(out != nullptr);
		/* Top join must remain JOIN_INNER (not swapped below JOIN_LEFT / wrap_flt). */
		assert(out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const yaap::LogicalComparisonJoin *>(out.get())->join_type ==
			   yaap::JOIN_INNER);
	}

	/* 4. NEW-09: ValidatePhysicalPlanBindings rejects mismatched SET_OPERATION branch widths
	 *    and dangling column refs inside MATERIALIZED_CTE definitions. */
	{
		yaap::PhysicalPlanGenerator ppg;

		auto b1 = make_int_get(40, "u1", 10, /*ncols=*/2);
		auto b2 = make_int_get(41, "u2", 10, /*ncols=*/1);
		auto bad_setop = std::make_unique<yaap::LogicalSetOperation>(
			yaap::TableIndex{42}, yaap::SetOperationType::UNION, /*all=*/true);
		bad_setop->output_names = {"c0", "c1"};
		bad_setop->children.push_back(std::move(b1));
		bad_setop->children.push_back(std::move(b2));

		bool caught_setop_invariant = false;
		try {
			(void) ppg.Plan(std::move(bad_setop));
		} catch (const yaap::InternalPlanInvariantException &) {
			caught_setop_invariant = true;
		}
		assert(caught_setop_invariant);

		auto cte_base = make_int_get(50, "cte_src", 10, /*ncols=*/1);
		auto bad_cte_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{51});
		bad_cte_proj->output_names = {"dangling"};
		bad_cte_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{999}, yaap::ProjectionIndex{0}},
			"ghost", "col", LogicalType::Integer()));
		bad_cte_proj->children.push_back(std::move(cte_base));

		auto cte_scan = std::make_unique<yaap::LogicalCTERef>(
			yaap::TableIndex{52}, yaap::TableIndex{53}, "c");
		cte_scan->output_names = {"dangling"};
		cte_scan->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};

		auto mat_cte = std::make_unique<yaap::LogicalMaterializedCTE>(yaap::TableIndex{53}, "c");
		mat_cte->output_names = {"dangling"};
		mat_cte->output_bindings = {
			yaap::ColumnBinding{yaap::TableIndex{51}, yaap::ProjectionIndex{0}}};
		mat_cte->children.push_back(std::move(bad_cte_proj));
		mat_cte->children.push_back(std::move(cte_scan));

		bool caught_cte_invariant = false;
		try {
			(void) ppg.Plan(std::move(mat_cte));
		} catch (const yaap::InternalPlanInvariantException &) {
			caught_cte_invariant = true;
		}
		assert(caught_cte_invariant);
	}

	/* 5. NEW-03: CorrelatedAggregateReuse must reject JOIN_MARK with null_aware_mark = true
	 *    (preserving 3VL NULL probe semantics) while preserving convert_mark_to_semi = false
	 *    when rewriting a projected non-null-aware JOIN_MARK. */
	{
		const auto max_fn = AggregateRegistry::Instance().Resolve(
			"max", {LogicalType::Integer()}, false, LogicalType::Integer());

		auto build_delim_mark_plan = [&](bool null_aware) {
			auto outer_a = make_int_get(60, "opt_a", 50, /*ncols=*/2);
			auto outer_d = make_int_get(61, "opt_d", 50, /*ncols=*/2);
			auto outer_ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			auto outer_eq = yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{61}, yaap::ProjectionIndex{0}},
					"opt_d", "c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{60}, yaap::ProjectionIndex{0}},
					"opt_a", "c0", LogicalType::Integer()));
			outer_eq->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ));
			outer_ij->conditions.push_back(std::move(outer_eq));
			outer_ij->children.push_back(std::move(outer_a));
			outer_ij->children.push_back(std::move(outer_d));

			auto inner_d = make_int_get(62, "opt_d", 50, /*ncols=*/2);
			inner_d->relid = 9961u;
			auto dg = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{63});
			dg->correlated_columns = {
				yaap::ColumnBinding{yaap::TableIndex{63}, yaap::ProjectionIndex{0}}};
			dg->outer_bindings = {
				yaap::ColumnBinding{yaap::TableIndex{60}, yaap::ProjectionIndex{0}}};
			dg->output_names = {"c0"};
			dg->output_types = {LogicalType::Integer()};

			auto inner_ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			auto inner_eq = yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{62}, yaap::ProjectionIndex{0}},
					"opt_d", "c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{63}, yaap::ProjectionIndex{0}},
					"delim", "c0", LogicalType::Integer()));
			inner_eq->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ));
			inner_ij->conditions.push_back(std::move(inner_eq));
			inner_ij->children.push_back(std::move(inner_d));
			inner_ij->children.push_back(std::move(dg));

			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{64}, yaap::TableIndex{65});
			agg->group_names = {"c0"};
			agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{62}, yaap::ProjectionIndex{0}},
				"opt_d", "c0", LogicalType::Integer()));
			agg->aggregate_names = {"mx"};
			auto mx = std::make_unique<yaap::BoundAggregateExpression>(
				"max", max_fn, false, LogicalType::Integer());
			mx->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{62}, yaap::ProjectionIndex{1}},
				"opt_d", "c1", LogicalType::Integer()));
			agg->expressions.push_back(std::move(mx));
			agg->children.push_back(std::move(inner_ij));

			auto dm = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK, yaap::CorrelationMode::DELIM);
			dm->mark_index = yaap::TableIndex{66};
			dm->convert_mark_to_semi = false;
			dm->null_aware_mark = null_aware;
			dm->correlated_columns = {
				yaap::ColumnBinding{yaap::TableIndex{60}, yaap::ProjectionIndex{0}}};
			auto mark_eq = yaap::MakeBoundComparison(
				"=",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{60}, yaap::ProjectionIndex{0}},
					"opt_a", "c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{64}, yaap::ProjectionIndex{0}},
					"grp", "c0", LogicalType::Integer()));
			mark_eq->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ));
			dm->conditions.push_back(std::move(mark_eq));
			dm->children.push_back(std::move(outer_ij));
			dm->children.push_back(std::move(agg));
			return std::unique_ptr<yaap::LogicalOperator>(std::move(dm));
		};

		size_t next_tid = 80;
		auto plan_na = build_delim_mark_plan(/*null_aware=*/true);
		assert(!yaap::TryRewriteDelimScaleInvariantAgg(plan_na, plan_na, next_tid));
		assert(plan_na->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			   static_cast<const yaap::LogicalComparisonJoin *>(plan_na.get())->IsDelim());

		auto plan_proj_mark = build_delim_mark_plan(/*null_aware=*/false);
		assert(yaap::TryRewriteDelimScaleInvariantAgg(plan_proj_mark, plan_proj_mark, next_tid));
		assert(plan_proj_mark->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
		const auto *rewritten_join = static_cast<const yaap::LogicalComparisonJoin *>(
			plan_proj_mark->children[1].get());
		assert(rewritten_join->join_type == yaap::JOIN_MARK);
		assert(!rewritten_join->convert_mark_to_semi);
	}

	/* 6. PR #272 Self-Review Follow-Ups:
	 *    (a) PushInnerJoinsBelowLeftJoins reverse throwing guard: non-throwing INNER JOIN C
	 *        must NOT push below LEFT JOIN when LEFT JOIN ON contains a throwing expression;
	 *    (b) CommonSubplanElimination must NOT hoist even non-throwing join/agg subtrees out
	 *        from underneath `is_onetime_gate` projections;
	 *    (c) ValidatePhysicalPlanBindings rejects out-of-scope CTE_SCAN and unbound DELIM_SCAN. */
	{
		/* (a) Reverse throwing LEFT JOIN ON guard */
		auto ga = make_int_get(70, "a", 1000);
		auto gb = make_int_get(71, "b", 1000);
		auto gc = make_int_get(72, "c", 5);

		auto div_lj = std::make_unique<yaap::BoundFunctionExpression>("/");
		div_lj->return_type = LogicalType::Integer();
		div_lj->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_lj->children.push_back(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(100, "100")));
		div_lj->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{70}, yaap::ProjectionIndex{1}},
			"a", "c1", LogicalType::Integer()));

		auto lj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
		lj->estimated_cardinality = 1000;
		lj->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{70}, yaap::ProjectionIndex{0}},
				"a", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{71}, yaap::ProjectionIndex{0}},
				"b", "c0", LogicalType::Integer())));
		lj->conditions.push_back(yaap::MakeBoundComparison(
			">",
			std::move(div_lj),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));
		lj->children.push_back(std::move(ga));
		lj->children.push_back(std::move(gb));

		auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij->estimated_cardinality = 5;
		auto safe_eq = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{70}, yaap::ProjectionIndex{0}},
				"a", "c0", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{72}, yaap::ProjectionIndex{0}},
				"c", "c0", LogicalType::Integer()));
		safe_eq->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ));
		ij->conditions.push_back(std::move(safe_eq));
		ij->children.push_back(std::move(lj));
		ij->children.push_back(std::move(gc));

		yaap::JoinOrderOptimizer joo(nullptr);
		auto out = joo.Optimize(std::move(ij));
		assert(out != nullptr);
		assert(out->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const yaap::LogicalComparisonJoin *>(out.get())->join_type ==
			   yaap::JOIN_INNER);

		/* (b) CSE shares non-throwing agg subtrees freely while refusing to hoist
		 *     throwing subtrees out of a LogicalDummyScan-gated CROSS_PRODUCT. */
		const auto cnt_fn = AggregateRegistry::Instance().Resolve(
			"count", {}, true, LogicalType::Bigint());
		auto build_gated_agg_branch = [&](size_t base_tid, bool throwing_group) {
			auto g = make_int_get(base_tid, "big_tbl", 5000, /*ncols=*/1);
			g->relid = 9988u;
			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{base_tid + 1}, yaap::TableIndex{base_tid + 2});
			agg->group_names = {"c0"};
			std::unique_ptr<yaap::Expression> grp_expr =
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{base_tid}, yaap::ProjectionIndex{0}},
					"big_tbl", "c0", LogicalType::Integer());
			if (throwing_group) {
				auto div_bf = freg.MakeNativeBoundFunction(
					NativeKernelId::kDivI32Checked, "/",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
				auto div_e = std::make_unique<yaap::BoundFunctionExpression>(
					"/", std::move(div_bf), LogicalType::Integer());
				div_e->children.push_back(
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(100)));
				div_e->children.push_back(std::move(grp_expr));
				grp_expr = std::move(div_e);
			}
			agg->groups.push_back(std::move(grp_expr));
			agg->aggregate_names = {"cnt"};
			agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_fn, false, LogicalType::Bigint()));
			agg->estimated_cardinality = 100;
			agg->children.push_back(std::move(g));

			auto dummy_gate = std::make_unique<yaap::LogicalDummyScan>(yaap::TableIndex{base_tid + 4});
			dummy_gate->estimated_cardinality = 1;
			auto gated_cp = std::make_unique<yaap::LogicalCrossProduct>();
			gated_cp->estimated_cardinality = 100;
			gated_cp->children.push_back(std::move(agg));
			gated_cp->children.push_back(std::move(dummy_gate));
			auto gate_proj = std::make_unique<yaap::LogicalProjection>(
				yaap::TableIndex{base_tid + 3});
			gate_proj->output_names = {"c0"};
			gate_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{base_tid + 1}, yaap::ProjectionIndex{0}},
				"grp", "c0", LogicalType::Integer()));
			gate_proj->estimated_cardinality = 100;
			gate_proj->children.push_back(std::move(gated_cp));
			return gate_proj;
		};

		{
			auto u_safe = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{120}, yaap::SetOperationType::UNION, /*all=*/true);
			u_safe->output_names = {"c0"};
			u_safe->output_types = {LogicalType::Integer()};
			u_safe->children.push_back(build_gated_agg_branch(100, false));
			u_safe->children.push_back(build_gated_agg_branch(110, false));
			size_t cse_next_tid = 130;
			yaap::CommonSubplanElimination cse(&cse_next_tid);
			auto cse_safe = cse.Optimize(std::move(u_safe));
			assert(cse_safe != nullptr);
			assert(cse_safe->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
		}
		{
			auto u_throw = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{120}, yaap::SetOperationType::UNION, /*all=*/true);
			u_throw->output_names = {"c0"};
			u_throw->output_types = {LogicalType::Integer()};
			u_throw->children.push_back(build_gated_agg_branch(100, true));
			u_throw->children.push_back(build_gated_agg_branch(110, true));
			size_t cse_next_tid = 130;
			yaap::CommonSubplanElimination cse(&cse_next_tid);
			auto cse_out = cse.Optimize(std::move(u_throw));
			assert(cse_out != nullptr);
			assert(cse_out->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION);
		}

		/* (c) Out-of-scope CTE_SCAN & unbound DELIM_SCAN rejected by ValidatePhysicalPlanBindings */
		yaap::PhysicalPlanGenerator ppg;
		auto orphan_cte = std::make_unique<yaap::LogicalCTERef>(
			yaap::TableIndex{140}, yaap::TableIndex{9999}, "missing_cte");
		orphan_cte->output_names = {"c0"};
		orphan_cte->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		bool caught_orphan_cte = false;
		try {
			(void) ppg.Plan(std::move(orphan_cte));
		} catch (const yaap::InternalPlanInvariantException &) {
			caught_orphan_cte = true;
		}
		assert(caught_orphan_cte);

		auto orphan_delim = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{141});
		orphan_delim->correlated_columns = {
			yaap::ColumnBinding{yaap::TableIndex{141}, yaap::ProjectionIndex{0}}};
		orphan_delim->output_names = {"c0"};
		orphan_delim->output_types = {LogicalType::Integer()};
		bool caught_orphan_delim = false;
		try {
			(void) ppg.Plan(std::move(orphan_delim));
		} catch (const yaap::InternalPlanInvariantException &) {
			caught_orphan_delim = true;
		}
		assert(caught_orphan_delim);
	}
}

void
TestOptimizerVerificationAndPassControls()
{
	using yaap::ColumnBinding;
	using yaap::ColumnTypeInfo;
	using yaap::InternalPlanInvariantException;
	using yaap::LogicalComparisonJoin;
	using yaap::LogicalCTERef;
	using yaap::LogicalDelimGet;
	using yaap::LogicalGet;
	using yaap::LogicalMaterializedCTE;
	using yaap::LogicalOperator;
	using yaap::LogicalOperatorType;
	using yaap::LogicalOptimizer;
	using yaap::LogicalPlanVerifyOptions;
	using yaap::LogicalProjection;
	using yaap::OptimizerPass;
	using yaap::OptimizerPassBit;
	using yaap::OptimizerPassName;
	using yaap::ParseDisabledOptimizers;
	using yaap::ProjectionIndex;
	using yaap::TableIndex;
	using yaap::VerifyLogicalPlan;
	using yaap::core::LogicalType;

	auto make_get = [](size_t tid, const char *tname, size_t ncols = 2) {
		auto g = std::make_unique<LogicalGet>(
			TableIndex{tid}, 1000u + static_cast<unsigned int>(tid), tname);
		g->SetBaseCardinality(5000);
		for (size_t i = 0; i < ncols; ++i) {
			g->output_names.push_back("c" + std::to_string(i));
			g->output_types.push_back(ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(ProjectionIndex{i});
		}
		return g;
	};

	auto expect_verify_throws = [](const LogicalOperator &op,
								   const LogicalPlanVerifyOptions &opts = {}) {
		bool threw = false;
		try {
			VerifyLogicalPlan(op, "unit_test", opts);
		} catch (const InternalPlanInvariantException &) {
			threw = true;
		}
		assert(threw);
	};

	/* 1. Valid plan passes VerifyLogicalPlan cleanly */
	{
		auto g = make_get(1, "t1", 2);
		auto proj = std::make_unique<LogicalProjection>(TableIndex{2});
		proj->output_names = {"c0"};
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "t1", "c0", LogicalType::Integer()));
		proj->children.push_back(std::move(g));
		VerifyLogicalPlan(*proj, "valid_proj");
	}

	/* 2. Duplicate TableIndex rejected */
	{
		auto j = std::make_unique<LogicalComparisonJoin>(yaap::JOIN_INNER);
		j->children.push_back(make_get(10, "t_left", 1));
		j->children.push_back(make_get(10, "t_right", 1));
		expect_verify_throws(*j);
	}

	/* 3. Unresolved BoundColumnRefExpression rejected */
	{
		auto proj = std::make_unique<LogicalProjection>(TableIndex{21});
		proj->output_names = {"bad"};
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			ColumnBinding{TableIndex{999}, ProjectionIndex{0}}, "ghost", "c0", LogicalType::Integer()));
		proj->children.push_back(make_get(20, "t20", 1));
		expect_verify_throws(*proj);
	}

	/* 4. Type mismatch rejected when check_types=true, allowed when check_types=false */
	{
		auto proj = std::make_unique<LogicalProjection>(TableIndex{31});
		proj->output_names = {"wrong_type"};
		proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "t30", "c0", LogicalType::Varchar()));
		proj->children.push_back(make_get(30, "t30", 1));
		expect_verify_throws(*proj);

		LogicalPlanVerifyOptions relaxed;
		relaxed.check_types = false;
		VerifyLogicalPlan(*proj, "type_mismatch_relaxed", relaxed);
	}

	/* 5. Out-of-scope LogicalCTERef and width-mismatched LogicalCTERef rejected */
	{
		auto orphan_cte = std::make_unique<LogicalCTERef>(
			TableIndex{40}, TableIndex{400}, "missing_cte");
		orphan_cte->output_names = {"c0"};
		orphan_cte->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
		expect_verify_throws(*orphan_cte);

		auto mat = std::make_unique<LogicalMaterializedCTE>(TableIndex{41}, "cte_w");
		auto def_get = make_get(42, "cte_src", 1);
		mat->output_bindings = {ColumnBinding{TableIndex{42}, ProjectionIndex{0}}};
		mat->output_names = {"c0"};
		auto bad_ref = std::make_unique<LogicalCTERef>(TableIndex{43}, TableIndex{41}, "cte_w");
		bad_ref->output_names = {"c0", "c1"};
		bad_ref->output_types = {ColumnTypeInfo{LogicalType::Integer()},
								 ColumnTypeInfo{LogicalType::Integer()}};
		mat->children.push_back(std::move(def_get));
		mat->children.push_back(std::move(bad_ref));
		expect_verify_throws(*mat);
	}

	/* 6. Orphan LogicalDelimGet rejected */
	{
		auto delim = std::make_unique<LogicalDelimGet>(TableIndex{50});
		delim->correlated_columns = {ColumnBinding{TableIndex{50}, ProjectionIndex{0}}};
		delim->output_names = {"c0"};
		delim->output_types = {LogicalType::Integer()};
		expect_verify_throws(*delim);
	}

	/* 7. Unresolved LogicalDependentJoin rejected at Executable level, allowed at Always level */
	{
		auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT, yaap::CorrelationMode::DEPENDENT);
		dep->children.push_back(make_get(60, "outer_t", 1));
		dep->children.push_back(make_get(61, "inner_t", 1));
		expect_verify_throws(*dep);

		LogicalPlanVerifyOptions allow_dep;
		allow_dep.level = yaap::InvariantLevel::Always;
		VerifyLogicalPlan(*dep, "allow_dep_join", allow_dep);
	}

	/* 8. ParseDisabledOptimizers: valid names, aliases, case/whitespace, and invalid tokens */
	{
		uint64_t mask = 0;
		std::string err;

		assert(ParseDisabledOptimizers("", mask, err) && mask == 0);
		assert(ParseDisabledOptimizers("  none , NONE ", mask, err) && mask == 0);
		assert(ParseDisabledOptimizers("all", mask, err) && mask == yaap::kAllOptimizerPassesMask);
		assert(ParseDisabledOptimizers("  CSE , Join_Order ", mask, err));
		assert(mask == (OptimizerPassBit(OptimizerPass::COMMON_SUBPLAN_ELIMINATION) |
						OptimizerPassBit(OptimizerPass::JOIN_ORDER)));

		for (uint8_t i = 0; i < static_cast<uint8_t>(OptimizerPass::COUNT); ++i) {
			const auto p = static_cast<OptimizerPass>(i);
			const char *name = OptimizerPassName(p);
			assert(name != nullptr && name[0] != '\0');
			uint64_t single = 0;
			assert(ParseDisabledOptimizers(name, single, err));
			assert(single == OptimizerPassBit(p));
		}

		assert(!ParseDisabledOptimizers("filter_pushdown, bogus_pass", mask, err));
		assert(err == "bogus_pass");
	}

	/* 9. LogicalOptimizer respects disabled_passes bitmask (e.g. REMOVE_UNUSED_COLUMNS & ALL) */
	{
		auto build_unused_col_plan = [&]() {
			auto g = make_get(70, "t70", 2);
			auto proj = std::make_unique<LogicalProjection>(TableIndex{71});
			proj->output_names = {"c0"};
			proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				ColumnBinding{TableIndex{70}, ProjectionIndex{0}},
				"t70", "c0", LogicalType::Integer()));
			proj->children.push_back(std::move(g));
			return proj;
		};

		/* With REMOVE_UNUSED_COLUMNS enabled, c1 is pruned from LogicalGet */
		LogicalOptimizer opt_default(nullptr, nullptr, /*disabled_passes=*/0, /*verify_plan=*/true);
		auto pruned = opt_default.Optimize(build_unused_col_plan());
		assert(pruned != nullptr);
		const LogicalGet *pruned_get = nullptr;
		for (const LogicalOperator *cur = pruned.get(); cur != nullptr;
			 cur = cur->children.empty() ? nullptr : cur->children[0].get()) {
			if (cur->type == LogicalOperatorType::LOGICAL_GET) {
				pruned_get = static_cast<const LogicalGet *>(cur);
				break;
			}
		}
		assert(pruned_get != nullptr && pruned_get->projected_columns.size() == 1);

		/* With REMOVE_UNUSED_COLUMNS disabled, both columns remain in LogicalGet */
		LogicalOptimizer opt_no_ruc(nullptr, nullptr,
									OptimizerPassBit(OptimizerPass::REMOVE_UNUSED_COLUMNS),
									/*verify_plan=*/true);
		auto unpruned = opt_no_ruc.Optimize(build_unused_col_plan());
		assert(unpruned != nullptr);
		const LogicalGet *unpruned_get = nullptr;
		for (const LogicalOperator *cur = unpruned.get(); cur != nullptr;
			 cur = cur->children.empty() ? nullptr : cur->children[0].get()) {
			if (cur->type == LogicalOperatorType::LOGICAL_GET) {
				unpruned_get = static_cast<const LogicalGet *>(cur);
				break;
			}
		}
		assert(unpruned_get != nullptr && unpruned_get->projected_columns.size() == 2);

		/* With kAllOptimizerPassesMask, all passes are skipped and plan still verifies */
		LogicalOptimizer opt_all_off(nullptr, nullptr,
									 yaap::kAllOptimizerPassesMask,
									 /*verify_plan=*/true);
		auto untouched = opt_all_off.Optimize(build_unused_col_plan());
		assert(untouched != nullptr);
		assert(untouched->type == LogicalOperatorType::LOGICAL_PROJECTION);
		assert(untouched->children.size() == 1 &&
			   untouched->children[0]->type == LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const LogicalGet *>(untouched->children[0].get())->projected_columns.size() == 2);
	}

	/* 10. DataFusion-inspired InvariantLevel, Root Schema Conservation, and LogicalPlanSignature */
	{
		/* (a) InvariantLevel::Always allows dependent joins; Executable rejects them */
		auto dep = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT, yaap::CorrelationMode::DEPENDENT);
		dep->children.push_back(make_get(80, "outer_df", 1));
		dep->children.push_back(make_get(81, "inner_df", 1));

		LogicalPlanVerifyOptions always_opts{};
		always_opts.level = yaap::InvariantLevel::Always;
		VerifyLogicalPlan(*dep, "df_always", always_opts);

		LogicalPlanVerifyOptions exec_opts{};
		exec_opts.level = yaap::InvariantLevel::Executable;
		expect_verify_throws(*dep, exec_opts);

		/* (b) Logical root schema conservation */
		auto build_proj_root = [&](size_t base_tid, LogicalType col_type, size_t n_exprs) {
			auto g = make_get(base_tid, "t_root", 2);
			auto p = std::make_unique<LogicalProjection>(TableIndex{base_tid + 1});
			for (size_t i = 0; i < n_exprs; ++i) {
				p->output_names.push_back("c" + std::to_string(i));
				p->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					ColumnBinding{TableIndex{base_tid}, ProjectionIndex{i}},
					"t_root", "c" + std::to_string(i), col_type));
			}
			p->children.push_back(std::move(g));
			return p;
		};
		auto r1 = build_proj_root(90, LogicalType::Integer(), 1);
		auto r1_same = build_proj_root(92, LogicalType::Integer(), 1);
		auto r1_wide = build_proj_root(94, LogicalType::Integer(), 2);
		auto r1_str = build_proj_root(96, LogicalType::Varchar(), 1);

		const auto s1 = yaap::CaptureLogicalRootSchema(*r1);
		const auto s1_same = yaap::CaptureLogicalRootSchema(*r1_same);
		const auto s1_wide = yaap::CaptureLogicalRootSchema(*r1_wide);
		const auto s1_str = yaap::CaptureLogicalRootSchema(*r1_str);
		assert(s1.IsKnown() && s1.status == yaap::SchemaCaptureStatus::Known && s1.types.size() == 1);
		yaap::AssertLogicalRootSchemaCompatible(s1, s1_same, "root_same");

		bool caught_width = false;
		try {
			yaap::AssertLogicalRootSchemaCompatible(s1, s1_wide, "root_width");
		} catch (const InternalPlanInvariantException &) {
			caught_width = true;
		}
		assert(caught_width);

		bool caught_type = false;
		try {
			yaap::AssertLogicalRootSchemaCompatible(s1, s1_str, "root_type");
		} catch (const InternalPlanInvariantException &) {
			caught_type = true;
		}
		assert(caught_type);

		/* (c) Physical root schema conservation & CheckPhysicalPlanInvariants stage context */
		std::vector<LogicalType> phys_a{LogicalType::Integer(), LogicalType::Bigint()};
		std::vector<LogicalType> phys_b{LogicalType::Integer(), LogicalType::Bigint()};
		std::vector<LogicalType> phys_bad_len{LogicalType::Integer()};
		std::vector<LogicalType> phys_bad_type{LogicalType::Integer(), LogicalType::Varchar()};
		yaap::AssertPhysicalRootSchemaCompatible(phys_a, phys_b, "phys_same");

		bool caught_phys_len = false;
		try {
			yaap::AssertPhysicalRootSchemaCompatible(phys_a, phys_bad_len, "phys_len");
		} catch (const InternalPlanInvariantException &ex) {
			caught_phys_len = std::string(ex.what()).find("phys_len") != std::string::npos;
		}
		assert(caught_phys_len);

		bool caught_phys_type = false;
		try {
			yaap::AssertPhysicalRootSchemaCompatible(phys_a, phys_bad_type, "phys_type");
		} catch (const InternalPlanInvariantException &ex) {
			caught_phys_type = std::string(ex.what()).find("phys_type") != std::string::npos;
		}
		assert(caught_phys_type);

		/* (d) LogicalPlanSignature determinism and sensitivity */
		auto sig_a1 = yaap::ComputeLogicalPlanSignature(*build_proj_root(90, LogicalType::Integer(), 1));
		auto sig_a2 = yaap::ComputeLogicalPlanSignature(*build_proj_root(90, LogicalType::Integer(), 1));
		auto sig_b = yaap::ComputeLogicalPlanSignature(*build_proj_root(90, LogicalType::Integer(), 2));
		assert(sig_a1 == sig_a2);
		assert(!(sig_a1 == sig_b));
		assert(yaap::LogicalPlanSignatureHash{}(sig_a1) == yaap::LogicalPlanSignatureHash{}(sig_a2));
	}

	/* 11. Post-review tightenings: Delim outer_bindings, CTE type propagation, SetOp branch width,
	 *     EXTERNAL/BPCHAR type precision, root schema loss/projected_columns, and full operator hashing */
	{
		/* (a) LogicalDelimJoin + LogicalDelimGet: valid outer_bindings pass, dangling outer_bindings rejected */
		auto build_delim_plan = [&](size_t outer_ref_tid) {
			auto dj = std::make_unique<LogicalComparisonJoin>(yaap::JOIN_SEMI, yaap::CorrelationMode::DELIM);
			dj->correlated_columns = {ColumnBinding{TableIndex{200}, ProjectionIndex{0}}};
			dj->children.push_back(make_get(200, "delim_lhs", 2));

			auto dg = std::make_unique<LogicalDelimGet>(TableIndex{201});
			dg->correlated_columns = {ColumnBinding{TableIndex{201}, ProjectionIndex{0}}};
			dg->outer_bindings = {ColumnBinding{TableIndex{outer_ref_tid}, ProjectionIndex{0}}};
			dg->output_names = {"c0"};
			dg->output_types = {LogicalType::Integer()};
			dj->children.push_back(std::move(dg));
			return dj;
		};
		VerifyLogicalPlan(*build_delim_plan(200), "delim_valid_outer");
		expect_verify_throws(*build_delim_plan(999));

		/* Dangling LogicalDelimJoin::correlated_columns rejected */
		auto bad_dj = build_delim_plan(200);
		bad_dj->correlated_columns = {ColumnBinding{TableIndex{999}, ProjectionIndex{0}}};
		expect_verify_throws(*bad_dj);

		/* (b) CTE column type check + producer type propagation when LogicalCTERef::output_types is empty */
		{
			auto mat = std::make_unique<LogicalMaterializedCTE>(TableIndex{210}, "cte_typed");
			mat->output_bindings = {ColumnBinding{TableIndex{211}, ProjectionIndex{0}}};
			mat->output_names = {"c0"};
			mat->children.push_back(make_get(211, "cte_src_typed", 1));

			auto bad_type_ref = std::make_unique<LogicalCTERef>(TableIndex{212}, TableIndex{210}, "cte_typed");
			bad_type_ref->output_names = {"c0"};
			bad_type_ref->output_types = {ColumnTypeInfo{LogicalType::Varchar()}};
			mat->children.push_back(std::move(bad_type_ref));
			expect_verify_throws(*mat);
		}
		{
			auto mat = std::make_unique<LogicalMaterializedCTE>(TableIndex{215}, "cte_infer");
			mat->output_bindings = {ColumnBinding{TableIndex{216}, ProjectionIndex{0}}};
			mat->output_names = {"c0"};
			mat->children.push_back(make_get(216, "cte_src_infer", 1));

			/* Empty LogicalCTERef::output_types (as emitted by CSE) inherits Integer from producer */
			auto cse_ref = std::make_unique<LogicalCTERef>(TableIndex{217}, TableIndex{215}, "cte_infer");
			cse_ref->output_names = {"c0"};
			auto consumer_proj = std::make_unique<LogicalProjection>(TableIndex{218});
			consumer_proj->output_names = {"bad_consumer"};
			consumer_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				ColumnBinding{TableIndex{217}, ProjectionIndex{0}}, "cte_infer", "c0", LogicalType::Varchar()));
			consumer_proj->children.push_back(std::move(cse_ref));
			mat->children.push_back(std::move(consumer_proj));
			expect_verify_throws(*mat);
		}

		/* (c) LogicalSetOperation branch positional width mismatch rejected */
		{
			auto setop = std::make_unique<yaap::LogicalSetOperation>(
				TableIndex{220}, yaap::SetOperationType::UNION, /*all=*/true);
			setop->output_names = {"c0", "c1"};
			setop->output_types = {LogicalType::Integer(), LogicalType::Integer()};
			setop->children.push_back(make_get(221, "u_left_2col", 2));
			setop->children.push_back(make_get(222, "u_right_1col", 1));
			expect_verify_throws(*setop);
		}

		/* (d) EXTERNAL ext_handle mismatch & BPCHAR length root schema conservation */
		{
			const auto ext_a = LogicalType::External(
				101, yaap::core::PhysicalType::STRING, 0, LogicalType::kFullCaps);
			const auto ext_b = LogicalType::External(
				102, yaap::core::PhysicalType::STRING, 0, LogicalType::kFullCaps);
			auto g = std::make_unique<LogicalGet>(TableIndex{230}, 2230u, "t_ext");
			g->output_names = {"e0"};
			g->output_types = {ColumnTypeInfo{ext_a}};
			g->projected_columns = {ProjectionIndex{0}};
			auto p = std::make_unique<LogicalProjection>(TableIndex{231});
			p->output_names = {"e0"};
			p->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				ColumnBinding{TableIndex{230}, ProjectionIndex{0}}, "t_ext", "e0", ext_b));
			p->children.push_back(std::move(g));
			expect_verify_throws(*p);

			yaap::LogicalRootSchema bp4{yaap::SchemaCaptureStatus::Known, {LogicalType::Bpchar(4)}, {"c0"}};
			yaap::LogicalRootSchema bp6{yaap::SchemaCaptureStatus::Known, {LogicalType::Bpchar(6)}, {"c0"}};
			bool caught_bpchar_len = false;
			try {
				yaap::AssertLogicalRootSchemaCompatible(bp4, bp6, "bpchar_root");
			} catch (const InternalPlanInvariantException &) {
				caught_bpchar_len = true;
			}
			assert(caught_bpchar_len);
		}

		/* (e) Root schema loss, KnownEmpty 0-col schemas, column-name swaps, valid->Invalid degradation,
		 *     and root LogicalGet projected_columns */
		{
			yaap::LogicalRootSchema valid_s{yaap::SchemaCaptureStatus::Known, {LogicalType::Integer()}, {"id"}};
			yaap::LogicalRootSchema lost_s{yaap::SchemaCaptureStatus::Unsupported, {}, {}};
			bool caught_lost_logical = false;
			try {
				yaap::AssertLogicalRootSchemaCompatible(valid_s, lost_s, "lost_root");
			} catch (const InternalPlanInvariantException &) {
				caught_lost_logical = true;
			}
			assert(caught_lost_logical);

			/* 0-column KnownEmpty schema (e.g. SELECT FROM t) is explicitly tracked */
			auto empty_proj = std::make_unique<LogicalProjection>(TableIndex{238});
			empty_proj->children.push_back(make_get(237, "t_zero_col", 1));
			const auto s_zero = yaap::CaptureLogicalRootSchema(*empty_proj);
			assert(s_zero.IsKnown() && s_zero.status == yaap::SchemaCaptureStatus::KnownEmpty && s_zero.types.empty());
			yaap::AssertLogicalRootSchemaCompatible(s_zero, s_zero, "zero_col_same");

			bool caught_zero_to_one = false;
			try {
				yaap::AssertLogicalRootSchemaCompatible(s_zero, valid_s, "zero_to_one");
			} catch (const InternalPlanInvariantException &) {
				caught_zero_to_one = true;
			}
			assert(caught_zero_to_one);

			/* Swapped column names with identical types rejected */
			yaap::LogicalRootSchema named_a{
				yaap::SchemaCaptureStatus::Known,
				{LogicalType::Integer(), LogicalType::Integer()},
				{"customer_id", "region_id"}};
			yaap::LogicalRootSchema named_swapped{
				yaap::SchemaCaptureStatus::Known,
				{LogicalType::Integer(), LogicalType::Integer()},
				{"region_id", "customer_id"}};
			bool caught_name_swap = false;
			try {
				yaap::AssertLogicalRootSchemaCompatible(named_a, named_swapped, "name_swap");
			} catch (const InternalPlanInvariantException &) {
				caught_name_swap = true;
			}
			assert(caught_name_swap);

			/* Valid type degrading to LogicalType::Invalid() rejected in both logical & physical checks */
			yaap::LogicalRootSchema degraded_inv{
				yaap::SchemaCaptureStatus::Known, {LogicalType::Invalid()}, {"id"}};
			bool caught_logical_inv = false;
			try {
				yaap::AssertLogicalRootSchemaCompatible(valid_s, degraded_inv, "logical_inv");
			} catch (const InternalPlanInvariantException &) {
				caught_logical_inv = true;
			}
			assert(caught_logical_inv);

			bool caught_phys_inv = false;
			try {
				yaap::AssertPhysicalRootSchemaCompatible(
					{LogicalType::Integer()}, {LogicalType::Invalid()}, "phys_inv");
			} catch (const InternalPlanInvariantException &) {
				caught_phys_inv = true;
			}
			assert(caught_phys_inv);

			bool caught_empty_phys = false;
			try {
				yaap::AssertPhysicalRootSchemaCompatible(
					{LogicalType::Integer()}, {}, "empty_phys_root");
			} catch (const InternalPlanInvariantException &) {
				caught_empty_phys = true;
			}
			assert(caught_empty_phys);

			auto g2 = make_get(240, "root_get", 2);
			const auto s_before = yaap::CaptureLogicalRootSchema(*g2);
			g2->projected_columns = {ProjectionIndex{0}};
			const auto s_pruned = yaap::CaptureLogicalRootSchema(*g2);
			assert(s_before.IsKnown() && s_before.types.size() == 2);
			assert(s_pruned.IsKnown() && s_pruned.types.size() == 1);
			bool caught_root_get_prune = false;
			try {
				yaap::AssertLogicalRootSchemaCompatible(s_before, s_pruned, "root_get_prune");
			} catch (const InternalPlanInvariantException &) {
				caught_root_get_prune = true;
			}
			assert(caught_root_get_prune);
		}

		/* (f) LogicalPlanSignature sensitivity on LogicalDistinct and LogicalDelimGet::outer_bindings */
		{
			auto make_distinct = [](size_t col_idx) {
				auto d = std::make_unique<yaap::LogicalDistinct>();
				d->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					ColumnBinding{TableIndex{250}, ProjectionIndex{col_idx}},
					"t250", "c", LogicalType::Integer()));
				d->children.push_back(std::make_unique<LogicalGet>(TableIndex{250}, 2250u, "t250"));
				return d;
			};
			const auto dsig0 = yaap::ComputeLogicalPlanSignature(*make_distinct(0));
			const auto dsig1 = yaap::ComputeLogicalPlanSignature(*make_distinct(1));
			assert(!(dsig0 == dsig1));

			auto dj0 = build_delim_plan(200);
			auto dj1 = build_delim_plan(200);
			static_cast<LogicalDelimGet *>(dj1->children[1].get())->outer_bindings[0].column_index =
				ProjectionIndex{1};
			assert(!(yaap::ComputeLogicalPlanSignature(*dj0) ==
					 yaap::ComputeLogicalPlanSignature(*dj1)));
		}
	}
}

static void
TestOptimizerAuditM3Invariants()
{
	using yaap::BoundAggregateExpression;
	using yaap::BoundColumnRefExpression;
	using yaap::BoundConstantExpression;
	using yaap::BoundFunctionExpression;
	using yaap::BoundParamExpression;
	using yaap::BoundSubqueryExpression;
	using yaap::ColumnBinding;
	using yaap::ColumnTypeInfo;
	using yaap::InternalPlanInvariantException;
	using yaap::InvariantLevel;
	using yaap::LogicalGet;
	using yaap::LogicalPlanVerifyOptions;
	using yaap::LogicalProjection;
	using yaap::LogicalSetOperation;
	using yaap::LogicalValues;
	using yaap::ParamKind;
	using yaap::ProjectionIndex;
	using yaap::TableIndex;

	auto expect_invariant_throw = [](auto &&fn) {
		bool threw = false;
		try {
			fn();
		} catch (const InternalPlanInvariantException &) {
			threw = true;
		}
		assert(threw);
	};

	auto make_get2 = [](size_t tid) {
		auto g = std::make_unique<LogicalGet>(TableIndex{tid}, static_cast<unsigned int>(8000u + tid), "m3_t");
		g->output_names = {"c0", "c1"};
		g->output_types = {ColumnTypeInfo{LogicalType::Integer()}, ColumnTypeInfo{LogicalType::Integer()}};
		g->projected_columns = {ProjectionIndex{0}};
		return g;
	};

	/* 1. LogicalGet projected_columns visibility: filter may reference unprojected c1,
	 *    but parent Projection referencing unprojected c1 MUST fail VerifyLogicalPlan. */
	{
		auto g = make_get2(1);
		g->filters.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{1}}, "m3_t", "c1", LogicalType::Integer()),
			std::make_unique<BoundConstantExpression>(Value::Integer(1, "1"))));
		yaap::VerifyLogicalPlan(*g, "M3::GetFilterUnprojectedOk");

		auto bad_proj = std::make_unique<LogicalProjection>(TableIndex{2});
		bad_proj->output_names = {"c1"};
		bad_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{1}}, "m3_t", "c1", LogicalType::Integer()));
		bad_proj->children.push_back(std::move(g));
		expect_invariant_throw([&]() {
			yaap::VerifyLogicalPlan(*bad_proj, "M3::ParentRefUnprojectedMustFail");
		});
	}

	/* 2. Executable invariants: reject nullptr expr, Invalid return_type, BOUND_SUBQUERY,
	 *    ParamKind::SUBLINK, winref != 0, __deferred_*, and BOUND_AGGREGATE outside LogicalAggregate. */
	{
		auto make_proj = [&](std::unique_ptr<yaap::Expression> expr) {
			auto p = std::make_unique<LogicalProjection>(TableIndex{10});
			p->output_names = {"x"};
			p->expressions.push_back(std::move(expr));
			p->children.push_back(make_get2(11));
			return p;
		};
		expect_invariant_throw([&]() {
			yaap::VerifyLogicalPlan(*make_proj(nullptr), "M3::NullExpr");
		});
		{
			auto inv_c = std::make_unique<BoundConstantExpression>(Value::Integer(1, "1"));
			inv_c->return_type = LogicalType::Invalid();
			expect_invariant_throw([&]() {
				yaap::VerifyLogicalPlan(*make_proj(std::move(inv_c)), "M3::InvalidType");
			});
		}
		{
			auto subq = std::make_unique<BoundSubqueryExpression>(0, "sub");
			subq->return_type = LogicalType::Integer();
			expect_invariant_throw([&]() {
				yaap::VerifyLogicalPlan(*make_proj(std::move(subq)), "M3::BoundSubquery");
			});
		}
		{
			auto sp = std::make_unique<BoundParamExpression>(
				1, 23, -1, 0, "$sub", LogicalType::Integer(), ParamKind::SUBLINK);
			expect_invariant_throw([&]() {
				yaap::VerifyLogicalPlan(*make_proj(std::move(sp)), "M3::SublinkParam");
			});
		}
		{
			auto wf = std::make_unique<BoundFunctionExpression>("row_number");
			wf->return_type = LogicalType::Bigint();
			wf->winref = 1;
			expect_invariant_throw([&]() {
				yaap::VerifyLogicalPlan(*make_proj(std::move(wf)), "M3::WinrefNonZero");
			});
		}
		{
			auto df = std::make_unique<BoundFunctionExpression>("__deferred_array_agg");
			df->return_type = LogicalType::Integer();
			expect_invariant_throw([&]() {
				yaap::VerifyLogicalPlan(*make_proj(std::move(df)), "M3::DeferredFn");
			});
		}
		{
			const auto cnt_fn = AggregateRegistry::Instance().Resolve(
				"count", {}, true, LogicalType::Bigint());
			auto agg_e = std::make_unique<BoundAggregateExpression>(
				"count", cnt_fn, false, LogicalType::Bigint());
			expect_invariant_throw([&]() {
				yaap::VerifyLogicalPlan(*make_proj(std::move(agg_e)), "M3::AggOutsideAggregate");
			});
		}
	}

	/* 3. StoragePhysicalType bank mismatch (kFlagBpcharSingleByte) and root name erasure detection */
	{
		LogicalType bp1 = LogicalType::Bpchar(1);
		bp1.flags |= yaap::core::kFlagBpcharSingleByte;
		LogicalType bp_str = LogicalType::Bpchar(4);
		assert(bp1.SameLogicalKind(bp_str));
		assert(bp1.StoragePhysicalType() != bp_str.StoragePhysicalType());

		auto g = std::make_unique<LogicalGet>(TableIndex{20}, 8020u, "bp_t");
		g->output_names = {"ch"};
		g->output_types = {ColumnTypeInfo{bp1}};
		g->projected_columns = {ProjectionIndex{0}};
		auto p = std::make_unique<LogicalProjection>(TableIndex{21});
		p->output_names = {"ch"};
		p->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{20}, ProjectionIndex{0}}, "bp_t", "ch", bp_str));
		p->children.push_back(std::move(g));
		expect_invariant_throw([&]() {
			yaap::VerifyLogicalPlan(*p, "M3::BpcharBankFlip");
		});

		yaap::LogicalRootSchema s1;
		s1.status = yaap::SchemaCaptureStatus::Known;
		s1.types = {LogicalType::Integer()};
		s1.names = {"important_col"};
		yaap::LogicalRootSchema s2 = s1;
		s2.names = {""};
		expect_invariant_throw([&]() {
			yaap::AssertLogicalRootSchemaCompatible(s1, s2, "M3::NameErasure");
		});
	}

	/* 4. BoundSubqueryExpression::Copy throws if subquery_plan != nullptr, and
	 *    CloneExpressionWithBindingReplacements preserves not_null. */
	{
		BoundSubqueryExpression subq(0, "live");
		subq.return_type = LogicalType::Integer();
		subq.subquery_plan = make_get2(30);
		expect_invariant_throw([&]() { (void) subq.Copy(); });

		auto cr = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{31}, ProjectionIndex{0}}, "t", "c", LogicalType::Integer());
		cr->not_null = true;
		std::map<yaap::BindingKey, ColumnBinding> rep{
			{{31, 0}, ColumnBinding{TableIndex{32}, ProjectionIndex{1}}}};
		auto cloned = yaap::CloneExpressionWithBindingReplacements(cr.get(), rep);
		assert(cloned && cloned->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		assert(static_cast<const BoundColumnRefExpression *>(cloned.get())->not_null);
	}

	/* 5. LogicalPlanSignature covers convert_mark_to_semi, ProjectionGuardSpec, and not_null. */
	{
		auto p0 = std::make_unique<LogicalProjection>(TableIndex{40});
		auto c0 = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{41}, ProjectionIndex{0}}, "t", "c", LogicalType::Integer());
		c0->not_null = false;
		p0->expressions.push_back(std::move(c0));
		p0->children.push_back(make_get2(41));

		auto p1 = std::make_unique<LogicalProjection>(TableIndex{40});
		auto c1 = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{41}, ProjectionIndex{0}}, "t", "c", LogicalType::Integer());
		c1->not_null = true;
		p1->expressions.push_back(std::move(c1));
		p1->children.push_back(make_get2(41));
		assert(!(yaap::ComputeLogicalPlanSignature(*p0) ==
				 yaap::ComputeLogicalPlanSignature(*p1)));

	}
}

static void
TestOptimizerAuditM4TraceDiff()
{
	using namespace yaap;

	// 1. FormatLogicalPlanTree produces deterministic indented representation.
	auto get = std::make_unique<LogicalGet>(TableIndex{1}, 1001, "orders");
	get->output_names = {"id", "amt"};
	get->output_types = {ColumnTypeInfo{LogicalType::Integer()}, ColumnTypeInfo{LogicalType::Bigint()}};
	get->projected_columns = {ProjectionIndex{0}};
	auto filt = std::make_unique<LogicalFilter>();
	filt->expressions.push_back(MakeBoundComparison(
		"=",
		std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "orders", "id", LogicalType::Integer()),
		std::make_unique<BoundConstantExpression>(Value::Integer(42))));
	filt->children.push_back(std::move(get));
	auto proj = std::make_unique<LogicalProjection>(TableIndex{2});
	proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
		ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "orders", "id", LogicalType::Integer()));
	proj->children.push_back(std::move(filt));

	const std::string formatted = FormatLogicalPlanTree(*proj);
	assert(formatted.find("LogicalProjection") != std::string::npos);
	assert(formatted.find("LogicalFilter") != std::string::npos);
	assert(formatted.find("LogicalGet") != std::string::npos);
	assert(formatted.find("orders") != std::string::npos);
	assert(formatted == FormatLogicalPlanTree(*proj));

	// 2. LogicalOptimizer logs before/after tree diff when OptimizerTraceEnabled().
	static std::vector<std::string> captured_logs;
	captured_logs.clear();
	SetOptimizerTraceLogger(
		[](const char *msg) {
			if (msg != nullptr)
				captured_logs.emplace_back(msg);
		},
		[]() { return true; });

	// Build a plan that FilterPushdown / ConstantSimplification mutates.
	auto get2 = std::make_unique<LogicalGet>(TableIndex{10}, 1002, "items");
	get2->output_names = {"k"};
	get2->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
	auto filt2 = std::make_unique<LogicalFilter>();
	filt2->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Boolean(true)));
	filt2->children.push_back(std::move(get2));
	auto proj2 = std::make_unique<LogicalProjection>(TableIndex{11});
	proj2->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
		ColumnBinding{TableIndex{10}, ProjectionIndex{0}}, "items", "k", LogicalType::Integer()));
	proj2->children.push_back(std::move(filt2));

	LogicalOptimizer opt;
	auto optimized = opt.Optimize(std::move(proj2));
	SetOptimizerTraceLogger(nullptr, nullptr);
	assert(optimized != nullptr);

	bool saw_diff_log = false;
	for (const auto &line : captured_logs)
	{
		if (line.find("--- before ---") != std::string::npos &&
			line.find("--- after ---") != std::string::npos)
		{
			saw_diff_log = true;
			break;
		}
	}
	assert(saw_diff_log);
}

static void
TestOptimizerAuditR3PassFrameworkAndPhysicalPipeline()
{
	using namespace yaap;

	// 1. ParseDisabledOptimizers recognizes "partition_pruning" as a first-class OptimizerPass.
	uint64_t mask = 0;
	std::string err;
	assert(ParseDisabledOptimizers("partition_pruning", mask, err));
	assert(mask == OptimizerPassBit(OptimizerPass::PARTITION_PRUNING));
	assert(std::string(OptimizerPassName(OptimizerPass::PARTITION_PRUNING)) == "partition_pruning");

	// 2. PartitionPruningRule honors disabled_passes while pruning when enabled.
	class MockPruner final : public PartitionPruner {
	public:
		mutable size_t calls = 0;
		std::vector<PartitionLeafSpec> PruneLogicalGet(const LogicalGet &get) const override
		{
			++calls;
			if (get.partitions.size() > 1 && !get.filters.empty())
				return {get.partitions[0]};
			return get.partitions;
		}
	};

	auto make_partitioned_plan = []() {
		auto g = std::make_unique<LogicalGet>(TableIndex{1}, 6001u, "part_sales");
		g->output_names = {"k", "v"};
		g->output_types = {
			ColumnTypeInfo{LogicalType::Integer()},
			ColumnTypeInfo{LogicalType::Integer()}};
		g->projected_columns = {ProjectionIndex{0}, ProjectionIndex{1}};
		g->is_partitioned = true;
		g->SetBaseCardinality(2000);
		g->partitions = {
			PartitionLeafSpec{6101u, {1, 2}, 100u},
			PartitionLeafSpec{6102u, {1, 2}, 1900u},
		};
		g->filters.push_back(MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
				"part_sales", "k", LogicalType::Integer()),
			std::make_unique<BoundConstantExpression>(Value::Integer(1, "1"))));
		return g;
	};

	MockPruner pruner_enabled;
	LogicalOptimizer opt_enabled(nullptr, &pruner_enabled, /*disabled_passes=*/0, /*verify_plan=*/true);
	auto out_enabled = opt_enabled.Optimize(make_partitioned_plan());
	assert(pruner_enabled.calls >= 1);
	assert(out_enabled != nullptr && out_enabled->type == LogicalOperatorType::LOGICAL_GET);
	assert(static_cast<const LogicalGet *>(out_enabled.get())->partitions.size() == 1);

	MockPruner pruner_disabled;
	LogicalOptimizer opt_disabled(
		nullptr, &pruner_disabled,
		OptimizerPassBit(OptimizerPass::PARTITION_PRUNING), /*verify_plan=*/true);
	auto out_disabled = opt_disabled.Optimize(make_partitioned_plan());
	assert(pruner_disabled.calls == 0);
	assert(out_disabled != nullptr && out_disabled->type == LogicalOperatorType::LOGICAL_GET);
	assert(static_cast<const LogicalGet *>(out_disabled.get())->partitions.size() == 2);

	// 3. OptimizerRule::Optimize(plan, changed) reports changed == false on a no-op plan.
	SemiJoinSimplification sjs;
	bool sjs_changed = true;
	auto noop_out = sjs.Optimize(make_partitioned_plan(), sjs_changed);
	assert(noop_out != nullptr);
	assert(!sjs_changed);
}

void
TestOptimizerAuditReviewFixes()
{
	using namespace yaap;

	// 1. LOGICAL_CROSS_PRODUCT must not leak LHS bindings into RHS scope.
	{
		auto lhs = std::make_unique<LogicalGet>(TableIndex{1}, 7001u, "lhs");
		lhs->output_names = {"a"};
		lhs->output_types = {ColumnTypeInfo{LogicalType::Integer()}};

		auto rhs_scan = std::make_unique<LogicalGet>(TableIndex{2}, 7002u, "rhs");
		rhs_scan->output_names = {"b"};
		rhs_scan->output_types = {ColumnTypeInfo{LogicalType::Integer()}};

		// RHS filter erroneously references LHS column (1, 0).
		auto rhs_flt = std::make_unique<LogicalFilter>();
		rhs_flt->expressions.push_back(MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
				"lhs", "a", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{2}, ProjectionIndex{0}},
				"rhs", "b", LogicalType::Integer())));
		rhs_flt->children.push_back(std::move(rhs_scan));

		auto cp = std::make_unique<LogicalCrossProduct>();
		cp->children.push_back(std::move(lhs));
		cp->children.push_back(std::move(rhs_flt));

		bool threw = false;
		try {
			VerifyLogicalPlan(*cp, "TestCrossProductScope");
		} catch (const InternalPlanInvariantException &) {
			threw = true;
		}
		assert(threw);
	}

	// 2. PhysicalPlanner::CreatePlan prunes physical scan columns BEFORE
	//    SelectTableAccessPath, and SelectPhysicalAccessPaths reports order elision.
	{
		class InspectPrunedAccessPathProvider final : public AccessPathProvider {
		public:
			mutable size_t seen_projected_count = 0;
			bool grant_ordered_index = false;
			bool SelectTableAccessPath(
				const TableAccessPathRequest &req,
				TableAccessPath &out_path) const override
			{
				if (req.projected_columns != nullptr) {
					seen_projected_count = req.projected_columns->size();
				}
				if (grant_ordered_index && req.order_req != nullptr && !req.order_req->keys.empty()) {
					out_path.method = TableAccessMethod::INDEX_SCAN;
					out_path.preserves_order = true;
					return true;
				}
				return false;
			}
		};

		auto make_scan_proj = []() {
			auto scan = std::make_unique<LogicalGet>(TableIndex{1}, 7010u, "t");
			scan->output_names = {"c0", "c1", "c2"};
			scan->output_types = {
				ColumnTypeInfo{LogicalType::Integer()},
				ColumnTypeInfo{LogicalType::Integer()},
				ColumnTypeInfo{LogicalType::Integer()}};
			scan->projected_columns = {
				ProjectionIndex{0}, ProjectionIndex{1}, ProjectionIndex{2}};
			scan->SetBaseCardinality(1000);
			auto proj = std::make_unique<LogicalProjection>(TableIndex{2});
			proj->output_names = {"c0"};
			proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
				"t", "c0", LogicalType::Integer()));
			proj->children.push_back(std::move(scan));
			return proj;
		};

		PhysicalPlanner planner;
		InspectPrunedAccessPathProvider provider;
		PhysicalPlan plan = planner.CreatePlan(
			make_scan_proj(), &provider, core::TypeRegistry{}, /*verify_plan=*/true);
		assert(!plan.Empty());
		assert(provider.seen_projected_count == 1);
		assert(!SelectPhysicalAccessPaths(plan, provider));

		// OrderBy elision path returns true and removes PhysicalOrderBy.
		auto scan2 = std::make_unique<LogicalGet>(TableIndex{1}, 7011u, "t2");
		scan2->output_names = {"c0", "c1"};
		scan2->output_types = {
			ColumnTypeInfo{LogicalType::Integer()},
			ColumnTypeInfo{LogicalType::Integer()}};
		scan2->SetBaseCardinality(1000);
		auto ord = std::make_unique<LogicalOrder>();
		OrderByNode ob;
		ob.expression = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
			"t2", "c0", LogicalType::Integer());
		ob.ascending = true;
		ob.nulls_first = false;
		ord->orders.push_back(std::move(ob));
		ord->children.push_back(std::move(scan2));

		PhysicalPlan plan2 = planner.CreatePlan(
			std::move(ord), nullptr, core::TypeRegistry{}, /*verify_plan=*/true);
		assert(!plan2.Empty());
		assert(plan2.root->type == PhysicalOperatorType::ORDER_BY);
		InspectPrunedAccessPathProvider ord_provider;
		ord_provider.grant_ordered_index = true;
		assert(SelectPhysicalAccessPaths(plan2, ord_provider));
		assert(plan2.root->type == PhysicalOperatorType::TABLE_SCAN);
	}

	// 3. AssertPhysicalRootSchemaCompatible rejects BPCHAR(1) StoragePhysicalType flips.
	{
		core::LogicalType bpchar_str = core::LogicalType::Bpchar(1);
		core::LogicalType bpchar_i8 = core::LogicalType::Bpchar(1);
		bpchar_i8.flags |= core::kFlagBpcharSingleByte;
		assert(bpchar_str.StoragePhysicalType() != bpchar_i8.StoragePhysicalType());
		bool threw = false;
		try {
			AssertPhysicalRootSchemaCompatible({bpchar_str}, {bpchar_i8}, "TestBpcharBankFlip");
		} catch (const InternalPlanInvariantException &) {
			threw = true;
		}
		assert(threw);
	}

	// 4. ComputeLogicalPlanSignature is sensitive to output column names.
	{
		auto scan = std::make_unique<LogicalGet>(TableIndex{1}, 7020u, "t3");
		scan->output_names = {"x"};
		scan->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
		auto proj = std::make_unique<LogicalProjection>(TableIndex{2});
		proj->output_names = {"alias_a"};
		proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
			"t3", "x", LogicalType::Integer()));
		proj->children.push_back(std::move(scan));

		const LogicalPlanSignature sig_a = ComputeLogicalPlanSignature(*proj);
		proj->output_names[0] = "alias_b";
		const LogicalPlanSignature sig_b = ComputeLogicalPlanSignature(*proj);
		assert(sig_a != sig_b);
	}
}

static void
TestOptimizerCorrectnessAuditFixes()
{
	const auto &freg = FunctionRegistry::Instance();

	auto make_get = [](size_t tid, const char *name, size_t ncols = 2, size_t card = 128) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tid}, static_cast<unsigned int>(12000u + tid), name);
		g->SetBaseCardinality(card);
		g->estimated_cardinality = card;
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(yaap::ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(yaap::ProjectionIndex{c});
		}
		return g;
	};

	auto make_native_eq = [&](size_t l_tid, size_t l_col, size_t r_tid, size_t r_col) {
		auto eq = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{l_tid}, yaap::ProjectionIndex{l_col}},
				"l", "c", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{r_tid}, yaap::ProjectionIndex{r_col}},
				"r", "c", LogicalType::Integer()));
		eq->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ));
		return eq;
	};

	auto make_is_not_null = [&](size_t tid, size_t col) {
		auto fn = std::make_unique<yaap::BoundFunctionExpression>("is_not_null");
		fn->return_type = LogicalType::Boolean();
		fn->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNotNull, "is_not_null",
			{LogicalType::Integer()}, LogicalType::Boolean());
		fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tid}, yaap::ProjectionIndex{col}},
			"r", "c", LogicalType::Integer()));
		return fn;
	};

	auto find_first_join_type = [](const yaap::LogicalOperator *root) -> int {
		std::vector<const yaap::LogicalOperator *> st{root};
		while (!st.empty())
		{
			const auto *cur = st.back();
			st.pop_back();
			if (!cur)
				continue;
			if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
				return static_cast<const yaap::LogicalComparisonJoin *>(cur)->join_type;
			for (const auto &ch : cur->children)
				st.push_back(ch.get());
		}
		return -1;
	};

	/* 1. Finding 1: OuterJoinSimplification must NOT push NULL-rejecting filters across
	 *    row-limiting LOGICAL_LIMIT, non-partition LOGICAL_WINDOW, or non-key DISTINCT ON. */
	{
		yaap::OuterJoinSimplification ojs;

		auto make_left_join = [&]() {
			auto lj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
			lj->conditions.push_back(make_native_eq(1, 0, 2, 0));
			lj->children.push_back(make_get(1, "oj_l", 1));
			lj->children.push_back(make_get(2, "oj_r", 1));
			return lj;
		};

		/* (a) Bounded LIMIT blocks simplification; unbounded LIMIT OFFSET 0 allows it. */
		{
			auto lim = std::make_unique<yaap::LogicalLimit>();
			lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(3, "3"));
			lim->children.push_back(make_left_join());
			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(make_is_not_null(2, 0));
			flt->children.push_back(std::move(lim));
			auto out = ojs.Optimize(std::move(flt));
			assert(find_first_join_type(out.get()) == yaap::JOIN_LEFT);

			auto unb = std::make_unique<yaap::LogicalLimit>();
			unb->limit_offset = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(0, "0"));
			unb->children.push_back(make_left_join());
			auto flt_ok = std::make_unique<yaap::LogicalFilter>();
			flt_ok->expressions.push_back(make_is_not_null(2, 0));
			flt_ok->children.push_back(std::move(unb));
			auto out_ok = ojs.Optimize(std::move(flt_ok));
			assert(find_first_join_type(out_ok.get()) == yaap::JOIN_INNER);
		}

		/* (b) LOGICAL_WINDOW allows active_filters ONLY on window partition keys. */
		for (bool part_on_rhs : {false, true})
		{
			auto win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{3});
			win->function_names.push_back("row_number");
			win->output_names.push_back("rn");
			yaap::WindowExprNode wn;
			wn.function_name = "row_number";
			wn.kind = yaap::WindowFunctionKind::ROW_NUMBER;
			wn.return_type = LogicalType::Bigint();
			win->window_exprs.push_back(std::move(wn));
			win->partitions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{part_on_rhs ? 2u : 1u}, yaap::ProjectionIndex{0}},
				"t", "c0", LogicalType::Integer()));
			win->children.push_back(make_left_join());
			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(make_is_not_null(2, 0));
			flt->children.push_back(std::move(win));
			auto out = ojs.Optimize(std::move(flt));
			assert(find_first_join_type(out.get()) == (part_on_rhs ? yaap::JOIN_INNER : yaap::JOIN_LEFT));
		}

		/* (c) DISTINCT ON (oj_l.c0) blocks RHS filter; full DISTINCT allows it. */
		{
			auto dist_on = std::make_unique<yaap::LogicalDistinct>();
			dist_on->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"oj_l", "c0", LogicalType::Integer()));
			dist_on->children.push_back(make_left_join());
			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(make_is_not_null(2, 0));
			flt->children.push_back(std::move(dist_on));
			auto out = ojs.Optimize(std::move(flt));
			assert(find_first_join_type(out.get()) == yaap::JOIN_LEFT);

			auto full_dist = std::make_unique<yaap::LogicalDistinct>();
			full_dist->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"oj_l", "c0", LogicalType::Integer()));
			full_dist->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"oj_r", "c0", LogicalType::Integer()));
			full_dist->children.push_back(make_left_join());
			auto flt_full = std::make_unique<yaap::LogicalFilter>();
			flt_full->expressions.push_back(make_is_not_null(2, 0));
			flt_full->children.push_back(std::move(full_dist));
			auto out_full = ojs.Optimize(std::move(flt_full));
			assert(find_first_join_type(out_full.get()) == yaap::JOIN_INNER);
		}
	}

	/* 2. Finding 2 & Finding 11: CommonSubplanElimination preserves positional width &
	 *    exact column order under UNION ALL, and LogicalPlanVerifier catches branch type swaps. */
	{
		yaap::CommonSubplanElimination cse;
		const auto cnt_fn = AggregateRegistry::Instance().Resolve(
			"count", {}, true, LogicalType::Bigint());

		auto make_agg_subplan = [&](size_t scan_tid, size_t grp_tid, size_t agg_tid) {
			auto g = make_get(scan_tid, "cse_fact", 1, 50000);
			g->relid = 7701u;
			g->filters.push_back(yaap::MakeBoundComparison(
				">",
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{scan_tid}, yaap::ProjectionIndex{0}},
					"cse_fact", "c0", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0"))));
			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{grp_tid}, yaap::TableIndex{agg_tid});
			agg->estimated_cardinality = 50;
			agg->group_names = {"k"};
			agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{scan_tid}, yaap::ProjectionIndex{0}},
				"cse_fact", "c0", LogicalType::Integer()));
			agg->aggregate_names = {"cnt"};
			agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_fn, false, LogicalType::Bigint()));
			agg->children.push_back(std::move(g));
			return agg;
		};

		/* (a) 2-branch UNION ALL (2 cols: INTEGER, BIGINT) topped by 1-col root projection:
		 *     also set agg_tid < grp_tid on canonical branch 0 so std::set<BindingKey> sorts
		 *     BIGINT (agg_tid=10) BEFORE INTEGER (grp_tid=20), testing BOTH width preservation
		 *     AND positional column-order preservation via wrapper LogicalProjection! */
		{
			auto b0 = make_agg_subplan(1, /*grp_tid=*/20, /*agg_tid=*/10);
			auto b1 = make_agg_subplan(2, /*grp_tid=*/40, /*agg_tid=*/30);
			auto setop = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{50}, yaap::SetOperationType::UNION, /*all=*/true);
			setop->output_names = {"k", "cnt"};
			setop->output_types = {LogicalType::Integer(), LogicalType::Bigint()};
			setop->children.push_back(std::move(b0));
			setop->children.push_back(std::move(b1));

			auto root_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{60});
			root_proj->output_names = {"only_k"};
			root_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{50}, yaap::ProjectionIndex{0}},
				"u", "k", LogicalType::Integer()));
			root_proj->children.push_back(std::move(setop));

			auto out = cse.Optimize(std::move(root_proj));
			assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
			assert(!out->children.empty() &&
			       out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
			yaap::VerifyLogicalPlan(*out, "cse_positional_union_all");
		}

		/* (b) Finding 11: LogicalPlanVerifier rejects LogicalSetOperation with swapped branch column types. */
		{
			auto good_g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{71}, 7711u, "u_good");
			good_g->output_names = {"i", "b"};
			good_g->output_types = {
				yaap::ColumnTypeInfo{LogicalType::Integer()},
				yaap::ColumnTypeInfo{LogicalType::Bigint()}};
			good_g->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

			auto bad_g = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{72}, 7712u, "u_bad");
			bad_g->output_names = {"b", "i"};
			bad_g->output_types = {
				yaap::ColumnTypeInfo{LogicalType::Bigint()},
				yaap::ColumnTypeInfo{LogicalType::Integer()}};
			bad_g->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

			auto bad_setop = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{73}, yaap::SetOperationType::UNION, /*all=*/true);
			bad_setop->output_names = {"i", "b"};
			bad_setop->output_types = {LogicalType::Integer(), LogicalType::Bigint()};
			bad_setop->children.push_back(std::move(good_g));
			bad_setop->children.push_back(std::move(bad_g));

			bool threw_type_mismatch = false;
			try {
				yaap::VerifyLogicalPlan(*bad_setop, "setop_branch_type_mismatch");
			} catch (const yaap::InternalPlanInvariantException &) {
				threw_type_mismatch = true;
			}
			assert(threw_type_mismatch);
		}
	}

	/* 3. Finding 5: PhysicalPlanner blocks Top-N dynamic scan filters (SCAN_BOUND &
	 *    HASH_AGG_PREFIX) and HashJoin runtime filters across throwing predicates/expressions. */
	{
		auto make_checked_div_filter = [&](size_t tid, size_t col) {
			auto div_fn = std::make_unique<yaap::BoundFunctionExpression>("/");
			div_fn->return_type = LogicalType::Integer();
			div_fn->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kDivI32Checked, "div",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			div_fn->children.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(100, "100")));
			div_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{tid}, yaap::ProjectionIndex{col}},
				"t", "d", LogicalType::Integer()));
			auto gt = yaap::MakeBoundComparison(
				">", std::move(div_fn),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
			gt->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, ">",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::GT));
			return gt;
		};

		/* (a) TopN SCAN_BOUND blocked across throwing PhysicalFilter, enabled on safe filter. */
		for (bool is_throwing : {true, false})
		{
			auto scan = make_get(1, "topn_src", 2, 100000);
			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->estimated_cardinality = 50000;
			if (is_throwing)
			{
				flt->expressions.push_back(make_checked_div_filter(1, 1));
			}
			else
			{
				auto safe_gt = yaap::MakeBoundComparison(
					">",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
						"topn_src", "c1", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
				safe_gt->bound_fn = freg.MakeNativeBoundFunction(
					NativeKernelId::kCmpI32, ">",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
					KernelBindData::Cmp(CmpKind::GT));
				flt->expressions.push_back(std::move(safe_gt));
			}
			flt->children.push_back(std::move(scan));

			auto ord = std::make_unique<yaap::LogicalOrder>();
			ord->estimated_cardinality = 50000;
			ord->orders.push_back(yaap::OrderByNode{
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
					"topn_src", "c0", LogicalType::Integer()),
				/*ascending=*/true, /*nulls_first=*/false});
			ord->children.push_back(std::move(flt));

			auto lim = std::make_unique<yaap::LogicalLimit>();
			lim->estimated_cardinality = 5;
			lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5, "5"));
			lim->children.push_back(std::move(ord));

			yaap::PhysicalPlanner pp;
			auto phys = pp.CreatePlan(std::move(lim), nullptr);
			assert(phys && phys.root->type == yaap::PhysicalOperatorType::TOP_N);
			const auto *topn = static_cast<const yaap::PhysicalTopN *>(phys.root.get());
			if (is_throwing)
				assert(topn->dynamic_filter.kind == yaap::PhysicalTopNDynamicFilterKind::NONE);
			else
				assert(topn->dynamic_filter.kind == yaap::PhysicalTopNDynamicFilterKind::SCAN_BOUND);
		}

		/* (b) TopN HASH_AGG_PREFIX blocked when PhysicalHashAggregate evaluates throwing SUM(100 / d). */
		{
			auto scan = make_get(1, "agg_topn_src", 2, 100000);
			auto div_fn = std::make_unique<yaap::BoundFunctionExpression>("/");
			div_fn->return_type = LogicalType::Integer();
			div_fn->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kDivI32Checked, "div",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			div_fn->children.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(100, "100")));
			div_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
				"agg_topn_src", "c1", LogicalType::Integer()));

			const auto sum_fn = AggregateRegistry::Instance().Resolve(
				"sum", {LogicalType::Integer()}, false, LogicalType::Bigint());
			auto sum_expr = std::make_unique<yaap::BoundAggregateExpression>(
				"sum", sum_fn, false, LogicalType::Bigint());
			sum_expr->children.push_back(std::move(div_fn));

			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{2}, yaap::TableIndex{3});
			agg->estimated_cardinality = 5000;
			agg->group_names = {"g0"};
			agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"agg_topn_src", "c0", LogicalType::Integer()));
			agg->aggregate_names = {"s"};
			agg->expressions.push_back(std::move(sum_expr));
			agg->children.push_back(std::move(scan));

			auto ord = std::make_unique<yaap::LogicalOrder>();
			ord->estimated_cardinality = 5000;
			ord->orders.push_back(yaap::OrderByNode{
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
					"grp", "g0", LogicalType::Integer()),
				true, false});
			ord->children.push_back(std::move(agg));

			auto lim = std::make_unique<yaap::LogicalLimit>();
			lim->estimated_cardinality = 5;
			lim->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5, "5"));
			lim->children.push_back(std::move(ord));

			yaap::PhysicalPlanner pp;
			auto phys = pp.CreatePlan(std::move(lim), nullptr);
			assert(phys && phys.root->type == yaap::PhysicalOperatorType::TOP_N);
			const auto *topn = static_cast<const yaap::PhysicalTopN *>(phys.root.get());
			assert(topn->dynamic_filter.kind == yaap::PhysicalTopNDynamicFilterKind::NONE);
		}
	}

	/* 4. Finding 6: Custom HOST_ADAPTER operators ("=", "<") must NOT trigger native
	 *    contradiction pruning, equality propagation, commutative canonicalization,
	 *    window rank_limit pushdown, RangeJoin lowering, or outer HashJoin equi-key validation. */
	{
		BoundFunction host_eq;
		host_eq.provider = FunctionProviderKind::HOST_ADAPTER;
		host_eq.host_payload = {42};
		host_eq.signature.name = "custom_parity_eq";
		host_eq.signature.arg_types = {LogicalType::Integer(), LogicalType::Integer()};
		host_eq.signature.return_type = LogicalType::Boolean();
		host_eq.properties.deterministic = true;
		host_eq.properties.default_null_behavior = true;
		host_eq.properties.can_throw_on_active_row = true;
		host_eq.properties.leakproof = false;

		BoundFunction host_lt = host_eq;
		host_lt.signature.name = "custom_lt";

		auto make_host_cmp_const = [&](const char *op, const BoundFunction &bf, int32_t v) {
			auto fn = std::make_unique<yaap::BoundFunctionExpression>(op, bf, LogicalType::Boolean());
			fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"t", "a", LogicalType::Integer()));
			fn->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
				Value::Integer(v, std::to_string(v))));
			return fn;
		};

		std::vector<std::unique_ptr<yaap::Expression>> host_conjs;
		host_conjs.push_back(make_host_cmp_const("=", host_eq, 1));
		host_conjs.push_back(make_host_cmp_const("=", host_eq, 2));
		assert(!yaap::HasContradictoryConjuncts(host_conjs));
		assert(!yaap::CanPropagateNativeEquality(
			static_cast<const yaap::BoundFunctionExpression *>(host_conjs[0].get())));

		/* CanonicalizeExpr preserves operand order on non-native "=". */
		auto noncomm_eq1 = std::make_unique<yaap::BoundFunctionExpression>(
			"=", host_eq, LogicalType::Boolean());
		noncomm_eq1->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{9}, yaap::ProjectionIndex{0}},
			"t9", "z", LogicalType::Integer()));
		noncomm_eq1->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"t1", "a", LogicalType::Integer()));
		auto noncomm_eq2 = std::make_unique<yaap::BoundFunctionExpression>(
			"=", host_eq, LogicalType::Boolean());
		noncomm_eq2->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"t1", "a", LogicalType::Integer()));
		noncomm_eq2->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{9}, yaap::ProjectionIndex{0}},
			"t9", "z", LogicalType::Integer()));
		bool canon_ok1 = true;
		bool canon_ok2 = true;
		const std::map<size_t, size_t> canon_map{{1, 1}, {9, 9}};
		const std::string c1 = yaap::CanonicalizeExpr(noncomm_eq1.get(), canon_map, canon_ok1);
		const std::string c2 = yaap::CanonicalizeExpr(noncomm_eq2.get(), canon_map, canon_ok2);
		assert(canon_ok1 && canon_ok2 && c1 != c2);

		/* WindowRankPushdown ignores non-native "<" on row_number(). */
		{
			auto win = std::make_unique<yaap::LogicalWindow>(yaap::TableIndex{3});
			win->function_names.push_back("row_number");
			win->output_names.push_back("rn");
			yaap::WindowExprNode wn;
			wn.function_name = "row_number";
			wn.kind = yaap::WindowFunctionKind::ROW_NUMBER;
			wn.return_type = LogicalType::Bigint();
			win->window_exprs.push_back(std::move(wn));
			win->children.push_back(make_get(1, "win_src", 1));

			auto hlt = std::make_unique<yaap::BoundFunctionExpression>("<", host_lt, LogicalType::Boolean());
			hlt->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{3}, yaap::ProjectionIndex{0}},
				"win", "rn", LogicalType::Bigint()));
			hlt->children.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(2, "2")));

			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->expressions.push_back(std::move(hlt));
			flt->children.push_back(std::move(win));

			yaap::WindowRankPushdown wrp;
			auto out = wrp.Optimize(std::move(flt));
			const auto *out_win = static_cast<const yaap::LogicalWindow *>(out->children[0].get());
			assert(out_win->rank_limit == 0);
		}

		/* PhysicalPlanner + PhysicalCapabilityValidator: INNER JOIN with host "=" or "<" stays
		 * valid zero-equi-key HASH_JOIN (never RangeJoin), while LEFT JOIN with only host "="
		 * is cleanly rejected by PhysicalCapabilityValidator. */
		{
			auto build_host_join = [&](int jtype, const char *op, const BoundFunction &bf) {
				auto lj = std::make_unique<yaap::LogicalComparisonJoin>(jtype);
				auto cmp = std::make_unique<yaap::BoundFunctionExpression>(op, bf, LogicalType::Boolean());
				cmp->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
					"l", "c0", LogicalType::Integer()));
				cmp->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
					"r", "c0", LogicalType::Integer()));
				lj->conditions.push_back(std::move(cmp));
				lj->children.push_back(make_get(1, "hj_l", 1, 64));
				lj->children.push_back(make_get(2, "hj_r", 1, 64));
				yaap::PhysicalPlanner pp;
				return pp.CreatePlan(std::move(lj), nullptr);
			};

			auto inner_lt_phys = build_host_join(yaap::JOIN_INNER, "<", host_lt);
			assert(inner_lt_phys && inner_lt_phys.root->type == yaap::PhysicalOperatorType::HASH_JOIN);
			assert(yaap::PhysicalCapabilityValidator::Validate(inner_lt_phys).supported);

			auto inner_eq_phys = build_host_join(yaap::JOIN_INNER, "=", host_eq);
			assert(inner_eq_phys && inner_eq_phys.root->type == yaap::PhysicalOperatorType::HASH_JOIN);
			assert(yaap::PhysicalCapabilityValidator::Validate(inner_eq_phys).supported);

			auto left_eq_phys = build_host_join(yaap::JOIN_LEFT, "=", host_eq);
			assert(left_eq_phys && left_eq_phys.root->type == yaap::PhysicalOperatorType::HASH_JOIN);
			const auto left_cap = yaap::PhysicalCapabilityValidator::Validate(left_eq_phys);
			assert(!left_cap.supported);
		}
	}

	/* 5. Finding 7 & Finding 8: BuildDecorrelatedLimitRowNumberFilter avoids INT64_MAX + 1
	 *    signed overflow, and DecorrelateDependentJoin rolls back partial mutations on failure. */
	{
		auto max_lim = std::make_unique<yaap::BoundConstantExpression>(
			Value::Bigint(std::numeric_limits<int64_t>::max(), "9223372036854775807"));
		auto off_one = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
		auto rn_flt = yaap::BuildDecorrelatedLimitRowNumberFilter(
			max_lim.get(), off_one.get(), yaap::TableIndex{88});
		assert(rn_flt != nullptr && rn_flt->type == yaap::ExpressionType::BOUND_FUNCTION);
		assert(static_cast<const yaap::BoundFunctionExpression *>(rn_flt.get())->function_name == ">");

		auto small_lim = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5, "5"));
		auto bounded_flt = yaap::BuildDecorrelatedLimitRowNumberFilter(
			small_lim.get(), off_one.get(), yaap::TableIndex{88});
		assert(bounded_flt != nullptr && bounded_flt->type == yaap::ExpressionType::BOUND_CONJUNCTION);

		/* Transactional rollback: PushDownProjection -> PushDownFilter extracts correlated filter,
		 * then PushDownLimit & FlattenDependentJoinWithDelimGet both reject correlated LIMIT outer.c0;
		 * original RHS (LogicalProjection -> LogicalFilter with 1 expr -> LogicalLimit) must stay intact! */
		auto outer_g = make_get(1, "dec_outer", 1);
		auto inner_g = make_get(2, "dec_inner", 1);
		auto bad_lim = std::make_unique<yaap::LogicalLimit>();
		bad_lim->limit_count = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"dec_outer", "c0", LogicalType::Integer());
		bad_lim->children.push_back(std::move(inner_g));

		auto corr_flt = std::make_unique<yaap::LogicalFilter>();
		corr_flt->expressions.push_back(make_native_eq(2, 0, 1, 0));
		corr_flt->children.push_back(std::move(bad_lim));

		auto rhs_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{3});
		rhs_proj->output_names = {"c0"};
		rhs_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"dec_inner", "c0", LogicalType::Integer()));
		rhs_proj->children.push_back(std::move(corr_flt));

		auto dep = std::make_unique<yaap::LogicalComparisonJoin>(
			yaap::JOIN_INNER, yaap::CorrelationMode::DEPENDENT);
		dep->correlated_columns.push_back(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}});
		dep->children.push_back(std::move(outer_g));
		dep->children.push_back(std::move(rhs_proj));

		bool changed = false;
		yaap::DecorrelateDependentJoin dec;
		auto rolled_back = dec.Optimize(std::move(dep), &changed);
		assert(!changed && rolled_back != nullptr);
		assert(rolled_back->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		       static_cast<const yaap::LogicalComparisonJoin *>(rolled_back.get())->IsDependent());
		const auto *rb_proj = static_cast<const yaap::LogicalProjection *>(rolled_back->children[1].get());
		assert(rb_proj->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION);
		assert(rb_proj->expressions.size() == 1);
		assert(rb_proj->children[0]->type == yaap::LogicalOperatorType::LOGICAL_FILTER);
		const auto *rb_flt = static_cast<const yaap::LogicalFilter *>(rb_proj->children[0].get());
		assert(rb_flt->expressions.size() == 1);
	}

	/* 6. Finding 9: Unreferenced invert_result=true JOIN_MARK is pruned to left child,
	 *    NEVER converted into row-filtering JOIN_ANTI. */
	{
		auto mj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_MARK);
		mj->mark_index = yaap::TableIndex{3};
		mj->invert_result = true;
		mj->null_aware_mark = false;
		mj->conditions.push_back(make_native_eq(1, 0, 2, 0));
		mj->children.push_back(make_get(1, "m_inv_l", 1));
		mj->children.push_back(make_get(2, "m_inv_r", 1));

		auto root_p = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{4});
		root_p->output_names = {"c0"};
		root_p->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"m_inv_l", "c0", LogicalType::Integer()));
		root_p->children.push_back(std::move(mj));

		bool norm_changed = false;
		auto out = yaap::NormalizeExistsStyleMarkJoins(std::move(root_p), &norm_changed);
		assert(norm_changed && out != nullptr);
		assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const yaap::LogicalGet *>(out->children[0].get())->table_index.index == 1);
	}

	/* 7. Finding 10: EagerAggregation re-resolves outer SUM bound_agg when input widens INT32 -> INT64. */
	{
		struct EagerStats final : yaap::StatsProvider {
			bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
			{
				const size_t card = (get.table_name == "fact_i32") ? 100000 : 100;
				out.cardinality = card;
				for (size_t i = 0; i < get.output_names.size(); ++i)
				{
					yaap::ColumnStats cs{};
					cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
					cs.base_cardinality = card;
					cs.base_table_index = get.table_index.index;
					cs.SetHasCatalogStats();
					cs.distinct.distinct_count = 100;
					cs.base_distinct_count = 100;
					cs.table_name = get.table_name;
					cs.column_name = get.output_names[i];
					out.column_stats[i] = cs;
				}
				return true;
			}
			double EstimateComparisonSelectivity(
				const yaap::ColumnStats &, const yaap::BoundConstantExpression *, const std::string &) const override
			{
				return 0.1;
			}
			double EstimateCombinedSelectivity(
				const yaap::ColumnStats &, const std::vector<yaap::ColumnFilterConstraint> &) const override
			{
				return -1.0;
			}
		};

		const LogicalType dec12_2 = LogicalType::Decimal(12, 2);
		const LogicalType dec38_2 = LogicalType::Decimal(38, 2);
		auto dim = make_get(1, "dim_i32", 2, 100);
		auto fact = make_get(2, "fact_i32", 2, 100000);
		fact->output_types[1] = yaap::ColumnTypeInfo{dec12_2};
		auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij->conditions.push_back(make_native_eq(1, 0, 2, 0));
		ij->children.push_back(std::move(dim));
		ij->children.push_back(std::move(fact));

		const auto sum_dec64 = AggregateRegistry::Instance().Resolve(
			"sum", {dec12_2}, false, dec38_2);
		auto sum_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"sum", sum_dec64, false, dec38_2);
		sum_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
			"fact_i32", "c1", dec12_2));

		auto agg = std::make_unique<yaap::LogicalAggregate>(yaap::TableIndex{3}, yaap::TableIndex{4});
		agg->group_names = {"g"};
		agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"dim_i32", "c1", LogicalType::Integer()));
		agg->aggregate_names = {"s"};
		agg->expressions.push_back(std::move(sum_expr));
		agg->children.push_back(std::move(ij));

		EagerStats estats;
		yaap::EagerAggregation ea(&estats);
		auto out = ea.Optimize(std::move(agg));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
		yaap::VerifyLogicalPlan(*out, "eager_agg_widened_re_resolve");
		const auto *outer_agg = static_cast<const yaap::LogicalAggregate *>(out.get());
		assert(outer_agg->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(outer_agg->children[0]->children[1]->type ==
		       yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
		const auto *outer_sum =
			static_cast<const yaap::BoundAggregateExpression *>(outer_agg->expressions[0].get());
		assert(outer_sum->children[0]->return_type == dec38_2);
		assert(outer_sum->bound_agg.Equals(
			AggregateRegistry::Instance().Resolve("sum", {dec38_2}, false, dec38_2)));
	}
}

static void
TestPr274To276ReviewFixRegressions()
{
	using namespace yaap;
	auto &freg = FunctionRegistry::Instance();

	auto make_get = [](size_t tid, const std::string &name, size_t ncols = 2, uint64_t card = 100) {
		auto g = std::make_unique<LogicalGet>(TableIndex{tid}, static_cast<uint32_t>(9800 + tid), name);
		g->estimated_cardinality = card;
		for (size_t i = 0; i < ncols; ++i)
		{
			g->output_names.push_back("c" + std::to_string(i));
			g->output_types.push_back(ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(ProjectionIndex{i});
		}
		return g;
	};

	auto make_native_eq = [&](size_t lt, size_t lc, size_t rt, size_t rc) {
		auto cmp = MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{lt}, ProjectionIndex{lc}}, "l", "c0", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{rt}, ProjectionIndex{rc}}, "r", "c0", LogicalType::Integer()));
		cmp->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ));
		return cmp;
	};

	/* 1. PruneDanglingSemiReferences must NOT downgrade a CorrelationMode::DELIM
	 *    JOIN_INNER with empty conditions into LogicalCrossProduct. */
	{
		auto cp = std::make_unique<LogicalCrossProduct>();
		cp->children.push_back(make_get(1, "semi_a", 2, 100));
		cp->children.push_back(make_get(2, "semi_b", 2, 100));

		auto semi = std::make_unique<LogicalComparisonJoin>(JOIN_SEMI);
		semi->conditions.push_back(make_native_eq(1, 0, 3, 0));
		semi->children.push_back(std::move(cp));
		semi->children.push_back(make_get(3, "semi_r", 2, 10));

		auto dg = std::make_unique<LogicalDelimGet>(TableIndex{4});
		dg->correlated_columns = {ColumnBinding{TableIndex{4}, ProjectionIndex{0}}};
		dg->outer_bindings = {ColumnBinding{TableIndex{1}, ProjectionIndex{0}}};
		dg->output_names = {"c0"};
		dg->output_types = {LogicalType::Integer()};

		auto delim_ij = std::make_unique<LogicalComparisonJoin>(JOIN_INNER, CorrelationMode::DELIM);
		delim_ij->correlated_columns = {ColumnBinding{TableIndex{1}, ProjectionIndex{0}}};
		delim_ij->children.push_back(std::move(semi));
		delim_ij->children.push_back(std::move(dg));

		JoinOrderOptimizer joo(nullptr);
		auto out = joo.Optimize(std::move(delim_ij));
		assert(out != nullptr && out->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *out_j = static_cast<const LogicalComparisonJoin *>(out.get());
		assert(out_j->IsCorrelated());
		assert(out_j->correlation_mode == CorrelationMode::DELIM);
		assert(out_j->join_type == JOIN_INNER);
	}

	/* 2. SingleJoinPlacement: inner_is_plain_inner_join must reject CorrelationMode::DELIM
	 *    even when null_keys_match == false, so a throwing filter is NOT pushed onto the left
	 *    arm of a has_branch_guard DELIM JOIN_INNER. */
	{
		auto dg = std::make_unique<LogicalDelimGet>(TableIndex{12});
		dg->correlated_columns = {ColumnBinding{TableIndex{12}, ProjectionIndex{0}}};
		dg->outer_bindings = {ColumnBinding{TableIndex{11}, ProjectionIndex{0}}};
		dg->output_names = {"c0"};
		dg->output_types = {LogicalType::Integer()};
		dg->estimated_cardinality = 50;

		auto inner_delim = std::make_unique<LogicalComparisonJoin>(JOIN_INNER, CorrelationMode::DELIM);
		inner_delim->has_branch_guard = true;
		inner_delim->null_keys_match = false;
		inner_delim->correlated_columns = {ColumnBinding{TableIndex{11}, ProjectionIndex{0}}};
		inner_delim->conditions.push_back(make_native_eq(11, 0, 12, 0));
		inner_delim->children.push_back(make_get(11, "sjp_lhs", 2, 100));
		inner_delim->children.push_back(std::move(dg));

		auto sj = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE);
		sj->children.push_back(std::move(inner_delim));
		sj->children.push_back(make_get(13, "sjp_single_rhs", 1, 1));

		auto div_expr = std::make_unique<BoundFunctionExpression>("/");
		div_expr->return_type = LogicalType::Integer();
		div_expr->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div32",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_expr->children.push_back(
			std::make_unique<BoundConstantExpression>(Value::Integer(100)));
		div_expr->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{11}, ProjectionIndex{1}}, "sjp_lhs", "c1", LogicalType::Integer()));
		auto throwing_cmp = MakeBoundComparison(
			">",
			std::move(div_expr),
			std::make_unique<BoundConstantExpression>(Value::Integer(0)));

		auto flt = std::make_unique<LogicalFilter>();
		flt->expressions.push_back(std::move(throwing_cmp));
		flt->children.push_back(std::move(sj));

		SingleJoinPlacement sjp;
		auto out = sjp.Optimize(std::move(flt));
		assert(out != nullptr);
		/* Find the DELIM JOIN_INNER and confirm its left child is still the bare LogicalGet
		 * (the throwing filter was NOT pushed below the branch-guarded DELIM join). */
		const LogicalComparisonJoin *found_delim = nullptr;
		std::vector<const LogicalOperator *> st{out.get()};
		while (!st.empty())
		{
			const LogicalOperator *cur = st.back();
			st.pop_back();
			if (!cur)
				continue;
			if (cur->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
			{
				const auto *j = static_cast<const LogicalComparisonJoin *>(cur);
				if (j->correlation_mode == CorrelationMode::DELIM)
				{
					found_delim = j;
					break;
				}
			}
			for (const auto &ch : cur->children)
				st.push_back(ch.get());
		}
		assert(found_delim != nullptr);
		assert(found_delim->children[0]->type == LogicalOperatorType::LOGICAL_GET);
	}

	/* 3. CloneExpressionWithLeafRewrite (via CloneExpressionWithBindingReplacements):
	 *    (a) throws InternalPlanInvariantException when BoundSubqueryExpression has a live subquery_plan;
	 *    (b) preserves return_type and subplan_semantic_key when subquery_plan == nullptr. */
	{
		std::map<BindingKey, ColumnBinding> empty_rep;

		BoundSubqueryExpression live_subq(1, "live_subq");
		live_subq.return_type = LogicalType::Bigint();
		live_subq.subplan_semantic_key = "sem_key_live";
		live_subq.subquery_plan = make_get(20, "subq_rel", 1, 5);
		bool threw = false;
		try
		{
			(void) CloneExpressionWithBindingReplacements(&live_subq, empty_rep);
		}
		catch (const InternalPlanInvariantException &)
		{
			threw = true;
		}
		assert(threw);

		BoundSubqueryExpression detached_subq(2, "detached_subq");
		detached_subq.return_type = LogicalType::Bigint();
		detached_subq.subplan_semantic_key = "sem_key_detached";
		auto cloned = CloneExpressionWithBindingReplacements(&detached_subq, empty_rep);
		assert(cloned != nullptr && cloned->type == ExpressionType::BOUND_SUBQUERY);
		const auto *cloned_subq = static_cast<const BoundSubqueryExpression *>(cloned.get());
		assert(cloned_subq->return_type == LogicalType::Bigint());
		assert(cloned_subq->subplan_semantic_key == "sem_key_detached");
	}

	/* 4. CorrelatedAggregateReuse must refuse to rewrite when outer_join or inner_join
	 *    is correlated or has null_keys_match = true. */
	{
		const auto max_fn = AggregateRegistry::Instance().Resolve(
			"max", {LogicalType::Integer()}, false, LogicalType::Integer());

		auto build_plan = [&](bool outer_null_keys_match) {
			auto outer_a = make_get(30, "car_a", 2, 50);
			auto outer_d = make_get(31, "car_d", 2, 50);
			auto outer_ij = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
			outer_ij->null_keys_match = outer_null_keys_match;
			outer_ij->conditions.push_back(make_native_eq(31, 0, 30, 0));
			outer_ij->children.push_back(std::move(outer_a));
			outer_ij->children.push_back(std::move(outer_d));

			auto inner_d = make_get(32, "car_d", 2, 50);
			inner_d->relid = 9831u;
			auto dg = std::make_unique<LogicalDelimGet>(TableIndex{33});
			dg->correlated_columns = {ColumnBinding{TableIndex{33}, ProjectionIndex{0}}};
			dg->outer_bindings = {ColumnBinding{TableIndex{30}, ProjectionIndex{0}}};
			dg->output_names = {"c0"};
			dg->output_types = {LogicalType::Integer()};

			auto inner_ij = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
			inner_ij->conditions.push_back(make_native_eq(32, 0, 33, 0));
			inner_ij->children.push_back(std::move(inner_d));
			inner_ij->children.push_back(std::move(dg));

			auto agg = std::make_unique<LogicalAggregate>(TableIndex{34}, TableIndex{35});
			agg->group_names = {"c0"};
			agg->groups.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{32}, ProjectionIndex{0}}, "car_d", "c0", LogicalType::Integer()));
			agg->aggregate_names = {"mx"};
			auto mx = std::make_unique<BoundAggregateExpression>("max", max_fn, false, LogicalType::Integer());
			mx->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{32}, ProjectionIndex{1}}, "car_d", "c1", LogicalType::Integer()));
			agg->expressions.push_back(std::move(mx));
			agg->children.push_back(std::move(inner_ij));

			auto dm = std::make_unique<LogicalComparisonJoin>(JOIN_MARK, CorrelationMode::DELIM);
			dm->mark_index = TableIndex{36};
			dm->convert_mark_to_semi = false;
			dm->correlated_columns = {ColumnBinding{TableIndex{30}, ProjectionIndex{0}}};
			dm->conditions.push_back(make_native_eq(30, 0, 34, 0));
			dm->conditions.push_back(make_native_eq(31, 1, 35, 0));
			dm->children.push_back(std::move(outer_ij));
			dm->children.push_back(std::move(agg));
			return dm;
		};

		CorrelatedAggregateReuse car;
		auto blocked = car.Optimize(build_plan(/*outer_null_keys_match=*/true));
		assert(blocked != nullptr && blocked->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const LogicalComparisonJoin *>(blocked.get())->join_type == JOIN_MARK);
	}
}

void
TestSqlsmithRun52499328693Remediation()
{
	using namespace yaap;
	using namespace yaap::core;

	auto make_dec_get = [](size_t tid, const char *name, LogicalType col_lt) {
		auto get = std::make_unique<LogicalGet>(TableIndex{tid}, static_cast<uint32_t>(9900 + tid), name);
		get->output_names = {"d"};
		get->output_types = {ColumnTypeInfo{col_lt}};
		get->base_cardinality = 50;
		get->estimated_cardinality = 50;
		return get;
	};

	auto make_int_get = [](size_t tid, const char *name) {
		auto get = std::make_unique<LogicalGet>(TableIndex{tid}, static_cast<uint32_t>(9900 + tid), name);
		get->output_names = {"k"};
		get->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
		get->base_cardinality = 50;
		get->estimated_cardinality = 50;
		return get;
	};

	auto make_native_eq = [](size_t l_tid, size_t l_col, size_t r_tid, size_t r_col) {
		const auto eq_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ));
		auto eq = std::make_unique<BoundFunctionExpression>("=", eq_bf, LogicalType::Boolean());
		eq->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{l_tid}, ProjectionIndex{l_col}}, "l", "k", LogicalType::Integer()));
		eq->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{r_tid}, ProjectionIndex{r_col}}, "r", "k", LogicalType::Integer()));
		return eq;
	};

	/* 1. Constant-NULL folding (CASE and COALESCE) must NOT mutate a BoundColumnRefExpression's
	 *    return_type when adopting a wider same-scale same-bank DECIMAL precision. It must wrap
	 *    the column ref in a kCastReinterpret BoundCastExpression so both the producer binding
	 *    type and the root/downstream schema pass VerifyLogicalPlan. */
	{
		const LogicalType dec_12_2 = LogicalType::Decimal(12, 2);
		const LogicalType dec_18_2 = LogicalType::Decimal(18, 2);
		const LogicalType dec_15_2 = LogicalType::Decimal(15, 2);

		auto get = make_dec_get(1, "wide_dec", dec_12_2);
		auto proj = std::make_unique<LogicalProjection>(TableIndex{2});
		proj->output_names = {"from_case", "from_coalesce", "nested_case"};

		/* CASE WHEN FALSE THEN NULL::dec(18,2) ELSE col::dec(12,2) END :: dec(18,2) */
		auto case_expr = std::make_unique<BoundCaseExpression>(dec_18_2);
		case_expr->case_checks.push_back(CaseCheck{
			std::make_unique<BoundConstantExpression>(Value::Boolean(false)),
			std::make_unique<BoundConstantExpression>(Value::Null(dec_18_2))});
		case_expr->else_expr = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "wide_dec", "d", dec_12_2);
		proj->expressions.push_back(std::move(case_expr));

		/* COALESCE(NULL::dec(18,2), col::dec(12,2)) :: dec(18,2) */
		auto coal_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCoalesce, "coalesce", {dec_18_2, dec_12_2}, dec_18_2);
		auto coal_expr = std::make_unique<BoundFunctionExpression>("coalesce", coal_bf, dec_18_2);
		coal_expr->children.push_back(std::make_unique<BoundConstantExpression>(Value::Null(dec_18_2)));
		coal_expr->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "wide_dec", "d", dec_12_2));
		proj->expressions.push_back(std::move(coal_expr));

		/* Nested CASE folding dec(12,2) -> dec(15,2) -> dec(18,2) should coalesce reinterpret casts */
		auto inner_case = std::make_unique<BoundCaseExpression>(dec_15_2);
		inner_case->case_checks.push_back(CaseCheck{
			std::make_unique<BoundConstantExpression>(Value::Boolean(false)),
			std::make_unique<BoundConstantExpression>(Value::Null(dec_15_2))});
		inner_case->else_expr = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "wide_dec", "d", dec_12_2);
		auto outer_case = std::make_unique<BoundCaseExpression>(dec_18_2);
		outer_case->case_checks.push_back(CaseCheck{
			std::make_unique<BoundConstantExpression>(Value::Boolean(false)),
			std::make_unique<BoundConstantExpression>(Value::Null(dec_18_2))});
		outer_case->else_expr = std::move(inner_case);
		proj->expressions.push_back(std::move(outer_case));

		proj->children.push_back(std::move(get));

		const LogicalRootSchema before_schema = CaptureLogicalRootSchema(*proj);
		FoldConstantNullExpressionsInPlan(proj.get());

		LogicalPlanVerifyOptions opts{};
		opts.level = InvariantLevel::Executable;
		opts.check_types = true;
		VerifyLogicalPlan(*proj, "sqlsmith_52499328693_case_dec_fold", opts);
		const LogicalRootSchema after_schema = CaptureLogicalRootSchema(*proj);
		AssertLogicalRootSchemaCompatible(before_schema, after_schema, "sqlsmith_52499328693_case_dec_fold");

		for (size_t i = 0; i < 3; ++i)
		{
			assert(proj->expressions[i] != nullptr);
			assert(proj->expressions[i]->type == ExpressionType::BOUND_CAST);
			assert(proj->expressions[i]->return_type.ExactEquals(dec_18_2));
			const auto *cast = static_cast<const BoundCastExpression *>(proj->expressions[i].get());
			assert(cast->bound_fn.IsNative() &&
				   cast->bound_fn.native_kernel_id == NativeKernelId::kCastReinterpret);
			assert(cast->child != nullptr && cast->child->type == ExpressionType::BOUND_COLUMN_REF);
			assert(cast->child->return_type.ExactEquals(dec_12_2));
		}
	}

	/* 2. SemiJoinSimplification (BoundUnusedDuplicateInsensitiveBranches) must sanitize
	 *    dangling bindings in unused LogicalProjection nodes when simplifying child joins
	 *    (both LEFT JOIN elimination and INNER -> SEMI conversion, with and without
	 *    preserve_throwing_expressions). */
	for (int variant = 0; variant < 3; ++variant)
	{
		auto outer = make_int_get(10, "outer_t");
		auto a = make_int_get(11, "a_t");
		auto b = make_int_get(12, "b_t");

		auto child_join = std::make_unique<LogicalComparisonJoin>(
			variant == 2 ? JOIN_INNER : JOIN_LEFT);
		child_join->conditions.push_back(make_native_eq(11, 0, 12, 0));
		child_join->children.push_back(std::move(a));
		child_join->children.push_back(std::move(b));

		auto inner_proj = std::make_unique<LogicalProjection>(TableIndex{13});
		inner_proj->output_names = {"b_col"};
		inner_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{12}, ProjectionIndex{0}}, "b_t", "k", LogicalType::Integer()));
		if (variant == 1)
		{
			/* Mixed projection: expr[0] dead ref to dropped nullable side b_t,
			 * expr[1] throwing 1 / a_t.k that must be preserved. */
			inner_proj->output_names.push_back("throw_a");
			auto div_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kDivI32Checked, "/", {LogicalType::Integer(), LogicalType::Integer()},
				LogicalType::Integer());
			auto div_expr = std::make_unique<BoundFunctionExpression>("/", div_bf, LogicalType::Integer());
			div_expr->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
			div_expr->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{11}, ProjectionIndex{0}}, "a_t", "k", LogicalType::Integer()));
			inner_proj->expressions.push_back(std::move(div_expr));
		}
		inner_proj->children.push_back(std::move(child_join));

		auto semi = std::make_unique<LogicalComparisonJoin>(JOIN_SEMI);
		semi->children.push_back(std::move(outer));
		semi->children.push_back(std::move(inner_proj));

		SemiJoinSimplification sjs;
		bool changed = false;
		auto out = sjs.Optimize(std::move(semi), changed);
		assert(out != nullptr);
		assert(changed);

		LogicalPlanVerifyOptions opts{};
		opts.level = InvariantLevel::Executable;
		opts.check_types = true;
		VerifyLogicalPlan(*out, "sqlsmith_52499328693_semi_unused_proj", opts);

		/* In variant 0 & 2, the completely dead unreferenced LogicalProjection is elided outright;
		 * in variant 1, the preserved throwing expression on a_t stays while the dead b_t
		 * reference is replaced by a typed NULL constant. */
		assert(out->children[1]->type != LogicalOperatorType::LOGICAL_PROJECTION);
	}

	/* 3. Narrowing DECIMAL(18, 2) -> DECIMAL(10, 2) must NOT be adopted via kCastReinterpret. */
	{
		const LogicalType dec_18_2 = LogicalType::Decimal(18, 2);
		const LogicalType dec_10_2 = LogicalType::Decimal(10, 2);
		auto get = make_dec_get(20, "wide_18", dec_18_2);
		auto proj = std::make_unique<LogicalProjection>(TableIndex{21});
		proj->output_names = {"narrow_case"};
		auto case_expr = std::make_unique<BoundCaseExpression>(dec_10_2);
		case_expr->case_checks.push_back(CaseCheck{
			std::make_unique<BoundConstantExpression>(Value::Boolean(false)),
			std::make_unique<BoundConstantExpression>(Value::Null(dec_10_2))});
		case_expr->else_expr = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{20}, ProjectionIndex{0}}, "wide_18", "d", dec_18_2);
		proj->expressions.push_back(std::move(case_expr));
		proj->children.push_back(std::move(get));

		FoldConstantNullExpressionsInPlan(proj.get());
		assert(proj->expressions[0]->type == ExpressionType::BOUND_CASE);
	}

	/* 4. PhysicalCapabilityValidator rejects WINDOW SUM/AVG on unsupported argument types
	 *    (e.g., INTERVAL) directly instead of relying on PipelineCompiler fallback. */
	{
		PhysicalPlan plan;
		auto scan = std::make_unique<PhysicalTableScan>(
			TableIndex{30}, 9930u, "iv_t",
			std::vector<ColumnTypeInfo>{ColumnTypeInfo{LogicalType::Interval()}},
			std::vector<ProjectionIndex>{ProjectionIndex{0}},
			std::vector<Expression *>{}, 10);
		scan->outputs = {PhysicalOperator::OutputColumn{
			ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "iv_t", "iv", LogicalType::Interval()}};

		auto arg_expr = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "iv_t", "iv", LogicalType::Interval());
		PhysicalWindowExpr we{};
		we.function_name = "avg";
		we.kind = WindowFunctionKind::AVG;
		we.output_name = "w0";
		we.return_type = LogicalType::Interval();
		we.args.push_back(arg_expr.get());
		auto win = std::make_unique<PhysicalWindow>(
			TableIndex{31},
			std::vector<std::string>{"avg"},
			std::vector<std::string>{"w0"},
			std::vector<PhysicalWindowExpr>{std::move(we)},
			std::vector<Expression *>{},
			std::vector<Expression *>{},
			std::vector<bool>{},
			std::vector<bool>{},
			10);
		win->outputs = {PhysicalOperator::OutputColumn{
			ColumnBinding{TableIndex{31}, ProjectionIndex{0}}, "win", "w0", LogicalType::Interval()}};
		win->children.push_back(std::move(scan));

		plan.root = std::move(win);

		const auto res = PhysicalCapabilityValidator::Validate(plan);
		assert(!res.supported);
	}

	/* 5. Same-bank kCastReinterpret compiles to zero ExprProgram steps (compile-time alias). */
	{
		const LogicalType dec_12_2 = LogicalType::Decimal(12, 2);
		const LogicalType dec_18_2 = LogicalType::Decimal(18, 2);
		auto col = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{40}, ProjectionIndex{0}}, "t", "d", dec_12_2);
		BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCastReinterpret, "cast", {dec_12_2}, dec_18_2, KernelBindData::None());
		auto cast = std::make_unique<BoundCastExpression>(std::move(col), dec_18_2, std::move(bf), false);

		std::vector<ExprInputColumn> inputs;
		ExprInputColumn in{};
		in.primary_binding = ColumnBinding{TableIndex{40}, ProjectionIndex{0}};
		in.has_primary = true;
		in.chunk_slot = 0;
		in.storage_phys = PhysicalType::INT64;
		in.type = dec_12_2;
		inputs.push_back(in);

		ExprProgram prog;
		ExprCompileResult cres{};
		uint16_t next_out = 1;
		assert(CompileExpr(cast.get(), prog, next_out, inputs, nullptr, cres, false));
		assert(prog.steps.empty());
		assert(cres.slot == 0);
		assert(cres.type.ExactEquals(dec_18_2));
	}
}

static void
TestSqlsmithRun52562551095Remediation()
{
	using namespace yaap;
	using namespace yaap::core;

	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_int_get = [](size_t tid, const char *name, size_t est, size_t ncols = 2) {
		auto g = std::make_unique<LogicalGet>(
			TableIndex{tid}, static_cast<unsigned int>(9950u + tid), name);
		g->estimated_cardinality = est;
		g->SetBaseCardinality(est);
		for (size_t i = 0; i < ncols; ++i)
		{
			g->output_names.push_back("c" + std::to_string(i));
			g->output_types.push_back(ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(ProjectionIndex{i});
		}
		return g;
	};

	/* 1. ConstantNullFolding: JOIN_SINGLE whose RHS is LIMIT 1 OFFSET k over a
	 *    non-throwing scan is provably <= 1 row and non-throwing, so CASE WHEN
	 *    referencing it with NULL branches folds to NULL (SQLsmith 22952ab01ccc). */
	{
		auto lhs = make_int_get(1, "outer_t", 100, 2);
		auto rhs_scan = make_int_get(2, "lim_t", 240, 1);
		auto rhs_lim = std::make_unique<LogicalLimit>();
		rhs_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
		rhs_lim->limit_offset = std::make_unique<BoundConstantExpression>(Value::Bigint(5, "5"));
		rhs_lim->children.push_back(std::move(rhs_scan));

		auto sj = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE);
		sj->children.push_back(std::move(lhs));
		sj->children.push_back(std::move(rhs_lim));

		auto is_null_fn = std::make_unique<BoundFunctionExpression>("is_null");
		is_null_fn->return_type = LogicalType::Boolean();
		is_null_fn->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNull, "is_null", {LogicalType::Integer()}, LogicalType::Boolean());
		is_null_fn->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{2}, ProjectionIndex{0}}, "lim_t", "c0", LogicalType::Integer()));

		auto case_expr = std::make_unique<BoundCaseExpression>(LogicalType::Integer());
		case_expr->case_checks.push_back(CaseCheck{
			std::move(is_null_fn),
			std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
		case_expr->else_expr =
			std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer()));

		auto flt = std::make_unique<LogicalFilter>();
		flt->expressions.push_back(MakeBoundComparison(
			"=",
			std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())),
			std::move(case_expr)));
		flt->children.push_back(std::move(sj));

		FoldConstantNullExpressionsInPlan(flt.get());
		assert(flt->expressions.size() == 1);
		assert(flt->expressions[0]->type == ExpressionType::BOUND_CONSTANT);
		assert(IsConstFalseOrNullFilterExpr(flt->expressions[0].get()));
	}

	/* 2. SingleJoinPlacement: correlated branch-guarded JOIN_SINGLE chain over
	 *    CROSS_PRODUCT(ref_1 [5], ref_0 [2048]) pushes directly onto owning arm
	 *    ref_1 (SQLsmith 6e3f6eaa13bd). */
	{
		auto ref1 = make_int_get(10, "ref_1", 5, 1);
		auto ref0 = make_int_get(11, "ref_0", 2048, 1);
		auto cp = std::make_unique<LogicalCrossProduct>();
		cp->estimated_cardinality = 10240;
		cp->children.push_back(std::move(ref1));
		cp->children.push_back(std::move(ref0));

		/* Correlated branch-guarded JOIN_SINGLE referencing only ref_1:
		 * RHS = CROSS_PRODUCT(LIMIT 1(FILTER(DELIM_GET)), UNGROUPED_AGG(VARNUMERIC avg)) */
		auto delim_get = std::make_unique<LogicalDelimGet>(TableIndex{12});
		delim_get->output_names = {"c0"};
		delim_get->output_types = {LogicalType::Integer()};
		delim_get->correlated_columns = {ColumnBinding{TableIndex{10}, ProjectionIndex{0}}};
		delim_get->outer_bindings = {ColumnBinding{TableIndex{10}, ProjectionIndex{0}}};
		delim_get->estimated_cardinality = 5;

		auto guard_flt = std::make_unique<LogicalFilter>();
		guard_flt->expressions.push_back(MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{12}, ProjectionIndex{0}}, "delim", "c0", LogicalType::Integer()),
			std::make_unique<BoundConstantExpression>(Value::Integer(1))));
		guard_flt->children.push_back(std::move(delim_get));

		auto guard_lim = std::make_unique<LogicalLimit>();
		guard_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
		guard_lim->children.push_back(std::move(guard_flt));

		auto agg_scan = make_int_get(13, "part", 60, 1);
		auto agg = std::make_unique<LogicalAggregate>(TableIndex{14}, TableIndex{15});
		BoundAggregateFunction avg_bf{};
		avg_bf.canonical_name = "agg.avg";
		avg_bf.return_type = LogicalType::VarNumeric();
		auto avg_expr = std::make_unique<BoundAggregateExpression>(
			"avg", std::move(avg_bf), /*is_distinct=*/false, LogicalType::VarNumeric());
		avg_expr->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{13}, ProjectionIndex{0}}, "part", "c0", LogicalType::Integer()));
		agg->expressions.push_back(std::move(avg_expr));
		agg->children.push_back(std::move(agg_scan));

		auto rhs_cp = std::make_unique<LogicalCrossProduct>();
		rhs_cp->estimated_cardinality = 1;
		rhs_cp->children.push_back(std::move(guard_lim));
		rhs_cp->children.push_back(std::move(agg));

		auto dj = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE, CorrelationMode::DELIM);
		dj->has_branch_guard = true;
		dj->correlated_columns = {ColumnBinding{TableIndex{10}, ProjectionIndex{0}}};
		dj->conditions.push_back(MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{10}, ProjectionIndex{0}}, "ref_1", "c0", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{12}, ProjectionIndex{0}}, "delim", "c0", LogicalType::Integer())));
		dj->children.push_back(std::move(cp));
		dj->children.push_back(std::move(rhs_cp));

		auto top_flt = std::make_unique<LogicalFilter>();
		auto not_null = std::make_unique<BoundFunctionExpression>("is_not_null");
		not_null->return_type = LogicalType::Boolean();
		not_null->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::VarNumeric()}, LogicalType::Boolean());
		not_null->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{15}, ProjectionIndex{0}}, "agg", "a0", LogicalType::VarNumeric()));
		top_flt->expressions.push_back(std::move(not_null));
		top_flt->children.push_back(std::move(dj));

		SingleJoinPlacement sjp;
		auto out = sjp.Optimize(std::move(top_flt));
		assert(out != nullptr);
		/* CROSS_PRODUCT must now sit ABOVE the pushed delim SINGLE join + filter on ref_1. */
		assert(out->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
		assert(out->children[0]->type == LogicalOperatorType::LOGICAL_FILTER);
		assert(out->children[0]->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(out->children[0]->children[0]->children[0]->type == LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const LogicalGet *>(out->children[0]->children[0]->children[0].get())->table_index.index == 10);
		assert(out->children[1]->type == LogicalOperatorType::LOGICAL_GET);
		assert(static_cast<const LogicalGet *>(out->children[1].get())->table_index.index == 11);

		LogicalPlanVerifyOptions vopts{};
		vopts.level = InvariantLevel::Executable;
		VerifyLogicalPlan(*out, "sqlsmith_52562551095_corr_single_pushdown", vopts);
	}

	/* 3. PredicateOrdering: nested OR inside LOGICAL_COMPARISON_JOIN::conditions
	 *    flattens and places cheap non-throwing IS NOT NULL ahead of expensive
	 *    HOST_ADAPTER regex predicate (SQLsmith 96da7600c3ab). */
	{
		auto lhs = make_int_get(20, "ref_0", 2047, 1);
		auto rhs = make_int_get(21, "ref_1", 240, 1);
		rhs->output_types[0] = ColumnTypeInfo{LogicalType::Varchar()};

		auto host_regex = std::make_unique<BoundFunctionExpression>("texticregexeq");
		host_regex->return_type = LogicalType::Boolean();
		host_regex->bound_fn.provider = FunctionProviderKind::HOST_ADAPTER;
		host_regex->bound_fn.canonical_name = "pg.texticregexeq";
		host_regex->bound_fn.properties.deterministic = true;
		host_regex->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{21}, ProjectionIndex{0}}, "ref_1", "big_txt", LogicalType::Varchar()));
		host_regex->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{21}, ProjectionIndex{0}}, "ref_1", "big_txt", LogicalType::Varchar()));

		auto cmp_mid = MakeBoundComparison(
			"<",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{20}, ProjectionIndex{0}}, "ref_0", "c0", LogicalType::Integer()),
			std::make_unique<BoundConstantExpression>(Value::Integer(10)));

		auto inner_or = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
		inner_or->children.push_back(std::move(host_regex));
		inner_or->children.push_back(std::move(cmp_mid));

		auto is_not_null = std::make_unique<BoundFunctionExpression>("is_not_null");
		is_not_null->return_type = LogicalType::Boolean();
		is_not_null->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::Integer()}, LogicalType::Boolean());
		is_not_null->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{20}, ProjectionIndex{0}}, "ref_0", "c0", LogicalType::Integer()));

		auto outer_or = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
		outer_or->children.push_back(std::move(inner_or));
		outer_or->children.push_back(std::move(is_not_null));

		auto semi = std::make_unique<LogicalComparisonJoin>(JOIN_SEMI);
		semi->conditions.push_back(std::move(outer_or));
		semi->children.push_back(std::move(lhs));
		semi->children.push_back(std::move(rhs));

		PredicateOrdering po;
		auto out = po.Optimize(std::move(semi));
		assert(out != nullptr);
		const auto *cj = static_cast<const LogicalComparisonJoin *>(out.get());
		assert(cj->conditions.size() == 1);
		assert(cj->conditions[0]->type == ExpressionType::BOUND_CONJUNCTION);
		const auto *res_or = static_cast<const BoundConjunctionExpression *>(cj->conditions[0].get());
		assert(res_or->children.size() == 3);
		/* Expensive throwing HOST_ADAPTER regex must be moved to the tail. */
		assert(res_or->children[2]->type == ExpressionType::BOUND_FUNCTION);
		assert(static_cast<const BoundFunctionExpression *>(res_or->children[2].get())->function_name ==
			   "texticregexeq");
		assert(!ExprMayThrow(res_or->children[0].get()));
		assert(!ExprMayThrow(res_or->children[1].get()));
	}

	/* 4. Single-worker keyed MARK/INNER hash join compiles with Hybrid Hash Join
	 *    (has_partition_probe=1 -> HASH_JOIN_PROBE + HASH_JOIN_SOURCE) so tight
	 *    memory_limit spills cleanly even at workers=1 (SQLsmith cf3f028cdb79). */
	{
		auto left_scan = std::make_unique<PhysicalTableScan>(
			TableIndex{30}, 9980u, "l_t",
			std::vector<ColumnTypeInfo>{ColumnTypeInfo{LogicalType::Integer()}},
			std::vector<ProjectionIndex>{ProjectionIndex{0}},
			std::vector<Expression *>{}, 4097);
		left_scan->outputs = {PhysicalOperator::OutputColumn{
			ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "l_t", "k", LogicalType::Integer()}};

		auto right_scan = std::make_unique<PhysicalTableScan>(
			TableIndex{31}, 9981u, "r_t",
			std::vector<ColumnTypeInfo>{ColumnTypeInfo{LogicalType::Integer()}},
			std::vector<ProjectionIndex>{ProjectionIndex{0}},
			std::vector<Expression *>{}, 4097);
		right_scan->outputs = {PhysicalOperator::OutputColumn{
			ColumnBinding{TableIndex{31}, ProjectionIndex{0}}, "r_t", "k", LogicalType::Integer()}};

		auto eq = MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "l_t", "k", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{31}, ProjectionIndex{0}}, "r_t", "k", LogicalType::Integer()));
		auto hj = std::make_unique<PhysicalHashJoin>(
			JoinType::MARK,
			std::vector<Expression *>{eq.get()},
			4097);
		hj->mark_index = TableIndex{32};
		hj->expression_storage.push_back(std::move(eq));
		hj->outputs = {
			PhysicalOperator::OutputColumn{
				ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "l_t", "k", LogicalType::Integer()},
			PhysicalOperator::OutputColumn{
				ColumnBinding{TableIndex{32}, ProjectionIndex{0}}, "mark", "m", LogicalType::Boolean()},
		};
		hj->children.push_back(std::move(left_scan));
		hj->children.push_back(std::move(right_scan));

		pg_yaap::OptimizerPlanBundle bundle;
		bundle.physical_plan.root = std::move(hj);
		bundle.requires_leader_only = true;

		std::vector<RuntimeParamSpec> param_specs;
		std::string reason;
		auto frozen = pg_yaap::CompileOptimizerPlan(
			bundle, nullptr, param_specs, &reason);
		assert(!frozen.empty());
		const void *base = frozen.data();
		const uint32_t total_bytes = frozen.size();
		const auto *hdr = static_cast<const pg_yaap::pipeline::CompiledPlanHeader *>(base);
		assert(hdr != nullptr && total_bytes > sizeof(pg_yaap::pipeline::CompiledPlanHeader));
		const auto *stages = hdr->stages.Resolve(base, total_bytes);
		assert(stages != nullptr);
		bool saw_probe = false;
		bool saw_source = false;
		bool saw_part_probe_flag = false;
		for (uint32_t i = 0; i < hdr->num_stages; ++i)
		{
			const auto &st = stages[i];
			if (st.kind == pg_yaap::pipeline::OpKind::HASH_JOIN &&
				st.body.hash_join.has_partition_probe != 0)
				saw_part_probe_flag = true;
			if (st.kind == pg_yaap::pipeline::OpKind::HASH_JOIN_PROBE)
				saw_probe = true;
			if (st.kind == pg_yaap::pipeline::OpKind::HASH_JOIN_SOURCE)
				saw_source = true;
		}
		assert(saw_part_probe_flag);
		assert(saw_probe);
		assert(saw_source);
	}

	/* 5. DecorrelateDependentJoin::TryBuildPureOuterDelimMarkJoin: a dependent
	 *    JOIN_MARK whose PushDownCorrelatedNode lifts only pure-outer predicates
	 *    (e.g. a branch guard or outer-only filter under LIMIT after safe
	 *    LIMIT 1 OFFSET k folding) must lower to a DELIM_GET mark join with
	 *    equi-join keys (null_keys_match=true) and LIMIT 1 on the inner body,
	 *    passing Executable verification and PhysicalCapabilityValidator. */
	{
		auto outer = make_int_get(40, "outer_r", 8, 1);
		auto inner = make_int_get(41, "inner_c", 200, 1);

		auto outer_is_not_null = std::make_unique<BoundFunctionExpression>("is_not_null");
		outer_is_not_null->return_type = LogicalType::Boolean();
		outer_is_not_null->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::Integer()}, LogicalType::Boolean());
		outer_is_not_null->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{40}, ProjectionIndex{0}}, "outer_r", "c0", LogicalType::Integer()));

		auto inner_flt = std::make_unique<LogicalFilter>();
		inner_flt->expressions.push_back(std::move(outer_is_not_null));
		inner_flt->children.push_back(std::move(inner));

		auto inner_lim = std::make_unique<LogicalLimit>();
		inner_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(20, "20"));
		inner_lim->children.push_back(std::move(inner_flt));

		auto mj = std::make_unique<LogicalComparisonJoin>(JOIN_MARK, CorrelationMode::DEPENDENT);
		mj->mark_index = TableIndex{45};
		mj->correlated_columns = {ColumnBinding{TableIndex{40}, ProjectionIndex{0}}};
		mj->any_join = true;
		mj->children.push_back(std::move(outer));
		mj->children.push_back(std::move(inner_lim));

		DecorrelateDependentJoin decorr;
		bool changed = false;
		auto out = decorr.Optimize(std::move(mj), &changed);
		assert(changed);
		assert(out != nullptr && out->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *res_mj = static_cast<const LogicalComparisonJoin *>(out.get());
		assert(res_mj->join_type == JOIN_MARK);
		assert(res_mj->IsDelim());
		assert(res_mj->null_keys_match);
		assert(res_mj->correlated_columns.size() == 1);
		assert(res_mj->conditions.size() == 1);
		assert(res_mj->conditions[0]->type == ExpressionType::BOUND_FUNCTION);
		assert(static_cast<const BoundFunctionExpression *>(res_mj->conditions[0].get())->function_name == "=");
		assert(SubtreeContainsDelimGet(res_mj->children[1].get()));

		LogicalPlanVerifyOptions vopts{};
		vopts.level = InvariantLevel::Executable;
		VerifyLogicalPlan(*out, "pure_outer_delim_mark_join", vopts);

		PhysicalPlanner pp;
		auto phys = pp.CreatePlan(std::move(out), nullptr, {}, /*verify_plan=*/true);
		assert(phys && phys.root != nullptr);
		assert(PhysicalCapabilityValidator::Validate(phys).supported);
	}

	/* 5b. PG 19 r5197_issue228 shape: when bind-time NOT NULL NullTest folding
	 *     eliminates the outer branch guard (has_branch_guard = false) and
	 *     ConstantNullFolding folds away all remaining outer predicates inside
	 *     a conditionless dependent JOIN_MARK, PushDownCorrelatedNode succeeds
	 *     with lifted_filters.empty().  TryBuildPureOuterDelimMarkJoin must
	 *     anchor the MARK hash join on a hashable exposed outer column via
	 *     DELIM_GET (null_keys_match = true, LIMIT 1 on inner body) so
	 *     PhysicalCapabilityValidator does not reject it for lacking an
	 *     equi-join key. */
	{
		auto outer_a = make_int_get(46, "outer_a", 8, 1);
		auto outer_r = make_int_get(47, "outer_r", 4, 1);
		auto outer_cp = std::make_unique<LogicalCrossProduct>();
		outer_cp->estimated_cardinality = 32;
		outer_cp->children.push_back(std::move(outer_a));
		outer_cp->children.push_back(std::move(outer_r));

		auto inner_c = make_int_get(48, "inner_c", 200, 1);
		auto inner_lim = std::make_unique<LogicalLimit>();
		inner_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(20, "20"));
		inner_lim->children.push_back(std::move(inner_c));

		auto mj = std::make_unique<LogicalComparisonJoin>(JOIN_MARK, CorrelationMode::DEPENDENT);
		mj->mark_index = TableIndex{49};
		mj->correlated_columns = {ColumnBinding{TableIndex{46}, ProjectionIndex{0}}};
		mj->any_join = true;
		mj->children.push_back(std::move(outer_cp));
		mj->children.push_back(std::move(inner_lim));

		DecorrelateDependentJoin decorr;
		bool changed = false;
		auto out = decorr.Optimize(std::move(mj), &changed);
		assert(changed);
		assert(out != nullptr && out->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *res_mj = static_cast<const LogicalComparisonJoin *>(out.get());
		assert(res_mj->join_type == JOIN_MARK);
		assert(res_mj->IsDelim());
		assert(res_mj->null_keys_match);
		assert(res_mj->correlated_columns.size() == 1);
		assert(res_mj->correlated_columns[0].table_index.index == 46);
		assert(res_mj->conditions.size() == 1);
		assert(res_mj->conditions[0]->type == ExpressionType::BOUND_FUNCTION);
		assert(static_cast<const BoundFunctionExpression *>(res_mj->conditions[0].get())->function_name == "=");
		assert(SubtreeContainsDelimGet(res_mj->children[1].get()));

		LogicalPlanVerifyOptions vopts{};
		vopts.level = InvariantLevel::Executable;
		VerifyLogicalPlan(*out, "uncorrelated_folded_delim_mark_join", vopts);

		PhysicalPlanner pp;
		auto phys = pp.CreatePlan(std::move(out), nullptr, {}, /*verify_plan=*/true);
		assert(phys && phys.root != nullptr);
		assert(PhysicalCapabilityValidator::Validate(phys).supported);
	}

	/* 6. SingleJoinPlacement P2 guard: a throwing-guard correlated JOIN_SINGLE
	 *    (FILTER_GUARD_BODY_SAFE) whose RHS is referenced by an outer projection
	 *    (ancestor_tables) must NOT be pushed below an INNER JOIN / CROSS_PRODUCT
	 *    when a sibling safe JOIN_SINGLE filter triggers arm pushdown. */
	{
		auto ref_a = make_int_get(50, "a", 10, 2);
		auto ref_b = make_int_get(51, "b", 100, 1);
		auto inner_join = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
		inner_join->estimated_cardinality = 10;
		inner_join->conditions.push_back(MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{50}, ProjectionIndex{0}}, "a", "c0", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{51}, ProjectionIndex{0}}, "b", "c0", LogicalType::Integer())));
		inner_join->children.push_back(std::move(ref_a));
		inner_join->children.push_back(std::move(ref_b));

		/* Correlated branch-guarded JOIN_SINGLE with throwing guard (100 / a.c0 > 0)
		 * and safe body (LIMIT 1 scan), referenced by the outer projection (SELECT). */
		auto dg = std::make_unique<LogicalDelimGet>(TableIndex{52});
		dg->output_names = {"c0"};
		dg->output_types = {LogicalType::Integer()};
		dg->correlated_columns = {ColumnBinding{TableIndex{50}, ProjectionIndex{0}}};
		dg->outer_bindings = {ColumnBinding{TableIndex{50}, ProjectionIndex{0}}};
		dg->estimated_cardinality = 10;

		auto div_expr = std::make_unique<BoundFunctionExpression>("/");
		div_expr->return_type = LogicalType::Integer();
		div_expr->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		div_expr->children.push_back(
			std::make_unique<BoundConstantExpression>(Value::Integer(100, "100")));
		div_expr->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{52}, ProjectionIndex{0}}, "delim", "c0", LogicalType::Integer()));
		auto guard_flt = std::make_unique<LogicalFilter>();
		guard_flt->expressions.push_back(MakeBoundComparison(
			">", std::move(div_expr),
			std::make_unique<BoundConstantExpression>(Value::Integer(0, "0"))));
		guard_flt->children.push_back(std::move(dg));
		auto guard_lim = std::make_unique<LogicalLimit>();
		guard_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
		guard_lim->children.push_back(std::move(guard_flt));

		auto body_scan = make_int_get(53, "part", 20, 1);
		auto body_lim = std::make_unique<LogicalLimit>();
		body_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
		body_lim->children.push_back(std::move(body_scan));

		auto rhs_cp = std::make_unique<LogicalCrossProduct>();
		rhs_cp->estimated_cardinality = 1;
		rhs_cp->children.push_back(std::move(guard_lim));
		rhs_cp->children.push_back(std::move(body_lim));

		auto sj_select = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE, CorrelationMode::DELIM);
		sj_select->has_branch_guard = true;
		sj_select->correlated_columns = {ColumnBinding{TableIndex{50}, ProjectionIndex{0}}};
		sj_select->conditions.push_back(MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{50}, ProjectionIndex{0}}, "a", "c0", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{52}, ProjectionIndex{0}}, "delim", "c0", LogicalType::Integer())));
		sj_select->children.push_back(std::move(inner_join));
		sj_select->children.push_back(std::move(rhs_cp));

		/* Safe uncorrelated JOIN_SINGLE referenced by WHERE filter on a.c1. */
		auto safe_scan = make_int_get(54, "dim", 5, 1);
		auto safe_lim = std::make_unique<LogicalLimit>();
		safe_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
		safe_lim->children.push_back(std::move(safe_scan));
		auto sj_where = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE);
		sj_where->children.push_back(std::move(sj_select));
		sj_where->children.push_back(std::move(safe_lim));

		auto flt = std::make_unique<LogicalFilter>();
		flt->expressions.push_back(MakeBoundComparison(
			">",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{50}, ProjectionIndex{1}}, "a", "c1", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{54}, ProjectionIndex{0}}, "dim", "c0", LogicalType::Integer())));
		flt->children.push_back(std::move(sj_where));

		auto top_proj = std::make_unique<LogicalProjection>(TableIndex{55});
		top_proj->output_names = {"sel_val"};
		top_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{53}, ProjectionIndex{0}}, "part", "c0", LogicalType::Integer()));
		top_proj->children.push_back(std::move(flt));

		SingleJoinPlacement sjp;
		auto out = sjp.Optimize(std::move(top_proj));
		assert(out != nullptr && out->type == LogicalOperatorType::LOGICAL_PROJECTION);
		/* INNER JOIN must remain BELOW sj_select (not lifted above it). */
		assert(out->children[0]->type == LogicalOperatorType::LOGICAL_FILTER);
		assert(out->children[0]->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *top_sj = static_cast<const LogicalComparisonJoin *>(out->children[0]->children[0].get());
		assert(top_sj->join_type == JOIN_SINGLE);
		assert(top_sj->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *inner_sj = static_cast<const LogicalComparisonJoin *>(top_sj->children[0].get());
		assert(inner_sj->join_type == JOIN_SINGLE && inner_sj->has_branch_guard);
		assert(inner_sj->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const LogicalComparisonJoin *>(inner_sj->children[0].get())->join_type == JOIN_INNER);
	}
}

static void
TestCompiledPlanVerifierAndGraphInvariants()
{
	auto expect_invariant_throw = [](auto &&fn) {
		bool threw = false;
		try {
			fn();
		} catch (const yaap::InternalPlanInvariantException &) {
			threw = true;
		}
		assert(threw);
	};

	/* 1. PipelineGraphBuilder::Finalize structural violations must throw InternalPlanInvariantException. */
	{
		pg_yaap::compiler_detail::PipelineGraphBuilder b_empty;
		expect_invariant_throw([&]() { (void) b_empty.Finalize(0u); });

		pg_yaap::compiler_detail::PipelineGraphBuilder b_nosink;
		pg_yaap::pipeline::OpDescriptor src_desc{};
		src_desc.kind = pg_yaap::pipeline::OpKind::DUMMY_SCAN;
		const uint32_t pid = b_nosink.EmitLeafSource(src_desc);
		expect_invariant_throw([&]() { (void) b_nosink.Finalize(pid); });

		pg_yaap::compiler_detail::PipelineGraphBuilder b_cycle;
		pg_yaap::pipeline::OpDescriptor sink_desc{};
		sink_desc.kind = pg_yaap::pipeline::OpKind::OUTPUT;
		const uint32_t p0 = b_cycle.EmitLeafSource(src_desc);
		b_cycle.SetSink(p0, sink_desc);
		const uint32_t p1 = b_cycle.EmitLeafSource(src_desc);
		b_cycle.SetSink(p1, sink_desc);
		b_cycle.AddDependency(p0, p1);
		b_cycle.AddDependency(p1, p0);
		expect_invariant_throw([&]() { (void) b_cycle.Finalize(p0); });
	}

	/* 2. Orphan PhysicalDelimScan and PhysicalCTEScan must throw InternalPlanInvariantException. */
	{
		auto orphan_delim = std::make_unique<yaap::PhysicalDelimScan>(yaap::TableIndex{77}, 16);
		orphan_delim->delim_index = yaap::TableIndex{999};
		orphan_delim->correlated_columns.push_back(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}});
		orphan_delim->outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			yaap::ColumnBinding{yaap::TableIndex{77}, yaap::ProjectionIndex{0}},
			"delim", "c0", LogicalType::Integer()});
		pg_yaap::OptimizerPlanBundle delim_bundle;
		delim_bundle.physical_plan.root = std::move(orphan_delim);
		std::vector<RuntimeParamSpec> pspecs;
		expect_invariant_throw([&]() {
			(void) pg_yaap::CompileOptimizerPlan(delim_bundle, nullptr, pspecs);
		});

		auto orphan_cte = std::make_unique<yaap::PhysicalCTEScan>(
			yaap::TableIndex{78}, yaap::TableIndex{998}, "missing_cte", 16);
		orphan_cte->outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			yaap::ColumnBinding{yaap::TableIndex{78}, yaap::ProjectionIndex{0}},
			"missing_cte", "c0", LogicalType::Integer()});
		pg_yaap::OptimizerPlanBundle cte_bundle;
		cte_bundle.physical_plan.root = std::move(orphan_cte);
		expect_invariant_throw([&]() {
			(void) pg_yaap::CompileOptimizerPlan(cte_bundle, nullptr, pspecs);
		});
	}

	/* 3. VerifyCompiledPlanInvariants positive check & negative binary mutations. */
	{
		auto left_scan = std::make_unique<yaap::PhysicalTableScan>(
			yaap::TableIndex{1}, 9991u, "l_v",
			std::vector<yaap::ColumnTypeInfo>{yaap::ColumnTypeInfo{LogicalType::Integer()}},
			std::vector<yaap::ProjectionIndex>{yaap::ProjectionIndex{0}},
			std::vector<yaap::Expression *>{}, 64);
		left_scan->outputs = {yaap::PhysicalOperator::OutputColumn{
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"l_v", "k", LogicalType::Integer()}};

		auto right_scan = std::make_unique<yaap::PhysicalTableScan>(
			yaap::TableIndex{2}, 9992u, "r_v",
			std::vector<yaap::ColumnTypeInfo>{yaap::ColumnTypeInfo{LogicalType::Integer()}},
			std::vector<yaap::ProjectionIndex>{yaap::ProjectionIndex{0}},
			std::vector<yaap::Expression *>{}, 64);
		right_scan->outputs = {yaap::PhysicalOperator::OutputColumn{
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"r_v", "k", LogicalType::Integer()}};

		auto eq = yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"l_v", "k", LogicalType::Integer()),
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"r_v", "k", LogicalType::Integer()));
		auto hj = std::make_unique<yaap::PhysicalHashJoin>(
			yaap::JoinType::INNER,
			std::vector<yaap::Expression *>{eq.get()},
			64);
		hj->expression_storage.push_back(std::move(eq));
		hj->outputs = {
			yaap::PhysicalOperator::OutputColumn{
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"l_v", "k", LogicalType::Integer()},
			yaap::PhysicalOperator::OutputColumn{
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
				"r_v", "k", LogicalType::Integer()},
		};
		hj->children.push_back(std::move(left_scan));
		hj->children.push_back(std::move(right_scan));

		pg_yaap::OptimizerPlanBundle bundle;
		bundle.physical_plan.root = std::move(hj);
		std::vector<RuntimeParamSpec> param_specs;
		auto frozen = pg_yaap::CompileOptimizerPlan(bundle, nullptr, param_specs);
		assert(!frozen.empty());
		pg_yaap::VerifyCompiledPlanInvariants(frozen, 2, /*require_output_sink=*/true);

		/* Wrong expected_output_cols or require_output_sink=false on OUTPUT plan must throw */
		expect_invariant_throw([&]() {
			pg_yaap::VerifyCompiledPlanInvariants(frozen, 3, /*require_output_sink=*/true);
		});
		expect_invariant_throw([&]() {
			pg_yaap::VerifyCompiledPlanInvariants(frozen, 2, /*require_output_sink=*/false);
		});

		auto make_mutated = [&](auto &&mutator) {
			AlignedByteBuffer buf;
			buf.ResizeZero(frozen.size());
			std::memcpy(buf.data(), frozen.data(), frozen.size());
			mutator(buf.data(), frozen.size());
			return FrozenCompiledPlan(std::move(buf));
		};

		/* Bad header magic */
		{
			auto bad_magic = make_mutated([](uint8_t *raw, uint32_t) {
				auto *hdr = reinterpret_cast<pg_yaap::pipeline::CompiledPlanHeader *>(raw);
				hdr->magic = 0xDEADBEEFu;
			});
			expect_invariant_throw([&]() {
				pg_yaap::VerifyCompiledPlanInvariants(bad_magic, 2, true);
			});
		}

		/* EventSpec initial_deps mismatch */
		{
			auto bad_indeg = make_mutated([](uint8_t *raw, uint32_t) {
				auto *hdr = reinterpret_cast<pg_yaap::pipeline::CompiledPlanHeader *>(raw);
				auto *evs = reinterpret_cast<pg_yaap::pipeline::EventSpec *>(
					raw + hdr->events.byte_offset);
				evs[0].initial_deps += 1u;
			});
			expect_invariant_throw([&]() {
				pg_yaap::VerifyCompiledPlanInvariants(bad_indeg, 2, true);
			});
		}

		/* SchemaDescriptor chunk_slot out of range */
		{
			auto bad_slot = make_mutated([](uint8_t *raw, uint32_t) {
				auto *hdr = reinterpret_cast<pg_yaap::pipeline::CompiledPlanHeader *>(raw);
				const auto *metas = reinterpret_cast<const pg_yaap::pipeline::MetaPipelineSpec *>(
					raw + hdr->meta_pipelines.byte_offset);
				const auto *pipes = reinterpret_cast<const pg_yaap::pipeline::PipelineSpec *>(
					raw + hdr->pipelines.byte_offset);
				const auto *stages = reinterpret_cast<const pg_yaap::pipeline::OpDescriptor *>(
					raw + hdr->stages.byte_offset);
				const auto &root_ps = pipes[metas[0].sink_pipeline_id];
				const auto &root_sink = stages[root_ps.stage_offset + root_ps.stage_count - 1u];
				auto *sc = reinterpret_cast<pg_yaap::pipeline::SchemaDescriptor *>(
					raw + root_sink.body.output.input_schema.byte_offset);
				sc->columns[0].chunk_slot = kDataChunkMaxSlots;
			});
			expect_invariant_throw([&]() {
				pg_yaap::VerifyCompiledPlanInvariants(bad_slot, 2, true);
			});
		}

		/* Invalid source OpKind (FILTER placed at pipeline source offset) */
		{
			auto bad_src_kind = make_mutated([](uint8_t *raw, uint32_t) {
				auto *hdr = reinterpret_cast<pg_yaap::pipeline::CompiledPlanHeader *>(raw);
				const auto *pipes = reinterpret_cast<const pg_yaap::pipeline::PipelineSpec *>(
					raw + hdr->pipelines.byte_offset);
				auto *stages = reinterpret_cast<pg_yaap::pipeline::OpDescriptor *>(
					raw + hdr->stages.byte_offset);
				stages[pipes[0].stage_offset].kind = pg_yaap::pipeline::OpKind::FILTER;
			});
			expect_invariant_throw([&]() {
				pg_yaap::VerifyCompiledPlanInvariants(bad_src_kind, 2, true);
			});
		}

		/* Invalid sink OpKind (PROJECTION placed at pipeline sink offset) */
		{
			auto bad_sink_kind = make_mutated([](uint8_t *raw, uint32_t) {
				auto *hdr = reinterpret_cast<pg_yaap::pipeline::CompiledPlanHeader *>(raw);
				const auto *pipes = reinterpret_cast<const pg_yaap::pipeline::PipelineSpec *>(
					raw + hdr->pipelines.byte_offset);
				auto *stages = reinterpret_cast<pg_yaap::pipeline::OpDescriptor *>(
					raw + hdr->stages.byte_offset);
				stages[pipes[0].stage_offset + pipes[0].stage_count - 1u].kind =
					pg_yaap::pipeline::OpKind::PROJECTION;
			});
			expect_invariant_throw([&]() {
				pg_yaap::VerifyCompiledPlanInvariants(bad_sink_kind, 2, true);
			});
		}

		/* EventSpec target_stage_id outside owning pipeline's stage range */
		{
			auto bad_ev_stage = make_mutated([](uint8_t *raw, uint32_t) {
				auto *hdr = reinterpret_cast<pg_yaap::pipeline::CompiledPlanHeader *>(raw);
				const auto *pipes = reinterpret_cast<const pg_yaap::pipeline::PipelineSpec *>(
					raw + hdr->pipelines.byte_offset);
				auto *evs = reinterpret_cast<pg_yaap::pipeline::EventSpec *>(
					raw + hdr->events.byte_offset);
				if (hdr->num_pipelines >= 2u)
				{
					const uint32_t other_pid = evs[0].pipeline_id == 0 ? 1u : 0u;
					evs[0].target_stage_id = pipes[other_pid].stage_offset;
				}
			});
			expect_invariant_throw([&]() {
				pg_yaap::VerifyCompiledPlanInvariants(bad_ev_stage, 2, true);
			});
		}

		/* PipelineSpec stage_count uint32_t wraparound must throw, not bypass bounds check */
		{
			auto bad_stage_wrap = make_mutated([](uint8_t *raw, uint32_t) {
				auto *hdr = reinterpret_cast<pg_yaap::pipeline::CompiledPlanHeader *>(raw);
				auto *pipes = reinterpret_cast<pg_yaap::pipeline::PipelineSpec *>(
					raw + hdr->pipelines.byte_offset);
				pipes[0].stage_count = std::numeric_limits<uint32_t>::max();
			});
			expect_invariant_throw([&]() {
				pg_yaap::VerifyCompiledPlanInvariants(bad_stage_wrap, 2, true);
			});
		}

		/* Two distinct sink operators sharing kInvalidRuntimeId must NOT pass MetaPipeline check */
		{
			auto bad_invalid_chan_sink = make_mutated([](uint8_t *raw, uint32_t) {
				auto *hdr = reinterpret_cast<pg_yaap::pipeline::CompiledPlanHeader *>(raw);
				const auto *pipes = reinterpret_cast<const pg_yaap::pipeline::PipelineSpec *>(
					raw + hdr->pipelines.byte_offset);
				auto *stages = reinterpret_cast<pg_yaap::pipeline::OpDescriptor *>(
					raw + hdr->stages.byte_offset);
				auto *metas = reinterpret_cast<pg_yaap::pipeline::MetaPipelineSpec *>(
					raw + hdr->meta_pipelines.byte_offset);
				if (hdr->num_pipelines >= 2u && hdr->num_operators >= 2u)
				{
					const uint32_t s0 = pipes[0].stage_offset + pipes[0].stage_count - 1u;
					const uint32_t s1 = pipes[1].stage_offset + pipes[1].stage_count - 1u;
					stages[s0].shared_channel_id = pg_yaap::pipeline::kInvalidRuntimeId;
					stages[s1].shared_channel_id = pg_yaap::pipeline::kInvalidRuntimeId;
					stages[s1].kind = stages[s0].kind;
					stages[s1].operator_id = (stages[s0].operator_id + 1u) % hdr->num_operators;
					metas[0].sink_channel_id = pg_yaap::pipeline::kInvalidRuntimeId;
					/* Force pipeline 1 into meta 0 by reusing meta_pipeline_id and widening slice when contiguous */
					if (metas[0].pipelines.count == 1u &&
					    metas[0].pipelines.byte_offset + sizeof(uint32_t) == metas[1].pipelines.byte_offset)
					{
						metas[0].pipelines.count = 2u;
						metas[0].sink_pipeline_id = static_cast<int32_t>(pipes[1].pipeline_id);
						metas[0].sink_operator_id = stages[s1].operator_id;
						auto *mp1 = reinterpret_cast<pg_yaap::pipeline::PipelineSpec *>(
							raw + hdr->pipelines.byte_offset);
						mp1[1].meta_pipeline_id = 0u;
					}
				}
			});
			if (bad_invalid_chan_sink.Header<pg_yaap::pipeline::CompiledPlanHeader>()->num_pipelines >= 2u)
			{
				const auto *hdr = bad_invalid_chan_sink.Header<pg_yaap::pipeline::CompiledPlanHeader>();
				const auto *metas = reinterpret_cast<const pg_yaap::pipeline::MetaPipelineSpec *>(
					static_cast<const uint8_t *>(bad_invalid_chan_sink.data()) + hdr->meta_pipelines.byte_offset);
				if (metas[0].pipelines.count == 2u)
				{
					expect_invariant_throw([&]() {
						pg_yaap::VerifyCompiledPlanInvariants(bad_invalid_chan_sink, 2, true);
					});
				}
			}
		}
	}
}

static void
TestSqlsmithRun52729176724Remediation()
{
	using namespace yaap;
	using namespace yaap::core;

	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_str_get = [](size_t tid, const char *name, size_t est, size_t ncols = 1) {
		auto g = std::make_unique<LogicalGet>(
			TableIndex{tid}, static_cast<unsigned int>(9980u + tid), name);
		g->estimated_cardinality = est;
		g->SetBaseCardinality(est);
		for (size_t i = 0; i < ncols; ++i)
		{
			g->output_names.push_back("c" + std::to_string(i));
			g->output_types.push_back(ColumnTypeInfo{LogicalType::Varchar()});
			g->projected_columns.push_back(ProjectionIndex{i});
		}
		return g;
	};

	auto make_host_bool_fn = [](const char *name, bool can_throw, bool validates_const_on_null, bool leakproof = false) {
		BoundFunction bf{};
		bf.provider = FunctionProviderKind::HOST_ADAPTER;
		bf.native_kernel_id = NativeKernelId::kNone;
		bf.canonical_name = name;
		bf.signature.name = name;
		bf.signature.return_type = LogicalType::Boolean();
		bf.signature.arg_types = {LogicalType::Varchar(), LogicalType::Varchar()};
		bf.properties.deterministic = true;
		bf.properties.default_null_behavior = true;
		bf.properties.can_throw_on_active_row = can_throw;
		bf.properties.leakproof = leakproof;
		bf.properties.validates_const_args_on_null = validates_const_on_null;
		return bf;
	};

	/* 1. IsGuaranteedNonThrowingExpr respects explicitly leakproof non-throwing
	 *    HOST_ADAPTER functions (e.g. PG *_cmp_timestamptz) while failing closed on
	 *    default-initialized, throwing, or prosupport-validated host functions. */
	{
		auto mk_call = [&](bool can_throw, bool validates_null, bool leakproof) {
			auto fn = std::make_unique<BoundFunctionExpression>(
				"host_cmp", make_host_bool_fn("host_cmp", can_throw, validates_null, leakproof), LogicalType::Boolean());
			fn->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "t", "c0", LogicalType::Varchar()));
			fn->children.push_back(std::make_unique<BoundConstantExpression>(Value::Varchar("x")));
			return fn;
		};
		auto safe_call = mk_call(false, false, true);
		auto default_non_leakproof = mk_call(false, false, false);
		auto throwing_call = mk_call(true, false, true);
		auto prosupport_call = mk_call(false, true, true);
		assert(IsGuaranteedNonThrowingExpr(safe_call.get(), true, false));
		assert(!IsGuaranteedNonThrowingExpr(default_non_leakproof.get(), true, false));
		assert(!IsGuaranteedNonThrowingExpr(throwing_call.get(), true, false));
		assert(!IsGuaranteedNonThrowingExpr(prosupport_call.get(), true, false));

		auto case_expr = std::make_unique<BoundCaseExpression>(LogicalType::Integer());
		case_expr->case_checks.push_back(CaseCheck{
			std::move(safe_call),
			std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
		case_expr->else_expr =
			std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer()));
		auto scan = make_str_get(1, "t", 64, 1);
		auto proj = std::make_unique<LogicalProjection>(TableIndex{2});
		proj->expressions.push_back(std::move(case_expr));
		proj->output_names.push_back("v");
		proj->children.push_back(std::move(scan));
		FoldConstantNullExpressionsInPlan(proj.get());
		assert(proj->expressions.size() == 1);
		assert(proj->expressions[0]->type == ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const BoundConstantExpression *>(proj->expressions[0].get())->IsNull());
	}

	/* 2. #302: Branch-guarded JOIN_MARK over nested correlated JOIN_SEMI + LIMIT +
	 *    throwing host regex unwraps the outer guard into a CROSS_PRODUCT build-side
	 *    empty-build gate (build_left=true) instead of pushing outer delim keys into
	 *    the inner SEMI join, AND ChooseCrossProductBuildLeft sees throwing HASH_JOIN
	 *    conditions across the nested LEFT_DELIM_HASH_JOIN. */
	{
		auto ref0 = make_str_get(1, "ref_0", 128, 1);
		auto ref1 = make_str_get(2, "ref_1", 2047, 1);
		auto ref3 = make_str_get(3, "ref_3", 80, 1);

		auto make_outer_guard = [&]() {
			auto fn = std::make_unique<BoundFunctionExpression>("is_not_null");
			fn->return_type = LogicalType::Boolean();
			fn->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::Varchar()}, LogicalType::Boolean());
			fn->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "ref_0", "c0", LogicalType::Varchar()));
			return fn;
		};

		/* ref_3 with guarded throwing regex pred + LIMIT 39 */
		auto regex_pred = std::make_unique<BoundFunctionExpression>(
			"!~*", make_host_bool_fn("texticregexne", true, false), LogicalType::Boolean());
		regex_pred->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{3}, ProjectionIndex{0}}, "ref_3", "c0", LogicalType::Varchar()));
		regex_pred->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{2}, ProjectionIndex{0}}, "ref_1", "c0", LogicalType::Varchar()));

		auto guarded_regex = std::make_unique<BoundCaseExpression>(LogicalType::Boolean());
		guarded_regex->case_checks.push_back(CaseCheck{make_outer_guard(), std::move(regex_pred)});
		guarded_regex->else_expr = std::make_unique<BoundConstantExpression>(Value::Boolean(false));

		auto ref3_flt = std::make_unique<LogicalFilter>();
		ref3_flt->expressions.push_back(std::move(guarded_regex));
		ref3_flt->expressions.push_back(make_outer_guard());
		ref3_flt->children.push_back(std::move(ref3));

		auto ref3_lim = std::make_unique<LogicalLimit>();
		ref3_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(39, "39"));
		ref3_lim->children.push_back(std::move(ref3_flt));

		auto ref1_flt = std::make_unique<LogicalFilter>();
		ref1_flt->expressions.push_back(make_outer_guard());
		ref1_flt->children.push_back(std::move(ref1));

		/* Inner correlated JOIN_SEMI on ref_1 -> ref_3 (LIMIT 39) */
		auto inner_semi = std::make_unique<LogicalComparisonJoin>(JOIN_SEMI, CorrelationMode::DEPENDENT);
		inner_semi->correlated_columns.push_back(ColumnBinding{TableIndex{2}, ProjectionIndex{0}});
		inner_semi->children.push_back(std::move(ref1_flt));
		inner_semi->children.push_back(std::move(ref3_lim));

		/* Outer branch-guarded JOIN_MARK on ref_0 -> inner_semi */
		auto outer_mark = std::make_unique<LogicalComparisonJoin>(JOIN_MARK, CorrelationMode::DEPENDENT);
		outer_mark->mark_index = TableIndex{4};
		outer_mark->has_branch_guard = true;
		outer_mark->correlated_columns.push_back(ColumnBinding{TableIndex{1}, ProjectionIndex{0}});
		outer_mark->children.push_back(std::move(ref0));
		outer_mark->children.push_back(std::move(inner_semi));

		LogicalPlanner planner;
		std::unique_ptr<LogicalOperator> normalized = planner.Normalize(std::move(outer_mark));
		assert(normalized != nullptr);

		/* Outer MARK join's RHS must be CROSS_PRODUCT(FILTER(DELIM_GET), LIMIT 1(inner))
		 * and the inner JOIN_SEMI must only correlate on 1 column (ref_1.c0), NOT 2! */
		assert(normalized->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *norm_mark = static_cast<const LogicalComparisonJoin *>(normalized.get());
		assert(norm_mark->IsDelim());
		assert(norm_mark->correlated_columns.size() == 1);
		assert(norm_mark->children[1]->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT);

		PhysicalPlanner pp;
		PhysicalPlan phys_plan = pp.CreatePlan(std::move(normalized), nullptr);
		assert(phys_plan.root != nullptr);
		assert(phys_plan.root->type == PhysicalOperatorType::HASH_JOIN);
		const auto *phys_mark = static_cast<const PhysicalHashJoin *>(phys_plan.root.get());
		assert(phys_mark->children[1]->type == PhysicalOperatorType::CROSS_PRODUCT);
		const auto *phys_cp = static_cast<const PhysicalCrossProduct *>(phys_mark->children[1].get());
		/* Build side is chosen by cardinality (1-row LIMIT 1 inner vs 128-row delim) without
		 * cross-side PhysicalSubtreeMayThrow error-order overrides. */
		assert(!phys_cp->build_left);

		/* Verify inner LEFT_DELIM_HASH_JOIN only has 1 correlated column (not multiplied by ref_0). */
		const PhysicalOperator *inner_cur = phys_cp->children[1].get();
		while (inner_cur && inner_cur->type != PhysicalOperatorType::HASH_JOIN && !inner_cur->children.empty())
			inner_cur = inner_cur->children[0].get();
		assert(inner_cur && inner_cur->type == PhysicalOperatorType::HASH_JOIN);
		const auto *inner_hj = static_cast<const PhysicalHashJoin *>(inner_cur);
		assert(inner_hj->delim_join);
		assert(inner_hj->correlated_columns.size() == 1);
	}
}

static void
TestSqlsmithRun52790298479Remediation()
{
	using namespace yaap;
	using namespace yaap::core;

	/* 1. #309: IsTransparentCastSpec must not treat kCastReinterpret between
	 *    distinct EXTERNAL logical types (e.g. CIDR -> INET) as transparent,
	 *    while same-ext_handle reinterprets remain transparent. */
	{
		const LogicalType cidr_lt = LogicalType::External(
			TypeHandle{650}, PhysicalType::VAR_BYTES, 0, kCapPassThroughSafe);
		const LogicalType inet_lt = LogicalType::External(
			TypeHandle{869}, PhysicalType::VAR_BYTES, 0, kCapPassThroughSafe);
		const LogicalType cidr_same_lt = LogicalType::External(
			TypeHandle{650}, PhysicalType::VAR_BYTES, 0, kCapPassThroughSafe);

		auto col = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{2}, ProjectionIndex{16}}, "subq_0", "c16", cidr_lt);
		BoundFunction bf_diff = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCastReinterpret, "cast", {cidr_lt}, inet_lt, KernelBindData::None());
		auto cast_diff = std::make_unique<BoundCastExpression>(
			col->Copy(), inet_lt, std::move(bf_diff), false);
		assert(!IsTransparentCastSpec(cast_diff.get(), cast_diff->child.get(),
			NativeKernelId::kCastReinterpret, KernelBindData::None()));

		BoundFunction bf_same = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCastReinterpret, "cast", {cidr_lt}, cidr_same_lt, KernelBindData::None());
		auto cast_same = std::make_unique<BoundCastExpression>(
			std::move(col), cidr_same_lt, std::move(bf_same), false);
		assert(IsTransparentCastSpec(cast_same.get(), cast_same->child.get(),
			NativeKernelId::kCastReinterpret, KernelBindData::None()));
	}

	/* 2. 78501eed4a3d: IsPhysicalDummyGateSubtree must look through LIMIT,
	 *    PhysicalSubtreeMayThrow must recognize provably <= 1-row SINGLE joins
	 *    (LIMIT 1 / UNGROUPED_AGGREGATE), and ChooseCrossProductBuildLeft must
	 *    choose the 1-row LIMIT->DUMMY_SCAN gate on the right over a large
	 *    delim-containing subtree on the left. */
	{
		std::vector<std::unique_ptr<Expression>> owned_exprs;
		auto dummy = std::make_unique<PhysicalDummyScan>(TableIndex{10}, 1);
		auto agg_scan = std::make_unique<PhysicalTableScan>(
			TableIndex{11}, 1001, "part", std::vector<ColumnTypeInfo>{},
			std::vector<ProjectionIndex>{}, std::vector<Expression *>{}, 64);
		auto ungrouped_agg = std::make_unique<PhysicalHashAggregate>(
			TableIndex{12}, TableIndex{12}, std::vector<Expression *>{},
			std::vector<Expression *>{}, std::vector<std::string>{},
			std::vector<std::string>{}, 1);
		ungrouped_agg->children.push_back(std::move(agg_scan));

		auto single_hj = std::make_unique<PhysicalHashJoin>(
			JoinType::SINGLE, std::vector<Expression *>{}, 1);
		single_hj->children.push_back(std::move(dummy));
		single_hj->children.push_back(std::move(ungrouped_agg));

		auto lim_one_expr = std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
		Expression *lim_one_ptr = lim_one_expr.get();
		owned_exprs.push_back(std::move(lim_one_expr));

		auto lim_scan = std::make_unique<PhysicalTableScan>(
			TableIndex{13}, 1002, "region", std::vector<ColumnTypeInfo>{},
			std::vector<ProjectionIndex>{}, std::vector<Expression *>{}, 5);
		auto lim_one = std::make_unique<PhysicalLimit>(lim_one_ptr, nullptr, 1);
		lim_one->children.push_back(std::move(lim_scan));

		auto single_hj2 = std::make_unique<PhysicalHashJoin>(
			JoinType::SINGLE, std::vector<Expression *>{}, 1);
		single_hj2->children.push_back(std::move(single_hj));
		single_hj2->children.push_back(std::move(lim_one));

		auto gate_flt = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, 1);
		gate_flt->children.push_back(std::move(single_hj2));
		auto gate_proj = std::make_unique<PhysicalProjection>(
			TableIndex{14}, std::vector<Expression *>{}, std::vector<std::string>{}, 1);
		gate_proj->children.push_back(std::move(gate_flt));
		auto right_gate = std::make_unique<PhysicalLimit>(lim_one_ptr, nullptr, 1);
		right_gate->children.push_back(std::move(gate_proj));

		assert(IsPhysicalDummyGateSubtree(right_gate.get()));

		auto toast_scan = std::make_unique<PhysicalTableScan>(
			TableIndex{20}, 2001, "toast_hot", std::vector<ColumnTypeInfo>{},
			std::vector<ProjectionIndex>{}, std::vector<Expression *>{}, 164);
		auto delim_scan = std::make_unique<PhysicalDelimScan>(TableIndex{21}, 2047);
		auto left_cp = std::make_unique<PhysicalCrossProduct>(13448);
		left_cp->children.push_back(std::move(toast_scan));
		left_cp->children.push_back(std::move(delim_scan));

		/* Build side MUST be right (build_left == false) so the 1-row gate runs first
		 * instead of materializing 13,448 wide TOAST rows. */
		assert(!ChooseCrossProductBuildLeft(*left_cp, *right_gate));
	}

	/* 3. 19815eb00014: IsGuaranteedNonThrowingExpr must recognize built-in
	 *    non-throwing generic-callback aggregates (bit_xor/bit_and/bit_or,
	 *    bool_and/bool_or, regr_count, float min/max) while continuing to reject
	 *    overflow-prone generic float aggregates (sum(f64), corr) and keeping
	 *    IsFusionSafeAggregateExpr false for all generic callbacks. */
	{
		const auto &agg_reg = AggregateRegistry::Instance();
		auto make_agg_expr = [&](const char *name, const std::vector<LogicalType> &args, LogicalType ret) {
			bool found = false;
			BoundAggregateFunction bf = agg_reg.Resolve(name, args, false, ret, &found);
			assert(found && bf.is_generic_callback);
			auto expr = std::make_unique<BoundAggregateExpression>(name, std::move(bf), false, ret);
			for (size_t i = 0; i < args.size(); ++i)
			{
				expr->children.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{i}}, "t", "c", args[i]));
			}
			return expr;
		};

		auto bit_xor_i16 = make_agg_expr("bit_xor", {LogicalType::Smallint()}, LogicalType::Smallint());
		auto bit_and_i32 = make_agg_expr("bit_and", {LogicalType::Integer()}, LogicalType::Integer());
		auto bit_or_i64 = make_agg_expr("bit_or", {LogicalType::Bigint()}, LogicalType::Bigint());
		auto bool_and_e = make_agg_expr("bool_and", {LogicalType::Boolean()}, LogicalType::Boolean());
		auto bool_or_e = make_agg_expr("bool_or", {LogicalType::Boolean()}, LogicalType::Boolean());
		auto regr_cnt = make_agg_expr("regr_count", {LogicalType::Double(), LogicalType::Double()}, LogicalType::Bigint());
		auto min_f64 = make_agg_expr("min", {LogicalType::Double()}, LogicalType::Double());
		auto max_f32 = make_agg_expr("max", {LogicalType::Real()}, LogicalType::Real());
		auto sum_f64 = make_agg_expr("sum", {LogicalType::Double()}, LogicalType::Double());
		auto corr_f64 = make_agg_expr("corr", {LogicalType::Double(), LogicalType::Double()}, LogicalType::Double());

		assert(IsGuaranteedNonThrowingExpr(bit_xor_i16.get(), true, false));
		assert(IsGuaranteedNonThrowingExpr(bit_and_i32.get(), true, false));
		assert(IsGuaranteedNonThrowingExpr(bit_or_i64.get(), true, false));
		assert(IsGuaranteedNonThrowingExpr(bool_and_e.get(), true, false));
		assert(IsGuaranteedNonThrowingExpr(bool_or_e.get(), true, false));
		assert(IsGuaranteedNonThrowingExpr(regr_cnt.get(), true, false));
		assert(IsGuaranteedNonThrowingExpr(min_f64.get(), true, false));
		assert(IsGuaranteedNonThrowingExpr(max_f32.get(), true, false));
		assert(!IsGuaranteedNonThrowingExpr(sum_f64.get(), true, false));
		assert(!IsGuaranteedNonThrowingExpr(corr_f64.get(), true, false));
		assert(!IsFusionSafeAggregateExpr(bit_xor_i16.get()));
		assert(!IsFusionSafeAggregateExpr(bool_and_e.get()));
	}
}

}  // namespace

int
main()
{
	TestVarNumericCompareAndHash();
	TestFrozenPlanRelocationImmutabilityAndMultiWorkerAttach();
	TestDataChunkBoundarySizesReuseAndOwnership();
	TestOptimizerRewriteInvariants();
	TestAggregateCombinePartitionInvariance();
	TestClickHousePrewhereAndDictionaryDomainOptimizations();
	TestKernelReviewOptimizerFixes();
	TestCrossScaleDecimalComparisonNoOverflowAndSliceCapacity();
	TestSqlsmithBugfixRegressions();
	TestSqlsmithArchitecturalRemediation20261214();
	TestSqlsmithRun49334757102Remediation();
	TestConstantOrderPruningAndDistinctProp();
	TestOptimizerArchitectureRefactorInvariants();
	TestSqlsmithRun49517828515Remediation();
	TestSqlsmithRun49589314924Remediation();
	TestSqlsmithRun49844975630Remediation();
	TestPhysicalPlanValidatorUnsupportedVsInvariant();
	TestSqlsmithRun50274457533Remediation();
	TestSqlsmithRuns50778731128And50844617547Remediation();
	TestSqlsmithOpenIssues147To152Remediation();
	TestSqlsmithRun51108224250Remediation();
	TestPostPr166ArchitectureCleanupRegressions();
	TestSingleResponsibilityOptimizerPassDecoupling();
	TestRound2HostBoundaryAndTypedSemanticsInvariants();
	TestStandaloneExecutorCompilerWithoutPgHeaders();
	TestAggregateHavingPushdownAndSingleJoinPlacement();
	TestTpcdsQ14AndQ23OptimizerFixes();
	TestSqlsmithRun52136697312Remediation();
	TestOptimizerAuditReviews1And2Remediation();
	TestOptimizerVerificationAndPassControls();
	TestOptimizerAuditM3Invariants();
	TestOptimizerAuditM4TraceDiff();
	TestOptimizerAuditR3PassFrameworkAndPhysicalPipeline();
	TestOptimizerAuditReviewFixes();
	TestOptimizerCorrectnessAuditFixes();
	TestPr274To276ReviewFixRegressions();
	TestSqlsmithRun52499328693Remediation();
	TestSqlsmithRun52562551095Remediation();
	TestSqlsmithRun52729176724Remediation();
	TestSqlsmithRun52790298479Remediation();
	TestCompiledPlanVerifierAndGraphInvariants();
	std::printf("release_qual_core_compiler_unit: ALL TESTS PASSED\n");
	return 0;
}
