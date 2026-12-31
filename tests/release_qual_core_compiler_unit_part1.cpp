#include "release_qual_core_compiler_unit_common.hpp"

void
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

void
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

void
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
	 *    - Strict exprs with constant NULL (`c0 * CAST(NULL AS INT)` and `(c0 / 0) * CAST(NULL AS INT)`)
	 *      fold to NULL (matching PostgreSQL and DuckDB);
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
		/* Strict operator with pure constant NULL folds `(c0 / 0) * NULL` to NULL (matching PG & DuckDB) */
		assert(op_proj->expressions[4]->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(op_proj->expressions[4].get())->IsNull());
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

void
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

void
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

void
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

void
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

void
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

	/* 2. Bug 2 (49120f7dd418): LogicalProjection::preserve_throwing_expressions keeps
	 *    unreferenced throwing expressions across BOTH RemoveUnusedColumns and
	 *    PhysicalPlanGenerator::Plan (PrunePhysicalPlanColumns), while false prunes them. */
	for (bool preserve : {true, false})
	{
		auto g = make_int_get(1, "part_t", 1);
		auto inner_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{2});
		inner_proj->guards.preserve_throwing_expressions = preserve;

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
		if (preserve)
		{
			assert(l_inner->expressions.size() == 2);
			assert(l_inner->expressions[1]->type == yaap::ExpressionType::BOUND_FUNCTION);
		}
		else
		{
			assert(l_inner->expressions.size() == 1);
		}

		yaap::PhysicalPlanGenerator ppg;
		auto phys = ppg.Plan(std::move(opt_plan));
		assert(phys != nullptr && phys->type == yaap::PhysicalOperatorType::PROJECTION);
		const auto *p_inner = static_cast<const yaap::PhysicalProjection *>(phys->children[0].get());
		assert(p_inner->type == yaap::PhysicalOperatorType::PROJECTION);
		if (preserve)
		{
			assert(p_inner->guards.preserve_throwing_expressions);
			assert(p_inner->select_list.size() == 2);
			assert(p_inner->select_list[1]->type == yaap::ExpressionType::BOUND_FUNCTION);
		}
		else
		{
			assert(!p_inner->guards.preserve_throwing_expressions);
			assert(p_inner->select_list.size() == 1);
		}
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
		inner_proj->guards.preserve_throwing_expressions = true;
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
			"base_t", "base_t_c0", LogicalType::Integer()));
		inner_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"multi_subq", "multi_subq_c0", LogicalType::Integer()));
		inner_proj->guards.pinned_expression_indices.insert(1);
		inner_proj->output_names = {"c0", "pinned_subq"};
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
		assert(kept_inner->expressions[1]->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		assert(kept_inner->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);

		yaap::PhysicalPlanGenerator ppg;
		auto phys = ppg.Plan(std::move(opt));
		assert(phys != nullptr && phys->children[0]->type == yaap::PhysicalOperatorType::PROJECTION);
		const auto *phys_inner = static_cast<const yaap::PhysicalProjection *>(phys->children[0].get());
		assert(phys_inner->select_list.size() == 2);
		assert(phys_inner->guards.IsPinned(1));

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

