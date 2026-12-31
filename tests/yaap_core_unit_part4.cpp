#include "yaap_core_unit_common.hpp"

void
TestReviewFixesPass0FusionAndNonThrowing()
{
	auto col_ref = [](size_t tbl, size_t col, const char *tname, const char *cname, LogicalType lt) {
		return std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tbl}, yaap::ProjectionIndex{col}},
			tname, cname, lt);
	};

	/* 1. Shared core::IsGuaranteedNonThrowingExpr & core::IsFusionSafeAggregateExpr */
	{
		auto cmp_eq = yaap::MakeBoundComparison(
			"=",
			col_ref(1, 0, "t", "a", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")));
		assert(IsGuaranteedNonThrowingExpr(cmp_eq.get(), false, false));

		auto *fn_eq = static_cast<yaap::BoundFunctionExpression *>(cmp_eq.get());
		fn_eq->winref = 1;
		assert(!IsGuaranteedNonThrowingExpr(cmp_eq.get(), /*allow_window_ref=*/false, false));
		assert(IsGuaranteedNonThrowingExpr(cmp_eq.get(), /*allow_window_ref=*/true, false));
		fn_eq->winref = 0;

		BoundFunction dec_cast_fn{};
		dec_cast_fn.provider = FunctionProviderKind::NATIVE;
		dec_cast_fn.native_kernel_id = NativeKernelId::kCastDecToDec;
		dec_cast_fn.kernel_hash = 0x1234ULL;
		dec_cast_fn.bind_data = KernelBindData::NumericTypmod(12, 4);
		auto wide_cast = std::make_unique<yaap::BoundCastExpression>(
			col_ref(1, 1, "t", "d", LogicalType::Decimal(7, 2)),
			LogicalType::Decimal(18, 4),
			dec_cast_fn);
		assert(IsGuaranteedNonThrowingExpr(wide_cast.get(), false, false));

		dec_cast_fn.bind_data = KernelBindData::NumericTypmod(6, 4); /* integer digits 2 < src 5 */
		auto narrow_cast = std::make_unique<yaap::BoundCastExpression>(
			col_ref(1, 1, "t", "d", LogicalType::Decimal(7, 2)),
			LogicalType::Decimal(18, 4),
			dec_cast_fn);
		assert(!IsGuaranteedNonThrowingExpr(narrow_cast.get(), false, false));

		auto sum_i16_agg = AggregateRegistry::Instance().Resolve(
			"sum", {LogicalType::Smallint()}, false, LogicalType::Bigint());
		auto sum_i16_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"sum", sum_i16_agg, false, LogicalType::Bigint());
		sum_i16_expr->children.push_back(col_ref(1, 0, "t", "s", LogicalType::Smallint()));
		assert(!IsGuaranteedNonThrowingExpr(sum_i16_expr.get(), false, /*allow_single_table_i16_sum_i64=*/false));
		assert(IsFusionSafeAggregateExpr(sum_i16_expr.get()));

		auto sum_d38_agg = AggregateRegistry::Instance().Resolve(
			"sum", {LogicalType::Decimal(38, 0)}, false, LogicalType::Decimal(38, 0));
		auto sum_d38_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"sum", sum_d38_agg, false, LogicalType::Decimal(38, 0));
		sum_d38_expr->children.push_back(col_ref(1, 1, "t", "d38", LogicalType::Decimal(38, 0)));
		assert(!IsGuaranteedNonThrowingExpr(sum_d38_expr.get(), true, false));
		assert(!IsFusionSafeAggregateExpr(sum_d38_expr.get()));
	}

	auto make_sales_get = [](size_t tidx) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tidx}, 2001U, "sales");
		g->SetBaseCardinality(100000);
		g->output_names = {"tag", "qty", "price"};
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
		return g;
	};

	auto count_sales_gets = [](const auto &self,
							   const yaap::LogicalOperator *op,
							   size_t &total_sales_gets,
							   size_t &gets_with_or) -> void {
		if (!op)
			return;
		if (op->type == yaap::LogicalOperatorType::LOGICAL_GET)
		{
			const auto *g = static_cast<const yaap::LogicalGet *>(op);
			if (g->relid == 2001U)
			{
				++total_sales_gets;
				for (const auto &f : g->filters)
				{
					if (f && f->type == yaap::ExpressionType::BOUND_CONJUNCTION &&
						static_cast<const yaap::BoundConjunctionExpression *>(f.get())->conjunction_kind ==
							yaap::ConjunctionKind::OR)
					{
						++gets_with_or;
						break;
					}
				}
			}
		}
		for (const auto &ch : op->children)
			self(self, ch.get(), total_sales_gets, gets_with_or);
	};

	const auto cnt_star_fn = AggregateRegistry::Instance().Resolve(
		"count", {}, true, LogicalType::Bigint());

	/* 2. Pass 0 JOIN_SINGLE chunking: 20 multi-column distinct filters -> 2 chunks (16 + 4), both with OR pushdown;
	 *    17 multi-column distinct filters -> 2 rebalanced chunks (15 + 2), zero stranded scans, both with OR pushdown. */
	for (const size_t num_branches : {20UL, 17UL})
	{
		size_t next_ti = 1;
		auto base = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{next_ti++}, 3001U, "reason");
		base->SetBaseCardinality(1);
		base->output_names = {"r_sk"};
		base->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
		base->projected_columns = {yaap::ProjectionIndex{0}};

		std::unique_ptr<yaap::LogicalOperator> spine = std::move(base);
		std::vector<yaap::ColumnBinding> agg_out_bindings;
		for (size_t k = 1; k <= num_branches; ++k)
		{
			const size_t g_ti = next_ti++;
			auto g = make_sales_get(g_ti);
			g->filters.push_back(yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 0, "sales", "tag", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
			g->filters.push_back(yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 1, "sales", "qty", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(static_cast<int32_t>(k), std::to_string(k)))));
			g->filters.push_back(yaap::MakeBoundComparison(
				">=",
				col_ref(g_ti, 2, "sales", "price", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(static_cast<int32_t>(k * 10), std::to_string(k * 10)))));

			const size_t grp_ti = next_ti++;
			const size_t agg_ti = next_ti++;
			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{grp_ti}, yaap::TableIndex{agg_ti});
			agg->estimated_cardinality = 1;
			agg->aggregate_names.push_back("cnt");
			agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_star_fn, false, LogicalType::Bigint()));
			agg->children.push_back(std::move(g));
			agg_out_bindings.push_back(
				yaap::ColumnBinding{yaap::TableIndex{agg_ti}, yaap::ProjectionIndex{0}});

			auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
			sj->estimated_cardinality = 1;
			sj->children.push_back(std::move(spine));
			sj->children.push_back(std::move(agg));
			spine = std::move(sj);
		}

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{next_ti++});
		top_proj->estimated_cardinality = 1;
		for (size_t i = 0; i < agg_out_bindings.size(); ++i)
		{
			top_proj->output_names.push_back("c" + std::to_string(i + 1));
			top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				agg_out_bindings[i], "agg", "cnt", LogicalType::Bigint()));
		}
		top_proj->children.push_back(std::move(spine));

		yaap::ScalarAggregateFusion fusion;
		auto out = fusion.Optimize(std::move(top_proj));
		assert(out != nullptr);
		size_t sales_gets = 0;
		size_t sales_gets_with_or = 0;
		count_sales_gets(count_sales_gets, out.get(), sales_gets, sales_gets_with_or);
		assert(sales_gets == 2);
		assert(sales_gets_with_or == 2);
	}

	/* 3. Pass 0 LOGICAL_CROSS_PRODUCT same-column equality fast allowance:
	 *    20 branches differing only on `qty = k` fuse into 1 single LogicalGet with 20-way OR pushdown! */
	{
		size_t next_ti = 1;
		std::unique_ptr<yaap::LogicalOperator> cp_tree;
		std::vector<yaap::ColumnBinding> agg_out_bindings;
		for (size_t k = 1; k <= 20; ++k)
		{
			const size_t g_ti = next_ti++;
			auto g = make_sales_get(g_ti);
			g->filters.push_back(yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 0, "sales", "tag", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
			g->filters.push_back(yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 1, "sales", "qty", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(
					Value::Integer(static_cast<int32_t>(k), std::to_string(k)))));

			const size_t grp_ti = next_ti++;
			const size_t agg_ti = next_ti++;
			auto agg = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{grp_ti}, yaap::TableIndex{agg_ti});
			agg->estimated_cardinality = 1;
			agg->aggregate_names.push_back("cnt");
			agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", cnt_star_fn, false, LogicalType::Bigint()));
			agg->children.push_back(std::move(g));
			agg_out_bindings.push_back(
				yaap::ColumnBinding{yaap::TableIndex{agg_ti}, yaap::ProjectionIndex{0}});

			if (!cp_tree)
			{
				cp_tree = std::move(agg);
			}
			else
			{
				auto cp = std::make_unique<yaap::LogicalCrossProduct>();
				cp->estimated_cardinality = 1;
				cp->children.push_back(std::move(cp_tree));
				cp->children.push_back(std::move(agg));
				cp_tree = std::move(cp);
			}
		}

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{next_ti++});
		top_proj->estimated_cardinality = 1;
		for (size_t i = 0; i < agg_out_bindings.size(); ++i)
		{
			top_proj->output_names.push_back("c" + std::to_string(i + 1));
			top_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				agg_out_bindings[i], "agg", "cnt", LogicalType::Bigint()));
		}
		top_proj->children.push_back(std::move(cp_tree));

		yaap::ScalarAggregateFusion fusion;
		auto out = fusion.Optimize(std::move(top_proj));
		assert(out != nullptr);
		size_t sales_gets = 0;
		size_t sales_gets_with_or = 0;
		count_sales_gets(count_sales_gets, out.get(), sales_gets, sales_gets_with_or);
		assert(sales_gets == 1);
		assert(sales_gets_with_or == 1);
	}

	/* 4. CSE signature distinction for BoundFunctionExpression::filter_expr */
	{
		auto make_filtered_fn_branch = [&](size_t g_ti, size_t p_ti, int32_t fval) {
			auto g = make_sales_get(g_ti);
			auto fn = yaap::MakeBoundComparison(
				"=",
				col_ref(g_ti, 0, "sales", "tag", LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1")));
			static_cast<yaap::BoundFunctionExpression *>(fn.get())->filter_expr =
				yaap::MakeBoundComparison(
					"=",
					col_ref(g_ti, 1, "sales", "qty", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(
						Value::Integer(fval, std::to_string(fval))));
			auto p = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{p_ti});
			p->estimated_cardinality = 100000;
			p->output_names = {"k", "flag"};
			p->expressions.push_back(col_ref(g_ti, 0, "sales", "tag", LogicalType::Integer()));
			p->expressions.push_back(std::move(fn));
			p->children.push_back(std::move(g));
			return p;
		};

		auto left = make_filtered_fn_branch(1, 2, 10);
		auto right = make_filtered_fn_branch(3, 4, 20);
		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		join->estimated_cardinality = 100000;
		join->conditions.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(2, 0, "p1", "k", LogicalType::Integer()),
			col_ref(4, 0, "p2", "k", LogicalType::Integer())));
		join->children.push_back(std::move(left));
		join->children.push_back(std::move(right));

		yaap::CommonSubplanElimination cse;
		auto out = cse.Optimize(std::move(join));
		assert(out != nullptr);
		assert(out->type != yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
	}

	/* 5. Second-pass review fixes:
	 *    - JOIN_SINGLE base slot (slot 0) fuses with right branch (`FROM (SELECT agg...)` + `SELECT (SELECT agg...)`)
	 *    - LOGICAL_LIMIT expression referencing a fused branch output is collected & rewritten cleanly
	 *    - Bare positional CROSS_PRODUCT root (without top LogicalProjection) is NOT rewritten in a schema-altering way */
	{
		/* 5a. JOIN_SINGLE base + 1 right branch + LOGICAL_LIMIT referencing right branch */
		auto g_base = make_sales_get(1);
		g_base->filters.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(1, 1, "sales", "qty", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
		auto agg_base = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{2}, yaap::TableIndex{3});
		agg_base->estimated_cardinality = 1;
		agg_base->aggregate_names.push_back("c1");
		agg_base->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_star_fn, false, LogicalType::Bigint()));
		agg_base->children.push_back(std::move(g_base));

		auto g_right = make_sales_get(4);
		g_right->filters.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(4, 1, "sales", "qty", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(2, "2"))));
		auto agg_right = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{5}, yaap::TableIndex{6});
		agg_right->estimated_cardinality = 1;
		agg_right->aggregate_names.push_back("c2");
		agg_right->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_star_fn, false, LogicalType::Bigint()));
		agg_right->children.push_back(std::move(g_right));

		auto sj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_SINGLE);
		sj->estimated_cardinality = 1;
		sj->children.push_back(std::move(agg_base));
		sj->children.push_back(std::move(agg_right));

		auto top_proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{7});
		top_proj->estimated_cardinality = 1;
		top_proj->output_names = {"c1"};
		top_proj->expressions.push_back(col_ref(3, 0, "agg", "c1", LogicalType::Bigint()));
		top_proj->children.push_back(std::move(sj));

		/* Only LOGICAL_LIMIT references agg_right (table 6, col 0)! */
		auto lim = std::make_unique<yaap::LogicalLimit>();
		lim->limit_count = col_ref(6, 0, "agg", "c2", LogicalType::Bigint());
		lim->estimated_cardinality = 1;
		lim->children.push_back(std::move(top_proj));

		yaap::ScalarAggregateFusion fusion;
		auto out = fusion.Optimize(std::move(lim));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_LIMIT);
		size_t sales_gets = 0;
		size_t sales_gets_with_or = 0;
		count_sales_gets(count_sales_gets, out.get(), sales_gets, sales_gets_with_or);
		assert(sales_gets == 1);
		assert(sales_gets_with_or == 1);
		const auto *out_lim = static_cast<const yaap::LogicalLimit *>(out.get());
		assert(out_lim->limit_count != nullptr &&
			   out_lim->limit_count->type == yaap::ExpressionType::BOUND_COLUMN_REF);
		const auto *lim_cr = static_cast<const yaap::BoundColumnRefExpression *>(out_lim->limit_count.get());
		/* Rewritten away from old table 6 onto the fused aggregate! */
		assert(lim_cr->binding.table_index.index != 6);

		/* 5b. Bare positional CROSS_PRODUCT directly under LOGICAL_SET_OPERATION without LogicalProjection is preserved */
		auto g_a = make_sales_get(10);
		g_a->filters.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(10, 1, "sales", "qty", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
		auto agg_a = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{11}, yaap::TableIndex{12});
		agg_a->estimated_cardinality = 1;
		agg_a->aggregate_names.push_back("ca");
		agg_a->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_star_fn, false, LogicalType::Bigint()));
		agg_a->children.push_back(std::move(g_a));

		auto g_b = make_sales_get(13);
		g_b->filters.push_back(yaap::MakeBoundComparison(
			"=",
			col_ref(13, 1, "sales", "qty", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(2, "2"))));
		auto agg_b = std::make_unique<yaap::LogicalAggregate>(
			yaap::TableIndex{14}, yaap::TableIndex{15});
		agg_b->estimated_cardinality = 1;
		agg_b->aggregate_names.push_back("cb");
		agg_b->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
			"count", cnt_star_fn, false, LogicalType::Bigint()));
		agg_b->children.push_back(std::move(g_b));

		auto bare_cp = std::make_unique<yaap::LogicalCrossProduct>();
		bare_cp->estimated_cardinality = 1;
		bare_cp->children.push_back(std::move(agg_a));
		bare_cp->children.push_back(std::move(agg_b));

		auto ord = std::make_unique<yaap::LogicalOrder>();
		ord->orders.push_back(yaap::OrderByNode{col_ref(12, 0, "agg", "ca", LogicalType::Bigint()), true, false});
		ord->children.push_back(std::move(bare_cp));

		auto out_pos = fusion.Optimize(std::move(ord));
		assert(out_pos != nullptr);
		assert(out_pos->children.size() == 1 &&
			   out_pos->children[0]->type == yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT);
	}
}

void
TestSlicedPerRowScratchReuseAndSelect()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	auto make_col = [](size_t tbl, size_t col, LogicalType lt) {
		return std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tbl}, yaap::ProjectionIndex{col}},
			"t",
			"c",
			lt);
	};

	std::vector<ExprInputColumn> inputs;
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
		true, true, 0, PhysicalType::INT32, LogicalType::Integer()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
		true, true, 1, PhysicalType::INT32, LogicalType::Integer()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}},
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{2}},
		true, true, 2, PhysicalType::INT32, LogicalType::Integer()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{3}},
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{3}},
		true, true, 3, PhysicalType::STRING, LogicalType::Varchar()});

	/* 1. Compiled CASE under per-row slicing (2 throwing divisions):
	 *    - Row 0 produces NULL (sets acc_has_null = true)
	 *    - Rows 1..3 produce >12B heap strings allocated into scratch slots via kStrConcat,
	 *      verifying cross-row scratch type reuse (INT32 <-> STRING), acc_col.SetValid(r),
	 *      and deep heap string survival after scratch PrepareForReuse(). */
	{
		auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Varchar());
		auto div1 = yaap::MakeBoundBinaryArith(
			"/", make_col(1, 0, LogicalType::Integer()), make_col(1, 1, LogicalType::Integer()));
		auto when1 = yaap::MakeBoundComparison(
			"=", std::move(div1),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(0, "0")));
		case_expr->case_checks.push_back(yaap::CaseCheck{
			std::move(when1),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Varchar()))});

		auto div2 = yaap::MakeBoundBinaryArith(
			"/", make_col(1, 0, LogicalType::Integer()), make_col(1, 2, LogicalType::Integer()));
		auto when2 = yaap::MakeBoundComparison(
			">=", std::move(div2),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(5, "5")));
		auto concat_then = std::make_unique<yaap::BoundFunctionExpression>(
			"concat",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kStrConcat, "concat",
				{LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Varchar()),
			LogicalType::Varchar());
		concat_then->children.push_back(make_col(1, 3, LogicalType::Varchar()));
		concat_then->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("_then_branch_long_suffix")));
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(when2), std::move(concat_then)});

		auto concat_else = std::make_unique<yaap::BoundFunctionExpression>(
			"concat",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kStrConcat, "concat",
				{LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Varchar()),
			LogicalType::Varchar());
		concat_else->children.push_back(make_col(1, 3, LogicalType::Varchar()));
		concat_else->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("_else_branch_long_suffix")));
		case_expr->else_expr = std::move(concat_else);

		ExprProgram prog;
		uint16_t next_out = 4;
		ExprCompileResult res{};
		assert(CompileExpr(case_expr.get(), prog, next_out, inputs, nullptr, res));
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		MaskFramePool mask_pool;
		EvalCtx ctx{};
		ctx.mask_frame_pool = &mask_pool;

		int32_t *c0 = arena.EnsureInt32Slot(0);
		int32_t *c1 = arena.EnsureInt32Slot(1);
		int32_t *c2 = arena.EnsureInt32Slot(2);
		EvalStringRef *c3 = arena.EnsureStringSlot(3);
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.EnsureValiditySlot(1)->set_all_valid();
		arena.EnsureValiditySlot(2)->set_all_valid();
		arena.EnsureValiditySlot(3)->set_all_valid();

		/* Row 0: 1 / 2 == 0 -> NULL (div2 denominator c2[0]=0 is short-circuited!) */
		c0[0] = 1;  c1[0] = 2; c2[0] = 0; c3[0] = arena.StoreStringBytes("row0_prefix", 11);
		/* Row 1: 10 / 2 == 5 (!=0), 10 / 2 == 5 (>=5) -> THEN heap string (>12B) */
		c0[1] = 10; c1[1] = 2; c2[1] = 2; c3[1] = arena.StoreStringBytes("row1_prefix", 11);
		/* Row 2: 6 / 2 == 3 (!=0), 6 / 2 == 3 (<5) -> ELSE heap string (>12B) */
		c0[2] = 6;  c1[2] = 2; c2[2] = 2; c3[2] = arena.StoreStringBytes("row2_prefix", 11);
		/* Row 3: 12 / 2 == 6 (!=0), 12 / 2 == 6 (>=5) -> THEN heap string (>12B) */
		c0[3] = 12; c1[3] = 2; c2[3] = 2; c3[3] = arena.StoreStringBytes("row3_prefix", 11);

		ExprExecutor::Execute(ctx, batch, prog);
		assert(SlotIsNull(arena, static_cast<uint8_t>(res.slot), 0));
		assert(!SlotIsNull(arena, static_cast<uint8_t>(res.slot), 1));
		assert(ReadStr(arena, batch, static_cast<uint8_t>(res.slot), 1) ==
			   "row1_prefix_then_branch_long_suffix");
		assert(!SlotIsNull(arena, static_cast<uint8_t>(res.slot), 2));
		assert(ReadStr(arena, batch, static_cast<uint8_t>(res.slot), 2) ==
			   "row2_prefix_else_branch_long_suffix");
		assert(!SlotIsNull(arena, static_cast<uint8_t>(res.slot), 3));
		assert(ReadStr(arena, batch, static_cast<uint8_t>(res.slot), 3) ==
			   "row3_prefix_then_branch_long_suffix");
	}

	/* 2. External input-slot clobber protection + shared scratch type switch (INT32 -> STRING) */
	{
		ExprProgram prog;
		const uint16_t fid_div = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "div",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
		const uint16_t s_scratch = MakeExprScratchSlot(0);

		/* Step 0: scratch0 (INT32) = slot0 / slot1 */
		SerializedExprStep st0{};
		st0.kind = StepKind::CALL_SCALAR;
		st0.func_binding_idx = fid_div;
		st0.out = MakeStepOperand(s_scratch, LogicalType::Integer());
		std::vector<StepOperand> a0{
			MakeStepOperand(0, LogicalType::Integer()),
			MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(st0, &a0);

		/* Step 1: slot0 (clobbers external input slot 0!) = scratch0 / slot1 */
		SerializedExprStep st1{};
		st1.kind = StepKind::CALL_SCALAR;
		st1.func_binding_idx = fid_div;
		st1.out = MakeStepOperand(0, LogicalType::Integer());
		std::vector<StepOperand> a1{
			MakeStepOperand(s_scratch, LogicalType::Integer()),
			MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(st1, &a1);

		prog.exprs.push_back(BoundExprDesc{0, 2, 0, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		int32_t *s0 = arena.EnsureInt32Slot(0);
		int32_t *s1 = arena.EnsureInt32Slot(1);
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.EnsureValiditySlot(1)->set_all_valid();
		s0[0] = 40; s1[0] = 2; /* 40 / 2 / 2 = 10 */
		s0[1] = 90; s1[1] = 3; /* 90 / 3 / 3 = 10 */
		s0[2] = 64; s1[2] = 4; /* 64 / 4 / 4 = 4 */

		ExprExecutor::Execute(ctx, batch, prog);
		const int32_t *out0 = arena.TryInt32Slot(0);
		assert(out0[0] == 10 && out0[1] == 10 && out0[2] == 4);
	}

	/* 3. ExprExecutor::Select with RangeMayNeedPerRowSlicing:
	 *    Filter `(c0 / c2) / c1 > 3` has select_fn != nullptr on `>` and 2 throwing divisions. */
	{
		auto div_inner = yaap::MakeBoundBinaryArith(
			"/", make_col(1, 0, LogicalType::Integer()), make_col(1, 2, LogicalType::Integer()));
		auto div_outer = yaap::MakeBoundBinaryArith(
			"/", std::move(div_inner), make_col(1, 1, LogicalType::Integer()));
		auto cmp_gt = yaap::MakeBoundComparison(
			">", std::move(div_outer),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(3, "3")));

		std::vector<yaap::Expression *> filters{cmp_gt.get()};
		ExprProgram fprog;
		assert(CompileFilterProgram(filters, inputs, fprog));
		fprog.ResolveBindings();

		/* 3a. Vectorized batch evaluation raises a real arithmetic error when the batch
		 *     contains both a division-by-zero (row 0, outer step) and an overflow
		 *     (row 1, inner step); step-level vector execution catches inner overflow first. */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			int32_t *c0 = arena.EnsureInt32Slot(0);
			int32_t *c1 = arena.EnsureInt32Slot(1);
			int32_t *c2 = arena.EnsureInt32Slot(2);
			arena.EnsureValiditySlot(0)->set_all_valid();
			arena.EnsureValiditySlot(1)->set_all_valid();
			arena.EnsureValiditySlot(2)->set_all_valid();

			c0[0] = 10; c2[0] = 2;  c1[0] = 0; /* inner=5, outer=5/0 -> DIVISION_BY_ZERO */
			c0[1] = std::numeric_limits<int32_t>::min();
			c2[1] = -1; c1[1] = 1; /* inner=INT32_MIN/-1 -> NUMERIC_OUT_OF_RANGE */

			uint16_t sel[4]{};
			bool caught_arith_error = false;
			try
			{
				(void) ExprExecutor::Select(ctx, batch, fprog, sel);
			}
			catch (const CoreEvalError &e)
			{
				caught_arith_error = (e.code() == CoreErrorCode::DIVISION_BY_ZERO ||
									  e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE);
			}
			assert(caught_arith_error);
		}

		/* 3b. Non-throwing rows + NULL row select accurately */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 4;
			EvalBatch batch{4, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			int32_t *c0 = arena.EnsureInt32Slot(0);
			int32_t *c1 = arena.EnsureInt32Slot(1);
			int32_t *c2 = arena.EnsureInt32Slot(2);
			auto *v0 = arena.EnsureValiditySlot(0);
			v0->set_all_valid();
			arena.EnsureValiditySlot(1)->set_all_valid();
			arena.EnsureValiditySlot(2)->set_all_valid();

			c0[0] = 10; c2[0] = 2; c1[0] = 1; /* 5 > 3 -> match */
			c0[1] = 4;  c2[1] = 2; c1[1] = 1; /* 2 > 3 -> false */
			c0[2] = 99; c2[2] = 1; c1[2] = 1; v0->set_null(2); /* NULL -> false */
			c0[3] = 20; c2[3] = 2; c1[3] = 2; /* 5 > 3 -> match */

			uint16_t sel[4]{};
			const uint16_t got = ExprExecutor::Select(ctx, batch, fprog, sel);
			assert(got == 2 && sel[0] == 0 && sel[1] == 3);
		}
	}

	/* 4. Embedded NUL parity in ILIKE / lower / upper (matching PG str_tolower/asc_tolower) */
	{
		assert(!kernels::MatchSqlLikePattern("\0", 1, "", 0, /*case_insensitive=*/false));
		assert(kernels::MatchSqlLikePattern("\0", 1, "", 0, /*case_insensitive=*/true));
		assert(kernels::MatchSqlLikePattern("A\0B", 3, "a", 1, /*case_insensitive=*/true));
		assert(kernels::MatchSqlLikePattern("a", 1, "A\0B", 3, /*case_insensitive=*/true));

		ExprProgram lprog;
		const uint16_t fl = lprog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLower, "lower", {LogicalType::Varchar()}, LogicalType::Varchar()));
		SerializedExprStep sl{};
		sl.kind = StepKind::CALL_SCALAR;
		sl.func_binding_idx = fl;
		sl.out = MakeStepOperand(1, LogicalType::Varchar());
		std::vector<StepOperand> al{MakeStepOperand(0, LogicalType::Varchar())};
		lprog.AppendStep(sl, &al);
		lprog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		lprog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 2;
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		EvalStringRef *s0 = arena.EnsureStringSlot(0);
		arena.EnsureValiditySlot(0)->set_all_valid();
		s0[0] = arena.StoreStringBytes("\0", 1);
		s0[1] = arena.StoreStringBytes("Ab\0Cd", 5);
		ExprExecutor::Execute(ctx, batch, lprog);
		assert(ReadStr(arena, batch, 1, 0).empty());
		assert(ReadStr(arena, batch, 1, 1) == "ab");
	}
}

void
TestArchAuditRemediationInvariants()
{
	/* 1. CanonicalizeExpr distinguishes HOST_ADAPTER payloads and LogicalType traits */
	{
		LogicalType vc_c = LogicalType::Varchar(/*coll_tag=*/100, kCapByteHashEq);
		LogicalType vc_icu = LogicalType::Varchar(/*coll_tag=*/12345, /*caps=*/0);
		LogicalType bpchar_c = vc_c;
		bpchar_c.flags |= kFlagTrimSpaces;
		assert(vc_c == vc_icu && !vc_c.ExactEquals(vc_icu));
		assert(vc_c.ExactToString() != vc_icu.ExactToString());
		assert(vc_c.ExactToString() != bpchar_c.ExactToString());

		std::map<size_t, size_t> canon_map{{1, 0}};
		auto col_c = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t", "s", vc_c);
		auto col_icu = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t", "s", vc_icu);
		bool ok1 = true, ok2 = true;
		assert(yaap::CanonicalizeExpr(col_c.get(), canon_map, ok1) !=
			   yaap::CanonicalizeExpr(col_icu.get(), canon_map, ok2));
		assert(ok1 && ok2);

		BoundFunction host1;
		host1.provider = FunctionProviderKind::HOST_ADAPTER;
		host1.host_payload = {0x01, 0x02, 0x03, 0x04};
		host1.properties.deterministic = true;

		BoundFunction host2 = host1;
		host2.host_payload = {0x01, 0x02, 0x03, 0x99};

		auto fn1 = std::make_unique<yaap::BoundFunctionExpression>("udf", host1, vc_c);
		fn1->children.push_back(col_c->Copy());
		auto fn2 = std::make_unique<yaap::BoundFunctionExpression>("udf", host2, vc_c);
		fn2->children.push_back(col_c->Copy());

		ok1 = true;
		ok2 = true;
		const std::string k1 = yaap::CanonicalizeExpr(fn1.get(), canon_map, ok1);
		const std::string k2 = yaap::CanonicalizeExpr(fn2.get(), canon_map, ok2);
		assert(ok1 && ok2 && k1 != k2);
	}

	/* 2. Equality constant derivation rejects HOST_ADAPTER / cross-collation / BPCHAR mismatch */
	{
		LogicalType vc_c = LogicalType::Varchar(/*coll_tag=*/100, kCapByteHashEq);
		LogicalType vc_casefold = LogicalType::Varchar(/*coll_tag=*/9999, /*caps=*/0);
		LogicalType bpchar_c = vc_c;
		bpchar_c.flags |= kFlagTrimSpaces;

		BoundFunction host_eq;
		host_eq.provider = FunctionProviderKind::HOST_ADAPTER;
		host_eq.host_payload = {0x10, 0x20};
		host_eq.properties.deterministic = true;

		auto host_eq_expr = std::make_unique<yaap::BoundFunctionExpression>(
			"=", host_eq, LogicalType::Boolean());
		host_eq_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t", "s", vc_casefold));
		host_eq_expr->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			Value::Varchar("abc")));
		host_eq_expr->children[1]->return_type = vc_casefold;
		assert(!yaap::CanPropagateNativeEquality(host_eq_expr.get()));

		auto get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 1000, "t");
		get->filters.push_back(host_eq_expr->Copy());
		std::map<yaap::BindingKey, const yaap::BoundConstantExpression *> known;
		yaap::CollectKnownOutputConstants(get.get(), known);
		assert(known.empty());

		/* Cross-collation / BPCHAR-vs-VARCHAR join equality must not derive RHS filter */
		auto c_lit = std::make_unique<yaap::BoundConstantExpression>(Value::Varchar("abc"));
		c_lit->return_type = vc_c;
		std::map<yaap::BindingKey, const yaap::BoundConstantExpression *> left_consts{
			{{1, 0}, c_lit.get()}};
		std::set<size_t> right_tables{2};

		auto join_eq_mismatch = std::make_unique<yaap::BoundFunctionExpression>("=");
		join_eq_mismatch->return_type = LogicalType::Boolean();
		join_eq_mismatch->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t1", "s", vc_c));
		join_eq_mismatch->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}}, "t2", "s", bpchar_c));
		assert(yaap::TryDeriveRightFilterFromLeftConstant(
				   join_eq_mismatch.get(), left_consts, right_tables, nullptr) == nullptr);

		auto join_eq_exact = std::make_unique<yaap::BoundFunctionExpression>("=");
		join_eq_exact->return_type = LogicalType::Boolean();
		join_eq_exact->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}}, "t1", "s", vc_c));
		join_eq_exact->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}}, "t2", "s", vc_c));
		assert(yaap::TryDeriveRightFilterFromLeftConstant(
				   join_eq_exact.get(), left_consts, right_tables, nullptr) != nullptr);
	}

	/* 3. decimal_special nested ScopedAttach + CaptureState/RestoreState + EvalCtx preservation */
	{
		decimal_special::Detach();
		assert(!decimal_special::IsAttached());

		uint32_t outer_flag = 0;
		uint32_t inner_flag = 0;
		{
			decimal_special::ScopedAttach outer_scope(&outer_flag);
			assert(decimal_special::IsAttached());
			decimal_special::Note();
			assert(decimal_special::Seen());
			assert(outer_flag == 1u);

			const auto saved = decimal_special::CaptureState();
			{
				decimal_special::ScopedAttach inner_scope(&inner_flag);
				assert(decimal_special::IsAttached());
				assert(!decimal_special::Seen()); /* inner query starts clean */
				decimal_special::RestoreState(saved); /* simulate PG_CATCH restore */
				assert(decimal_special::Seen());
				assert(inner_flag == 0u);
			}
			decimal_special::RestoreState(saved);
			assert(decimal_special::IsAttached());
			assert(decimal_special::Seen());
		}
		assert(!decimal_special::IsAttached());

		/* ExprExecutor::Execute reads decimal_special::Seen() at entry (keeping finite
		 * fast path active when false) and monotonically ORs after host_fn calls */
		struct DetachingNoopHostFn final : public HostScalarFunction {
			DetachingNoopHostFn() : HostScalarFunction(FunctionProperties{}) {}
			void Execute(EvalCtx &, EvalBatch &b, const SerializedExprStep &st,
						 const ExprProgram &) const override
			{
				/* Simulate a misbehaving host callback clearing thread flag mid-program */
				decimal_special::Detach();
				int32_t *dst = b.arena->EnsureInt32Slot(st.out.slot);
				b.arena->EnsureValiditySlot(st.out.slot)->set_all_valid();
				for (uint16_t r = 0; r < b.physical_count; ++r)
					dst[r] = 7;
			}
		};

		DetachingNoopHostFn host_fn_obj;
		ExprProgram host_prog;
		SerializedExprStep hs{};
		hs.kind = StepKind::CALL_SCALAR;
		hs.func_binding_idx = 0;
		hs.out = MakeStepOperand(1, LogicalType::Integer());
		host_prog.AppendStep(hs);
		host_prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		ResolvedFuncTarget rft{};
		rft.host_fn = &host_fn_obj;
		host_prog.resolved_funcs.push_back(rft);

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		decimal_special::Detach();
		ExprExecutor::Execute(ctx, batch, host_prog);
		assert(!ctx.decimal_special_seen); /* finite-only fast path preserved */

		decimal_special::Note();
		ExprExecutor::Execute(ctx, batch, host_prog);
		assert(ctx.decimal_special_seen); /* mid-program Detach() did not clobber true */
		decimal_special::Detach();
	}
}

void
TestArchReviewTransparentCastAndChar1Split()
{
	const auto &freg = FunctionRegistry::Instance();

	/* 1. LogicalTypeId::CHAR1 (PostgreSQL single-byte "char") vs signed SQL TINYINT */
	static_assert(sizeof(LogicalType) == 16, "LogicalType must remain 16-byte POD");
	const LogicalType c1 = LogicalType::SingleByteChar();
	const LogicalType ti = LogicalType::Tinyint();
	assert(c1.id == LogicalTypeId::CHAR1);
	assert(c1.StoragePhysicalType() == PhysicalType::INT8);
	assert(c1.IsSingleByteChar());
	assert(!c1.IsIntegral() && !c1.IsSignedIntegral());

	assert(ti.id == LogicalTypeId::TINYINT);
	assert(ti.StoragePhysicalType() == PhysicalType::INT8);
	assert(ti.IsIntegral() && ti.IsSignedIntegral());
	assert(!ti.IsSingleByteChar());

	const Value vc_hi = Value::SingleByteChar(0xFEu);
	const Value vt_neg = Value::Tinyint(-2);
	assert(!vc_hi.IsNull() && vc_hi.HasInt64() && vc_hi.GetInt64() == 254);
	assert(!vt_neg.IsNull() && vt_neg.HasInt64() && vt_neg.GetInt64() == -2);

	yaap::SynthesizedBinaryBinding c1_cmp{};
	assert(yaap::TryResolveComparisonBinding("<", c1, c1, c1_cmp));
	assert(c1_cmp.bound_fn.native_kernel_id == NativeKernelId::kCmpU8);

	yaap::SynthesizedBinaryBinding ti_cmp{};
	assert(yaap::TryResolveComparisonBinding("<", ti, ti, ti_cmp));
	assert(ti_cmp.bound_fn.native_kernel_id != NativeKernelId::kCmpU8);

	/* Vectorized GREATEST / LEAST over CHAR1 (unsigned byte) vs TINYINT (signed int8_t) */
	{
		ExprProgram prog;
		const uint16_t f_c1_max = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMinMax, "greatest", {c1, c1}, c1));
		const uint16_t f_c1_min = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMinMax, "least", {c1, c1}, c1));
		const uint16_t f_ti_max = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMinMax, "greatest", {ti, ti}, ti));
		const uint16_t f_ti_min = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kMinMax, "least", {ti, ti}, ti));

		auto add_step = [&](uint16_t fidx, uint8_t is_least, uint16_t s_a, uint16_t s_b, uint16_t s_out, LogicalType lt) {
			SerializedExprStep st{};
			st.kind = StepKind::CALL_SCALAR;
			st.func_binding_idx = fidx;
			st.bind_data.sub_op = is_least;
			st.out = MakeStepOperand(s_out, lt);
			std::vector<StepOperand> args{MakeStepOperand(s_a, lt), MakeStepOperand(s_b, lt)};
			prog.AppendStep(st, &args);
		};
		add_step(f_c1_max, 0, 0, 1, 2, c1);
		add_step(f_c1_min, 1, 0, 1, 3, c1);
		add_step(f_ti_max, 0, 0, 1, 4, ti);
		add_step(f_ti_min, 1, 0, 1, 5, ti);
		prog.exprs.push_back(BoundExprDesc{0, 4, 5, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		uint8_t *col0 = arena.EnsureUInt8Slot(0);
		uint8_t *col1 = arena.EnsureUInt8Slot(1);
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.EnsureValiditySlot(1)->set_all_valid();
		/* 0xFE is 254 as unsigned CHAR1 (> 65 'A'), but -2 as signed TINYINT (< 65)! */
		col0[0] = 0xFEu;
		col1[0] = 65u;

		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.EnsureUInt8Slot(2)[0] == 0xFEu);
		assert(arena.EnsureUInt8Slot(3)[0] == 65u);
		assert(static_cast<int8_t>(arena.EnsureUInt8Slot(4)[0]) == 65);
		assert(static_cast<int8_t>(arena.EnsureUInt8Slot(5)[0]) == -2);
	}

	/* 2. IsTransparentCastExprNode rejects narrowing / typmod-enforcing / host-adapter casts
	 *    even when allow_name_passthrough = true! */
	{
		const yaap::ColumnBinding cb{yaap::TableIndex{1}, yaap::ProjectionIndex{0}};

		/* Narrowing int8 -> int4 via BoundFunctionExpression("int4") MUST be rejected! */
		auto narrow_i8_to_i4 = std::make_unique<yaap::BoundFunctionExpression>(
			"int4",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastIntToInt, "int4",
				{LogicalType::Bigint()}, LogicalType::Integer()),
			LogicalType::Integer());
		narrow_i8_to_i4->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "x", LogicalType::Bigint()));
		assert(!IsTransparentCastExprNode(narrow_i8_to_i4.get()));
		assert(!IsTransparentCastExprNode(narrow_i8_to_i4.get()));

		/* Narrowing int4 -> int2 MUST be rejected! */
		auto narrow_i4_to_i2 = std::make_unique<yaap::BoundFunctionExpression>(
			"int2",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastIntToInt, "int2",
				{LogicalType::Integer()}, LogicalType::Smallint()),
			LogicalType::Smallint());
		narrow_i4_to_i2->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "x", LogicalType::Integer()));
		assert(!IsTransparentCastExprNode(narrow_i4_to_i2.get()));

		/* Narrowing float8 -> float4 MUST be rejected! */
		auto narrow_f8_to_f4 = std::make_unique<yaap::BoundFunctionExpression>(
			"float4",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastFloatToFloat, "float4",
				{LogicalType::Double()}, LogicalType::Real()),
			LogicalType::Real());
		narrow_f8_to_f4->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "f", LogicalType::Double()));
		assert(!IsTransparentCastExprNode(narrow_f8_to_f4.get()));

		/* Narrowing NUMERIC(18,2) -> NUMERIC(5,2) with NUMERIC_TYPMOD MUST be rejected! */
		BoundFunction bf_num = freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDecToDec, "numeric",
			{LogicalType::Decimal(18, 2)}, LogicalType::Decimal(5, 2),
			KernelBindData::NumericTypmod(5, 2));
		auto narrow_num = std::make_unique<yaap::BoundFunctionExpression>(
			"numeric", bf_num, LogicalType::Decimal(5, 2));
		narrow_num->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "d", LogicalType::Decimal(18, 2)));
		assert(!IsTransparentCastExprNode(narrow_num.get()));

		/* HOST_ADAPTER function named "int8" MUST be rejected! */
		BoundFunction bf_host;
		bf_host.provider = FunctionProviderKind::HOST_ADAPTER;
		bf_host.host_payload = {1};
		bf_host.signature.name = "int8";
		bf_host.signature.arg_types = {LogicalType::Integer()};
		bf_host.signature.return_type = LogicalType::Bigint();
		auto host_i4_to_i8 = std::make_unique<yaap::BoundFunctionExpression>(
			"int8", bf_host, LogicalType::Bigint());
		host_i4_to_i8->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "x", LogicalType::Integer()));
		assert(!IsTransparentCastExprNode(host_i4_to_i8.get()));

		/* Genuine widening native int4 -> int8 IS transparent! */
		auto widen_i4_to_i8 = std::make_unique<yaap::BoundFunctionExpression>(
			"int8",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCastIntToInt, "int8",
				{LogicalType::Integer()}, LogicalType::Bigint()),
			LogicalType::Bigint());
		widen_i4_to_i8->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "x", LogicalType::Integer()));
		assert(IsTransparentCastExprNode(widen_i4_to_i8.get()));

		/* String passthrough varchar -> text IS transparent iff allow_string_casts && allow_name_passthrough */
		auto str_to_text = std::make_unique<yaap::BoundFunctionExpression>(
			"text",
			freg.MakeNativeBoundFunction(
				NativeKernelId::kCopySlot, "text",
				{LogicalType::Varchar()}, LogicalType::Varchar()),
			LogicalType::Varchar());
		str_to_text->children.push_back(
			std::make_unique<yaap::BoundColumnRefExpression>(cb, "t", "s", LogicalType::Varchar()));
		assert(IsTransparentCastExprNode(str_to_text.get()));
	}
}

void
TestMainBranchReviewFixes()
{
	/* 1. UTF-8 '%' backtracking must advance by codepoint, never mid-codepoint bytes */
	{
		const char *utf8_s = "\xc3\xa9x"; /* "éx" (2-byte UTF-8 + 'x') */
		const char *mid_pat = "%\xa9%";   /* continuation byte only */
		const char *full_pat = "%\xc3\xa9%";
		assert(!kernels::MatchSqlLikePattern(
			utf8_s, static_cast<uint32_t>(std::strlen(utf8_s)),
			mid_pat, static_cast<uint32_t>(std::strlen(mid_pat)), false));
		assert(kernels::MatchSqlLikePattern(
			utf8_s, static_cast<uint32_t>(std::strlen(utf8_s)),
			full_pat, static_cast<uint32_t>(std::strlen(full_pat)), false));

		const char *cjk = "\xe4\xb8\xad\xe6\x96\x87"; /* "中文" */
		const char *bad_cjk = "%\xb8%";
		const char *ok_cjk = "%\xe6\x96\x87";
		assert(!kernels::MatchSqlLikePattern(
			cjk, static_cast<uint32_t>(std::strlen(cjk)),
			bad_cjk, static_cast<uint32_t>(std::strlen(bad_cjk)), false));
		assert(kernels::MatchSqlLikePattern(
			cjk, static_cast<uint32_t>(std::strlen(cjk)),
			ok_cjk, static_cast<uint32_t>(std::strlen(ok_cjk)), false));
	}

	/* 2. YaapStringView & TdcStringRef 5..12B inline layout without subobject UB */
	{
		const char *s12 = "0123456789ab";
		YaapStringView v12 = YaapStringView::MakeInline(s12, 12);
		assert(v12.is_inline());
		assert(v12.sv() == "0123456789ab");
		YaapStringView v5 = YaapStringView::MakeInline("hello", 5);
		assert(v5.is_inline());
		assert(v5.sv() == "hello");
		assert(v12.CompareBytewise(v5) < 0);

		TdcStringRef t12 = TdcStringRef::MakeInline(s12, 12);
		assert(t12.is_inline());
		assert(std::memcmp(TdcStringRefDataPtr(t12, nullptr), s12, 12) == 0);
		TdcStringRef uninit = TdcStringRef::MakeUninitializedAgg();
		assert(IsUninitializedTdcStringAgg(uninit));
		assert(!IsUninitializedTdcStringAgg(TdcStringRef::MakeEmpty()));
	}

	/* 3. WelfordStddevStateOps overflow/Inf guard */
	{
		uint8_t state[agg_kernels::WelfordStddevStateOps::kStateSize];
		agg_kernels::WelfordStddevStateOps::Init(state);
		agg_kernels::WelfordStddevStateOps::UpdateFinite(state, 1e200);
		agg_kernels::WelfordStddevStateOps::UpdateFinite(state, -1e200);
		bool has_val = false;
		bool is_special = false;
		NumericWideInt out = 0;
		agg_kernels::WelfordStddevStateOps::FinalizeScaledSampleStddev(
			state, 1000000, has_val, is_special, out);
		assert(has_val && is_special && out == kDecimalInfinity);
	}

	/* 4. 64-bit DECIMAL special constants must NOT decode as finite LIMIT values */
	{
		yaap::BoundConstantExpression nan_const(
			Value::Decimal(kDecimal64NaN, 10, 2));
		uint64_t v = 0;
		assert(!yaap::core::TryParseLimitConstantUInt64(&nan_const, v));
		yaap::BoundConstantExpression inf_const(
			Value::Decimal(kDecimal64Infinity, 10, 2));
		assert(!yaap::core::TryParseLimitConstantUInt64(&inf_const, v));
		yaap::BoundConstantExpression finite_const(
			Value::Decimal(500, 10, 2));
		assert(yaap::core::TryParseLimitConstantUInt64(&finite_const, v) && v == 5);
	}
}

void
TestExprTypeSystemAuditFixes()
{
	const FunctionRegistry &reg = FunctionRegistry::Instance();

	/* 1. Value 64-bit DECIMAL dual representation (SetInt64 vs SetInt128) */
	{
		Value v64 = Value::Decimal(static_cast<int64_t>(12345), 10, 2);
		Value v_both = Value::Decimal(static_cast<int64_t>(12345), 10, 2);
		v_both.SetInt128(WideIntFromInt64(12345));
		assert(v64.Equals(v_both));
		assert(v64.Hash() == v_both.Hash());
	}

	/* 2. DECIMAL / DECIMAL round-half-away-from-zero (PG numeric_div semantics) */
	{
		LogicalType dec2 = LogicalType::Decimal(10, 2);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(reg.MakeNativeBoundFunction(
			NativeKernelId::kDivDec, "/", {dec2, dec2}, dec2));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(2, dec2);
		std::vector<StepOperand> args{MakeStepOperand(0, dec2), MakeStepOperand(1, dec2)};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 4;
		int64_t *lhs = arena.EnsureInt64Slot(0);
		int64_t *rhs = arena.EnsureInt64Slot(1);
		/* 2.00 / 3.00 = 0.67, -2.00 / 3.00 = -0.67, 0.05 / 2.00 = 0.03, -0.05 / 2.00 = -0.03 */
		lhs[0] = 200;  rhs[0] = 300;
		lhs[1] = -200; rhs[1] = 300;
		lhs[2] = 5;    rhs[2] = 200;
		lhs[3] = -5;   rhs[3] = 200;
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.EnsureValiditySlot(1)->set_all_valid();

		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		ExprExecutor::Execute(ctx, batch, prog);

		const int64_t *out = arena.EnsureInt64Slot(2);
		assert(out[0] == 67);
		assert(out[1] == -67);
		assert(out[2] == 3);
		assert(out[3] == -3);
	}

	/* 3. ROUND(DECIMAL, non-constant int) per-row digits and NULL propagation */
	{
		LogicalType dec2 = LogicalType::Decimal(10, 2);
		LogicalType i32 = LogicalType::Integer();
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(reg.MakeNativeBoundFunction(
			NativeKernelId::kRoundDec, "round", {dec2, i32}, dec2));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(2, dec2);
		std::vector<StepOperand> args{MakeStepOperand(0, dec2), MakeStepOperand(1, i32)};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 3;
		int64_t *in = arena.EnsureInt64Slot(0);
		int32_t *dig = arena.EnsureInt32Slot(1);
		in[0] = 1235; dig[0] = 1;  /* 12.35 -> 12.40 */
		in[1] = 1235; dig[1] = 0;  /* 12.35 -> 12.00 */
		in[2] = 1235; dig[2] = 0;  /* NULL digits -> NULL */
		arena.EnsureValiditySlot(0)->set_all_valid();
		EvalValidityMask *dv = arena.EnsureValiditySlot(1);
		dv->set_all_valid();
		dv->set_null(2);

		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		ExprExecutor::Execute(ctx, batch, prog);

		const int64_t *out = arena.EnsureInt64Slot(2);
		const EvalValidityMask *ov = arena.TryValiditySlot(2);
		assert(ov != nullptr && ov->row_is_valid(0) && ov->row_is_valid(1) && ov->row_is_null(2));
		assert(out[0] == 1240);
		assert(out[1] == 1200);

		/* Also verify constant 2nd arg rescales consistently to out_scale. */
		TestEvalBatchArena arena_c;
		arena_c.phys_count = 1;
		arena_c.SetInt64Constant(0, 1235, false);
		arena_c.SetInt32Constant(1, 0, false);
		EvalBatch batch_c{1, false, nullptr, 0, &arena_c};
		ExprExecutor::Execute(ctx, batch_c, prog);
		assert(arena_c.IsConstant(2) && !arena_c.ConstantIsNull(2));
		assert(arena_c.ConstantInt64(2) == 1200);
	}

	/* 4. Cast string->float matches PG strtod (hex floats accepted); string->OID mirrors uint32in_subr */
	{
		ExprProgram prog_hex;
		const uint16_t fid1 = prog_hex.AddFuncBinding(reg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToFloat, "cast", {LogicalType::Varchar()}, LogicalType::Double()));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid1;
		st.out = MakeStepOperand(1, LogicalType::Double());
		std::vector<StepOperand> args1{MakeStepOperand(0, LogicalType::Varchar())};
		prog_hex.AppendStep(st, &args1);
		prog_hex.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog_hex.ResolveBindings();

		EvalCtx ctx{};
		auto eval_str_f64 = [&](const char *s) -> double {
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			arena.SetStringConstant(0, s, static_cast<uint32_t>(std::strlen(s)), false);
			EvalBatch batch{1, false, nullptr, 0, &arena};
			ExprExecutor::Execute(ctx, batch, prog_hex);
			assert(arena.IsConstant(1) && !arena.ConstantIsNull(1));
			return arena.ConstantDouble(1);
		};
		assert(eval_str_f64("0x1p4") == 16.0);
		assert(eval_str_f64("0x1p0") == 1.0);

		ExprProgram prog_oid;
		const uint16_t fid2 = prog_oid.AddFuncBinding(reg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToInt, "cast", {LogicalType::Varchar()}, LogicalType::UInteger()));
		SerializedExprStep st2{};
		st2.kind = StepKind::CALL_SCALAR;
		st2.func_binding_idx = fid2;
		st2.out = MakeStepOperand(1, LogicalType::UInteger());
		std::vector<StepOperand> args2{MakeStepOperand(0, LogicalType::Varchar())};
		prog_oid.AppendStep(st2, &args2);
		prog_oid.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog_oid.ResolveBindings();

		auto eval_str_oid = [&](const char *s) -> uint32_t {
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			arena.SetStringConstant(0, s, static_cast<uint32_t>(std::strlen(s)), false);
			EvalBatch batch{1, false, nullptr, 0, &arena};
			ExprExecutor::Execute(ctx, batch, prog_oid);
			assert(arena.IsConstant(1) && !arena.ConstantIsNull(1));
			return static_cast<uint32_t>(arena.ConstantInt64(1));
		};
		auto expect_oid_err = [&](const char *s, CoreErrorCode expected_code) {
			bool matched = false;
			try
			{
				(void) eval_str_oid(s);
			}
			catch (const CoreEvalError &e)
			{
				matched = (e.code() == expected_code);
			}
			assert(matched);
		};
		assert(eval_str_oid("-1") == 4294967295u);
		assert(eval_str_oid("-2147483648") == 2147483648u);
		assert(eval_str_oid("0x10") == 16u);
		assert(eval_str_oid("010") == 8u);
		assert(eval_str_oid("-0x1") == 4294967295u);
		expect_oid_err("-2147483649", CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		expect_oid_err("4294967296", CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		expect_oid_err("1_0", CoreErrorCode::INVALID_TEXT_REPRESENTATION);
	}

	/* 5. IsTransparentCastSpec & IsGuaranteedNonThrowingExpr tightening */
	{
		LogicalType i64 = LogicalType::Bigint();
		LogicalType i128 = LogicalType::Hugeint();
		LogicalType f64 = LogicalType::Double();
		LogicalType dec10_2 = LogicalType::Decimal(10, 2);
		LogicalType dec22_2 = LogicalType::Decimal(22, 2);
		LogicalType dec38_0 = LogicalType::Decimal(38, 0);
		LogicalType v_c = LogicalType::Varchar(950, kCapByteOrderable | kCapByteHashEq);
		LogicalType v_icu = LogicalType::Varchar(12345, 0);
		auto mk_col = [](LogicalType t) {
			return yaap::BoundColumnRefExpression(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}}, "t", "a", t);
		};
		auto c_i64 = mk_col(i64);
		auto c_i128 = mk_col(i128);
		auto c_f64 = mk_col(f64);
		auto c_dec10 = mk_col(dec10_2);
		auto c_dec22 = mk_col(dec22_2);
		auto c_dec38 = mk_col(dec38_0);
		auto c_bp4 = mk_col(LogicalType::Bpchar(4));
		auto c_vc = mk_col(v_c);
		auto c_vicu = mk_col(v_icu);
		auto c_vplain = mk_col(LogicalType::Varchar());

		assert(!IsTransparentCastSpec(&c_f64, &c_i64, NativeKernelId::kCastIntToFloat));
		assert(!IsTransparentCastSpec(&c_f64, &c_dec10, NativeKernelId::kCastDecToFloat));
		assert(!IsTransparentCastSpec(&c_vplain, &c_bp4, NativeKernelId::kCastBpcharTrim));
		assert(!IsTransparentCastSpec(&c_vicu, &c_vc, NativeKernelId::kCopySlot));
		assert(IsTransparentCastSpec(&c_vc, &c_vc, NativeKernelId::kCopySlot));
		assert(!IsTransparentCastSpec(&c_dec10, &c_i64, NativeKernelId::kCastIntToDec));
		assert(IsTransparentCastSpec(&c_dec22, &c_i64, NativeKernelId::kCastIntToDec));
		assert(!IsTransparentCastSpec(&c_dec38, &c_i128, NativeKernelId::kCastIntToDec));

		KernelBindData narrow_tm = KernelBindData::NumericTypmod(10, 2);
		assert(!IsTransparentCastSpec(&c_dec22, &c_i64, NativeKernelId::kCastIntToDec, narrow_tm));

		BoundFunction bf = reg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToDec, "cast", {i64}, dec22_2, narrow_tm);
		auto cast_expr = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}}, "t", "a", i64),
			dec22_2, std::move(bf), false);
		assert(!IsGuaranteedNonThrowingExpr(cast_expr.get()));
	}

	/* 6. BoundAggregateExpression::Equals/Hash include byte_orderable */
	{
		LogicalType txt = LogicalType::Varchar();
		auto mk_agg = [&](bool byte_ord) {
			auto agg = std::make_unique<yaap::BoundAggregateExpression>(
				"string_agg", BoundAggregateFunction{}, false, txt);
			yaap::AggregateOrderKey ok;
			ok.expr = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}}, "t", "c", txt);
			ok.collation_tag = 100;
			ok.byte_orderable = byte_ord;
			agg->order_by.push_back(std::move(ok));
			return agg;
		};
		auto a1 = mk_agg(true);
		auto a2 = mk_agg(false);
		assert(!a1->Equals(*a2));
		assert(a1->Hash() != a2->Hash());
	}

	/* 7. ExprCompiler preserves CollateExpr collation traits on BoundColumnRefExpression */
	{
		LogicalType v_c = LogicalType::Varchar(950, kCapByteOrderable | kCapByteHashEq);
		LogicalType v_icu = LogicalType::Varchar(12345, 0);
		yaap::ColumnBinding bind{yaap::TableIndex{1}, yaap::ProjectionIndex{0}};
		auto col_ref = std::make_unique<yaap::BoundColumnRefExpression>(bind, "t", "s", v_icu);

		std::vector<ExprInputColumn> inputs;
		ExprInputColumn in{};
		in.has_primary = true;
		in.primary_binding = bind;
		in.chunk_slot = 0;
		in.storage_phys = PhysicalType::STRING;
		in.type = v_c;
		inputs.push_back(in);

		ExprProgram prog;
		ExprCompileResult res{};
		uint16_t next_out = 1;
		assert(CompileExpr(col_ref.get(), prog, next_out, inputs, nullptr, res, false));
		assert(res.type.collation_tag == 12345);
		assert(res.type.capabilities == 0);
	}

	/* 8. Outer-join not_null columns must NOT be folded for IS NULL / IS NOT NULL */
	{
		auto left_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 1u, "l");
		auto right_get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{2}, 2u, "r");
		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_LEFT);
		join->children.push_back(std::move(left_get));
		join->children.push_back(std::move(right_get));

		auto filter = std::make_unique<yaap::LogicalFilter>();
		filter->children.push_back(std::move(join));

		auto r_col = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
			"r", "id", LogicalType::Integer());
		r_col->not_null = true;
		BoundFunction is_null_bf = reg.MakeNativeBoundFunction(
			NativeKernelId::kIsNull, "is_null", {LogicalType::Integer()}, LogicalType::Boolean());
		auto is_null = std::make_unique<yaap::BoundFunctionExpression>(
			"is_null", std::move(is_null_bf), LogicalType::Boolean());
		is_null->children.push_back(std::move(r_col));
		filter->expressions.push_back(std::move(is_null));

		yaap::FoldConstantNullExpressionsInPlan(filter.get());
		assert(filter->expressions.size() == 1);
		assert(filter->expressions[0]->type == yaap::ExpressionType::BOUND_FUNCTION);
	}
}

void
TestCastReinterpretDecimalSpecialPropagation()
{
	auto &freg = FunctionRegistry::Instance();

	/* Verify CastReinterpretFn propagates DecimalMayHaveSpecial across both
	 * INT64 and INT128 DECIMAL banks even when output slot previously had
	 * dec_may_have_special == false (e.g., reused scratch slot across batches). */
	auto run_bank_check = [&](const LogicalType &src_t, const LogicalType &dst_t, bool wide) {
		uint32_t special_flag = 1;
		decimal_special::Attach(&special_flag);
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		if (wide)
		{
			NumericWideInt *src = arena.EnsureInt128Slot(0);
			src[0] = WideIntFromInt64(125);
			src[1] = kDecimalInfinity;
			src[2] = kDecimalNaN;
			/* Pre-seed output slot with dec_may_have_special = false. */
			(void) arena.EnsureInt128Slot(1);
			arena.SetDecimalMayHaveSpecial(1, false);
		}
		else
		{
			int64_t *src = arena.EnsureInt64Slot(0);
			src[0] = 125;
			src[1] = kDecimal64Infinity;
			src[2] = kDecimal64NaN;
			(void) arena.EnsureInt64Slot(1);
			arena.SetDecimalMayHaveSpecial(1, false);
		}
		arena.EnsureValiditySlot(0)->set_all_valid();
		arena.SetDecimalMayHaveSpecial(0, true);

		ExprProgram p;
		const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastReinterpret, "cast", {src_t}, dst_t, KernelBindData::None()));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.out = MakeStepOperand(1, dst_t);
		std::vector<StepOperand> args{MakeStepOperand(0, src_t)};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		p.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, p);
		assert(arena.DecimalMayHaveSpecial(1));
		if (wide)
		{
			const NumericWideInt *out = arena.TryInt128Slot(1);
			assert(out[0] == WideIntFromInt64(125));
			assert(out[1] == kDecimalInfinity);
			assert(out[2] == kDecimalNaN);
		}
		else
		{
			const int64_t *out = arena.TryInt64Slot(1);
			assert(out[0] == 125);
			assert(out[1] == kDecimal64Infinity);
			assert(out[2] == kDecimal64NaN);
		}

		/* Now run a finite batch and verify the bit clears back to false. */
		arena.SetDecimalMayHaveSpecial(0, false);
		ExprExecutor::Execute(ctx, batch, p);
		assert(!arena.DecimalMayHaveSpecial(1));
		decimal_special::Detach();
	};

	run_bank_check(LogicalType::Decimal(12, 2), LogicalType::Decimal(18, 2), false);
	run_bank_check(LogicalType::Decimal(24, 2), LogicalType::Decimal(38, 2), true);
}

