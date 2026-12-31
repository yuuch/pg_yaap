#include "release_qual_core_compiler_unit_common.hpp"

void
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
		yaap::FoldConstantNullExpr(cmp, /*in_filter_truth_context=*/true);
		assert(cmp != nullptr && cmp->type == yaap::ExpressionType::BOUND_FUNCTION);
		const auto *cmp_fn = static_cast<const yaap::BoundFunctionExpression *>(cmp.get());
		assert(cmp_fn->children.size() == 2);
		assert(cmp_fn->children[1]->type == yaap::ExpressionType::BOUND_CASE);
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

void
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

void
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

void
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

void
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

void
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

void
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

