#include "release_qual_core_compiler_unit_common.hpp"

void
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

		/* HostRuntimeBridge::HostFuncValidatesConstArgsOnNull preservation vs NULL-only folding */
		struct MockProsupportBridge final : yaap::core::HostRuntimeBridge {
			std::unique_ptr<yaap::core::HostScalarFunction> RebindScalarFunction(
				const uint8_t *, uint32_t, const yaap::core::FunctionSignature &,
				const yaap::core::FunctionProperties &, void *) const override { return nullptr; }
			bool HostFuncValidatesConstArgsOnNull(
				const uint8_t *payload, uint32_t len) const noexcept override
			{
				return payload != nullptr && len > 0 && payload[0] != 0;
			}
		};
		const MockProsupportBridge mock_bridge;
		const yaap::core::HostRuntimeBridge *prev_bridge = yaap::core::GetHostRuntimeBridge();
		yaap::core::RegisterHostRuntimeBridge(&mock_bridge);
		struct BridgeRestore {
			const yaap::core::HostRuntimeBridge *prev;
			~BridgeRestore() { yaap::core::RegisterHostRuntimeBridge(prev); }
		} restore_bridge{prev_bridge};

		BoundFunction support_fn;
		support_fn.provider = FunctionProviderKind::HOST_ADAPTER;
		support_fn.host_payload = {1};
		support_fn.signature.name = "interval_scale";
		support_fn.signature.arg_types = {LogicalType::Varchar(), LogicalType::Integer()};
		support_fn.signature.return_type = LogicalType::Varchar();
		support_fn.properties.deterministic = true;
		support_fn.properties.default_null_behavior = true;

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

void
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

void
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

void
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

void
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

	/* 1. runtime-derived NULL (from CASE WHEN col = 1 THEN NULL ELSE NULL) must NOT
	 *    strict-NULL-fold away a throwing sibling argument, while a literal/folded NULL
	 *    strict comparison (such as NULLIF(NULL, throwing_rhs)) folds to NULL cleanly
	 *    (matching PostgreSQL 15-19 and DuckDB). */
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
		/* Calling FoldConstantNullExpr a second time must still preserve throwing_lhs. */
		yaap::FoldConstantNullExpr(e, /*in_filter_truth_context=*/false);
		assert(e != nullptr && e->type == yaap::ExpressionType::BOUND_FUNCTION);
		const auto *kept_fn = static_cast<const yaap::BoundFunctionExpression *>(e.get());
		assert(kept_fn->children.size() == 2);
		assert(kept_fn->children[1]->type == yaap::ExpressionType::BOUND_CASE);

		/* NULLIF(NULL, throwing_rhs) expands to CASE WHEN NULL = throwing_rhs THEN NULL ELSE NULL END;
		 * strict equality folds NULL = throwing_rhs -> NULL, and CASE collapses to NULL. */
		BoundFunction nullif_eq_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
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
		auto nullif_case = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Integer());
		nullif_case->case_checks.push_back(yaap::CaseCheck{
			std::move(nullif_eq),
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
		nullif_case->else_expr =
			std::make_unique<yaap::BoundConstantExpression>(Value::Null(LogicalType::Integer()));
		std::unique_ptr<yaap::Expression> ne_expr = std::move(nullif_case);
		yaap::FoldConstantNullExpr(ne_expr, /*in_filter_truth_context=*/false);
		assert(ne_expr != nullptr && ne_expr->type == yaap::ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const yaap::BoundConstantExpression *>(ne_expr.get())->IsNull());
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

