#include "release_qual_core_compiler_unit_common.hpp"
#include "common/dsa_allocation.hpp"
#include "common/exec_host_ops.hpp"

void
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

		/* (c) TopN HASH_AGG_PREFIX + scan pushdown ALLOWED on single-table SUM(SMALLINT) -> BIGINT
		 *     (cannot overflow INT64 on a single PostgreSQL table), and HashJoin runtime filter
		 *     ALLOWED across throwing probe filter (DuckDB != PG, AGENTS.md Invariant #8) unless
		 *     enable_join_runtime_filters is disabled. */
		{
			auto i16_scan = std::make_unique<yaap::LogicalGet>(
				yaap::TableIndex{1}, 12101u, "i16_topn_src");
			i16_scan->SetBaseCardinality(100000);
			i16_scan->estimated_cardinality = 100000;
			i16_scan->output_names = {"g0", "v_i16"};
			i16_scan->output_types = {
				yaap::ColumnTypeInfo{LogicalType::Integer()},
				yaap::ColumnTypeInfo{LogicalType::Smallint()}};
			i16_scan->projected_columns = {yaap::ProjectionIndex{0}, yaap::ProjectionIndex{1}};

			const auto sum_i16_fn = AggregateRegistry::Instance().Resolve(
				"sum", {LogicalType::Smallint()}, false, LogicalType::Bigint());
			auto sum_i16_expr = std::make_unique<yaap::BoundAggregateExpression>(
				"sum", sum_i16_fn, false, LogicalType::Bigint());
			sum_i16_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
				"i16_topn_src", "v_i16", LogicalType::Smallint()));

			auto agg_i16 = std::make_unique<yaap::LogicalAggregate>(
				yaap::TableIndex{2}, yaap::TableIndex{3});
			agg_i16->estimated_cardinality = 5000;
			agg_i16->group_names = {"g0"};
			agg_i16->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
				"i16_topn_src", "g0", LogicalType::Integer()));
			agg_i16->aggregate_names = {"s"};
			agg_i16->expressions.push_back(std::move(sum_i16_expr));
			agg_i16->children.push_back(std::move(i16_scan));

			auto ord_i16 = std::make_unique<yaap::LogicalOrder>();
			ord_i16->estimated_cardinality = 5000;
			ord_i16->orders.push_back(yaap::OrderByNode{
				std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
					"grp", "g0", LogicalType::Integer()),
				true, false});
			ord_i16->children.push_back(std::move(agg_i16));

			auto lim_i16 = std::make_unique<yaap::LogicalLimit>();
			lim_i16->estimated_cardinality = 5;
			lim_i16->limit_count = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(5, "5"));
			lim_i16->children.push_back(std::move(ord_i16));

			yaap::PhysicalPlanner pp;
			auto phys_i16 = pp.CreatePlan(std::move(lim_i16), nullptr);
			assert(phys_i16 && phys_i16.root->type == yaap::PhysicalOperatorType::TOP_N);
			const auto *topn_i16 = static_cast<const yaap::PhysicalTopN *>(phys_i16.root.get());
			assert(topn_i16->dynamic_filter.kind == yaap::PhysicalTopNDynamicFilterKind::HASH_AGG_PREFIX);
			assert(topn_i16->dynamic_filter.has_scan_pushdown);

			auto build_hj_with_throwing_probe = [&]() {
				auto probe_g = make_get(1, "hj_probe", 2, 100000);
				auto probe_flt = std::make_unique<yaap::LogicalFilter>();
				probe_flt->estimated_cardinality = 50000;
				probe_flt->expressions.push_back(make_checked_div_filter(1, 1));
				probe_flt->children.push_back(std::move(probe_g));

				auto build_g = make_get(2, "hj_build", 1, 16);
				auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
				ij->estimated_cardinality = 16;
				ij->conditions.push_back(make_native_eq(1, 0, 2, 0));
				ij->children.push_back(std::move(probe_flt));
				ij->children.push_back(std::move(build_g));
				return ij;
			};

			auto phys_rf_on = pp.CreatePlan(
				build_hj_with_throwing_probe(), nullptr, {}, /*verify_plan=*/true, /*enable_join_runtime_filters=*/true);
			assert(phys_rf_on && phys_rf_on.root->type == yaap::PhysicalOperatorType::HASH_JOIN);
			const auto *hj_on = static_cast<const yaap::PhysicalHashJoin *>(phys_rf_on.root.get());
			assert(hj_on->runtime_filters.size() == 1);

			auto phys_rf_off = pp.CreatePlan(
				build_hj_with_throwing_probe(), nullptr, {}, /*verify_plan=*/true, /*enable_join_runtime_filters=*/false);
			assert(phys_rf_off && phys_rf_off.root->type == yaap::PhysicalOperatorType::HASH_JOIN);
			const auto *hj_off = static_cast<const yaap::PhysicalHashJoin *>(phys_rf_off.root.get());
			assert(hj_off->runtime_filters.empty());

			/* Also verify that a 1-row outer HASH_JOIN build pipeline does NOT serialize or
			 * gate an independent inner HASH_JOIN build pipeline inside the probe subtree. */
			auto p_outer = make_get(10, "p_base", 1, 10000);
			auto b_inner = make_get(11, "b_inner", 1, 64);
			auto ij_inner = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			ij_inner->estimated_cardinality = 1000;
			ij_inner->conditions.push_back(make_native_eq(10, 0, 11, 0));
			ij_inner->children.push_back(std::move(p_outer));
			ij_inner->children.push_back(std::move(b_inner));

			auto b_outer_one = make_get(12, "b_singleton", 1, 1);
			auto ij_outer = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			ij_outer->estimated_cardinality = 16;
			ij_outer->conditions.push_back(make_native_eq(10, 0, 12, 0));
			ij_outer->children.push_back(std::move(ij_inner));
			ij_outer->children.push_back(std::move(b_outer_one));

			pg_yaap::OptimizerPlanBundle hj_chain_bundle;
			hj_chain_bundle.physical_plan = pp.CreatePlan(
				std::move(ij_outer), nullptr, {}, /*verify_plan=*/true);
			assert(hj_chain_bundle.physical_plan);
			std::vector<RuntimeParamSpec> pspecs;
			auto frozen_chain = pg_yaap::CompileOptimizerPlan(hj_chain_bundle, nullptr, pspecs);
			assert(!frozen_chain.empty());
			const void *chain_base = frozen_chain.data();
			const uint32_t chain_bytes = frozen_chain.size();
			const auto *chain_hdr = frozen_chain.Header<pg_yaap::pipeline::CompiledPlanHeader>();
			const auto chain_pipes = chain_hdr->pipelines.ResolveSpan(chain_base, chain_bytes);
			const auto chain_stages = chain_hdr->stages.ResolveSpan(chain_base, chain_bytes);
			int32_t inner_build_pid = -1;
			int32_t outer_build_pid = -1;
			for (const auto &ps : chain_pipes)
			{
				const auto &src = chain_stages[ps.stage_offset];
				const auto &snk = chain_stages[ps.stage_offset + ps.stage_count - 1u];
				if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				    snk.kind == pg_yaap::pipeline::OpKind::HASH_JOIN)
				{
					if (src.body.seq_scan.relid == 12011u)
						inner_build_pid = ps.pipeline_id;
					else if (src.body.seq_scan.relid == 12012u)
						outer_build_pid = ps.pipeline_id;
				}
			}
			assert(inner_build_pid >= 0 && outer_build_pid >= 0 && inner_build_pid != outer_build_pid);
			const auto &inner_ps = chain_pipes[static_cast<uint32_t>(inner_build_pid)];
			assert(inner_ps.depends_on.count == 0);
			assert(inner_ps.gate_channels.count == 0);

			/* Same contract for CROSS_PRODUCT: independent inner HASH_JOIN build pipeline
			 * inside the probe subtree must not be serialized or gated behind the outer
			 * cross product build pipeline, while the probe pipeline itself remains gated. */
			auto cp_probe_base = make_get(20, "cp_p_base", 1, 10000);
			auto cp_inner_build = make_get(21, "cp_b_inner", 1, 64);
			auto cp_inner_hj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			cp_inner_hj->estimated_cardinality = 1000;
			cp_inner_hj->conditions.push_back(make_native_eq(20, 0, 21, 0));
			cp_inner_hj->children.push_back(std::move(cp_probe_base));
			cp_inner_hj->children.push_back(std::move(cp_inner_build));

			auto cp_outer_build = make_get(22, "cp_b_outer", 1, 1);
			auto cp_outer = std::make_unique<yaap::LogicalCrossProduct>();
			cp_outer->estimated_cardinality = 1000;
			cp_outer->children.push_back(std::move(cp_inner_hj));
			cp_outer->children.push_back(std::move(cp_outer_build));

			pg_yaap::OptimizerPlanBundle cp_chain_bundle;
			cp_chain_bundle.physical_plan = pp.CreatePlan(
				std::move(cp_outer), nullptr, {}, /*verify_plan=*/true);
			assert(cp_chain_bundle.physical_plan);
			auto frozen_cp = pg_yaap::CompileOptimizerPlan(cp_chain_bundle, nullptr, pspecs);
			assert(!frozen_cp.empty());
			const void *cp_base = frozen_cp.data();
			const uint32_t cp_bytes = frozen_cp.size();
			const auto *cp_hdr = frozen_cp.Header<pg_yaap::pipeline::CompiledPlanHeader>();
			const auto cp_pipes = cp_hdr->pipelines.ResolveSpan(cp_base, cp_bytes);
			const auto cp_stages = cp_hdr->stages.ResolveSpan(cp_base, cp_bytes);
			int32_t cp_inner_build_pid = -1;
			int32_t cp_outer_build_pid = -1;
			int32_t cp_probe_pid = -1;
			for (const auto &ps : cp_pipes)
			{
				const auto &src = cp_stages[ps.stage_offset];
				const auto &snk = cp_stages[ps.stage_offset + ps.stage_count - 1u];
				if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				    snk.kind == pg_yaap::pipeline::OpKind::HASH_JOIN &&
				    src.body.seq_scan.relid == 12021u)
				{
					cp_inner_build_pid = ps.pipeline_id;
				}
				else if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				         snk.kind == pg_yaap::pipeline::OpKind::CROSS_PRODUCT &&
				         src.body.seq_scan.relid == 12022u)
				{
					cp_outer_build_pid = ps.pipeline_id;
				}
				else if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				         src.body.seq_scan.relid == 12020u)
				{
					cp_probe_pid = ps.pipeline_id;
				}
			}
			assert(cp_inner_build_pid >= 0 && cp_outer_build_pid >= 0 && cp_probe_pid >= 0);
			const auto &cp_inner_ps = cp_pipes[static_cast<uint32_t>(cp_inner_build_pid)];
			assert(cp_inner_ps.depends_on.count == 0);
			assert(cp_inner_ps.gate_channels.count == 0);
			const auto &cp_probe_ps = cp_pipes[static_cast<uint32_t>(cp_probe_pid)];
			assert(cp_probe_ps.gate_channels.count >= 1);

			/* By contrast, a correlated CASE/COALESCE branch-guard CROSS_PRODUCT
			 * (DELIM_SCAN gate build side, IsPhysicalDelimGateSubtree) must still
			 * gate every non-dependent pipeline inside the probe subtree so a
			 * false branch guard short-circuits across inner pipeline breakers. */
			auto gate_outer = make_get(29, "gate_outer", 1, 32);
			auto gate_probe_base = make_get(30, "gate_p_base", 1, 10000);
			auto gate_inner_build = make_get(31, "gate_b_inner", 1, 64);
			auto gate_inner_hj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			gate_inner_hj->estimated_cardinality = 1000;
			gate_inner_hj->conditions.push_back(make_native_eq(30, 0, 31, 0));
			gate_inner_hj->children.push_back(std::move(gate_probe_base));
			gate_inner_hj->children.push_back(std::move(gate_inner_build));

			auto delim_gate = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{32});
			delim_gate->output_names = {"c0"};
			delim_gate->output_types = {LogicalType::Integer()};
			delim_gate->correlated_columns = {
				yaap::ColumnBinding{yaap::TableIndex{32}, yaap::ProjectionIndex{0}}};
			delim_gate->outer_bindings = {
				yaap::ColumnBinding{yaap::TableIndex{29}, yaap::ProjectionIndex{0}}};
			delim_gate->estimated_cardinality = 1;
			auto gate_lim = std::make_unique<yaap::LogicalLimit>();
			gate_lim->estimated_cardinality = 1;
			gate_lim->limit_count =
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1"));
			gate_lim->children.push_back(std::move(delim_gate));

			auto gate_cp = std::make_unique<yaap::LogicalCrossProduct>();
			gate_cp->estimated_cardinality = 1000;
			gate_cp->children.push_back(std::move(gate_inner_hj));
			gate_cp->children.push_back(std::move(gate_lim));

			auto delim_lj = std::make_unique<yaap::LogicalComparisonJoin>(
				yaap::JOIN_LEFT, yaap::CorrelationMode::DELIM);
			delim_lj->has_branch_guard = true;
			delim_lj->null_keys_match = true;
			delim_lj->estimated_cardinality = 32;
			delim_lj->correlated_columns = {
				yaap::ColumnBinding{yaap::TableIndex{29}, yaap::ProjectionIndex{0}}};
			delim_lj->conditions.push_back(make_native_eq(29, 0, 32, 0));
			delim_lj->children.push_back(std::move(gate_outer));
			delim_lj->children.push_back(std::move(gate_cp));

			pg_yaap::OptimizerPlanBundle gate_bundle;
			gate_bundle.physical_plan = pp.CreatePlan(
				std::move(delim_lj), nullptr, {}, /*verify_plan=*/true);
			assert(gate_bundle.physical_plan);
			auto frozen_gate = pg_yaap::CompileOptimizerPlan(gate_bundle, nullptr, pspecs);
			assert(!frozen_gate.empty());
			const void *g_base = frozen_gate.data();
			const uint32_t g_bytes = frozen_gate.size();
			const auto *g_hdr = frozen_gate.Header<pg_yaap::pipeline::CompiledPlanHeader>();
			const auto g_pipes = g_hdr->pipelines.ResolveSpan(g_base, g_bytes);
			const auto g_stages = g_hdr->stages.ResolveSpan(g_base, g_bytes);
			int32_t g_inner_build_pid = -1;
			int32_t g_outer_build_pid = -1;
			uint32_t g_cp_ch_id = pg_yaap::pipeline::kInvalidRuntimeId;
			for (const auto &ps : g_pipes)
			{
				const auto &src = g_stages[ps.stage_offset];
				const auto &snk = g_stages[ps.stage_offset + ps.stage_count - 1u];
				if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				    snk.kind == pg_yaap::pipeline::OpKind::HASH_JOIN &&
				    src.body.seq_scan.relid == 12031u)
				{
					g_inner_build_pid = ps.pipeline_id;
				}
				else if (src.kind == pg_yaap::pipeline::OpKind::DELIM_SCAN &&
				         snk.kind == pg_yaap::pipeline::OpKind::CROSS_PRODUCT)
				{
					g_outer_build_pid = ps.pipeline_id;
					g_cp_ch_id = snk.shared_channel_id;
				}
			}
			assert(g_inner_build_pid >= 0 && g_outer_build_pid >= 0 &&
			       g_cp_ch_id != pg_yaap::pipeline::kInvalidRuntimeId);
			const auto &g_inner_ps = g_pipes[static_cast<uint32_t>(g_inner_build_pid)];
			const auto g_inner_deps = g_inner_ps.depends_on.ResolveSpan(g_base, g_bytes);
			const auto g_inner_gates = g_inner_ps.gate_channels.ResolveSpan(g_base, g_bytes);
			assert(std::find(g_inner_deps.begin(), g_inner_deps.end(),
			                 static_cast<uint32_t>(g_outer_build_pid)) != g_inner_deps.end());
			assert(std::find(g_inner_gates.begin(), g_inner_gates.end(),
			                 g_cp_ch_id) != g_inner_gates.end());

			/* A bare PhysicalDelimScan leaf without an enclosing FILTER or LIMIT is NOT
			 * a branch-guard gate (IsPhysicalDelimGateSubtree == false), so it must not
			 * serialize or gate independent inner HASH_JOIN build pipelines behind the
			 * CROSS_PRODUCT build pipeline. */
			auto bare_ds_check = std::make_unique<yaap::PhysicalDelimScan>(yaap::TableIndex{90}, 1);
			assert(!yaap::IsPhysicalDelimGateSubtree(bare_ds_check.get()));
			auto flt_ds_check = std::make_unique<yaap::PhysicalFilter>(
				std::vector<yaap::Expression *>{}, 1);
			flt_ds_check->children.push_back(std::move(bare_ds_check));
			assert(yaap::IsPhysicalDelimGateSubtree(flt_ds_check.get()));

			auto bare_outer = make_get(39, "bare_outer", 1, 1);
			auto bare_probe_base = make_get(40, "bare_p_base", 1, 10000);
			auto bare_inner_build = make_get(41, "bare_b_inner", 1, 64);
			auto bare_inner_hj = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
			bare_inner_hj->estimated_cardinality = 1000;
			bare_inner_hj->conditions.push_back(make_native_eq(40, 0, 41, 0));
			bare_inner_hj->children.push_back(std::move(bare_probe_base));
			bare_inner_hj->children.push_back(std::move(bare_inner_build));

			auto bare_delim = std::make_unique<yaap::LogicalDelimGet>(yaap::TableIndex{42});
			bare_delim->output_names = {"c0"};
			bare_delim->output_types = {LogicalType::Integer()};
			bare_delim->correlated_columns = {
				yaap::ColumnBinding{yaap::TableIndex{42}, yaap::ProjectionIndex{0}}};
			bare_delim->outer_bindings = {
				yaap::ColumnBinding{yaap::TableIndex{39}, yaap::ProjectionIndex{0}}};
			bare_delim->estimated_cardinality = 1;

			auto bare_cp = std::make_unique<yaap::LogicalCrossProduct>();
			bare_cp->estimated_cardinality = 1000;
			bare_cp->children.push_back(std::move(bare_inner_hj));
			bare_cp->children.push_back(std::move(bare_delim));

			auto bare_delim_lj = std::make_unique<yaap::LogicalComparisonJoin>(
				yaap::JOIN_LEFT, yaap::CorrelationMode::DELIM);
			bare_delim_lj->null_keys_match = true;
			bare_delim_lj->estimated_cardinality = 1;
			bare_delim_lj->correlated_columns = {
				yaap::ColumnBinding{yaap::TableIndex{39}, yaap::ProjectionIndex{0}}};
			bare_delim_lj->conditions.push_back(make_native_eq(39, 0, 42, 0));
			bare_delim_lj->children.push_back(std::move(bare_outer));
			bare_delim_lj->children.push_back(std::move(bare_cp));

			pg_yaap::OptimizerPlanBundle bare_bundle;
			bare_bundle.physical_plan = pp.CreatePlan(
				std::move(bare_delim_lj), nullptr, {}, /*verify_plan=*/true);
			assert(bare_bundle.physical_plan);
			auto frozen_bare = pg_yaap::CompileOptimizerPlan(bare_bundle, nullptr, pspecs);
			assert(!frozen_bare.empty());
			const void *b_base = frozen_bare.data();
			const uint32_t b_bytes = frozen_bare.size();
			const auto *b_hdr = frozen_bare.Header<pg_yaap::pipeline::CompiledPlanHeader>();
			const auto b_pipes = b_hdr->pipelines.ResolveSpan(b_base, b_bytes);
			const auto b_stages = b_hdr->stages.ResolveSpan(b_base, b_bytes);
			int32_t b_inner_build_pid = -1;
			int32_t b_outer_build_pid = -1;
			int32_t b_probe_pid = -1;
			uint32_t b_cp_ch_id = pg_yaap::pipeline::kInvalidRuntimeId;
			for (const auto &ps : b_pipes)
			{
				const auto &src = b_stages[ps.stage_offset];
				const auto &snk = b_stages[ps.stage_offset + ps.stage_count - 1u];
				if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				    snk.kind == pg_yaap::pipeline::OpKind::HASH_JOIN &&
				    src.body.seq_scan.relid == 12041u)
				{
					b_inner_build_pid = ps.pipeline_id;
				}
				else if (src.kind == pg_yaap::pipeline::OpKind::DELIM_SCAN &&
				         snk.kind == pg_yaap::pipeline::OpKind::CROSS_PRODUCT)
				{
					b_outer_build_pid = ps.pipeline_id;
					b_cp_ch_id = snk.shared_channel_id;
				}
				else if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				         src.body.seq_scan.relid == 12040u)
				{
					b_probe_pid = ps.pipeline_id;
				}
			}
			assert(b_inner_build_pid >= 0 && b_outer_build_pid >= 0 && b_probe_pid >= 0 &&
			       b_cp_ch_id != pg_yaap::pipeline::kInvalidRuntimeId);
			const auto &b_inner_ps = b_pipes[static_cast<uint32_t>(b_inner_build_pid)];
			const auto b_inner_deps = b_inner_ps.depends_on.ResolveSpan(b_base, b_bytes);
			const auto b_inner_gates = b_inner_ps.gate_channels.ResolveSpan(b_base, b_bytes);
			assert(std::find(b_inner_deps.begin(), b_inner_deps.end(),
			                 static_cast<uint32_t>(b_outer_build_pid)) == b_inner_deps.end());
			assert(std::find(b_inner_gates.begin(), b_inner_gates.end(),
			                 b_cp_ch_id) == b_inner_gates.end());
			const auto &b_probe_ps = b_pipes[static_cast<uint32_t>(b_probe_pid)];
			const auto b_probe_gates = b_probe_ps.gate_channels.ResolveSpan(b_base, b_bytes);
			assert(std::find(b_probe_gates.begin(), b_probe_gates.end(),
			                 b_cp_ch_id) != b_probe_gates.end());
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

	/* 8. EagerAggregation skips selective INNER JOIN when FK n_distinct is PG-sample-saturated
	 *    (TPC-H Q10 shape: filtered orders[573K/15M] INNER JOIN lineitem[15.2M], n_distinct=392K),
	 *    while still pushing below unfiltered INNER JOIN (TPC-DS Q23 shape) and LEFT JOIN (Q13). */
	{
		struct Q10EagerStats final : yaap::StatsProvider {
			bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
			{
				const bool is_lineitem = (get.table_name == "lineitem_q10");
				const size_t card = is_lineitem ? 60000000ULL : 15000000ULL;
				out.cardinality = card;
				for (size_t i = 0; i < get.output_names.size(); ++i)
				{
					yaap::ColumnStats cs{};
					cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
					cs.base_cardinality = card;
					cs.base_table_index = get.table_index.index;
					cs.SetHasCatalogStats();
					const size_t ndv = is_lineitem ? 392722ULL : 15000000ULL;
					cs.distinct.distinct_count = ndv;
					cs.base_distinct_count = ndv;
					cs.filtered_distinct_count = ndv;
					cs.stats_sample_rows = 30000ULL;
					cs.table_name = get.table_name;
					cs.column_name = get.output_names[i];
					out.column_stats[i] = cs;
				}
				return true;
			}
			double EstimateComparisonSelectivity(
				const yaap::ColumnStats &col,
				const yaap::BoundConstantExpression *,
				const std::string &) const override
			{
				return (col.table_name == "orders_q10") ? 0.038 : 0.25;
			}
			double EstimateCombinedSelectivity(
				const yaap::ColumnStats &, const std::vector<yaap::ColumnFilterConstraint> &) const override
			{
				return -1.0;
			}
		};

		auto orders = make_get(1, "orders_q10", 2, 15000000);
		orders->filters.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
				"orders_q10", "c1", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(1, "1"))));
		auto lineitem = make_get(2, "lineitem_q10", 2, 60000000);
		lineitem->filters.push_back(yaap::MakeBoundComparison(
			"=",
			std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
				"lineitem_q10", "c1", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(2, "2"))));

		auto ij = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		ij->conditions.push_back(make_native_eq(1, 0, 2, 0));
		ij->children.push_back(std::move(orders));
		ij->children.push_back(std::move(lineitem));

		const auto sum_i64 = AggregateRegistry::Instance().Resolve(
			"sum", {LogicalType::Integer()}, false, LogicalType::Bigint());
		auto sum_expr = std::make_unique<yaap::BoundAggregateExpression>(
			"sum", sum_i64, false, LogicalType::Bigint());
		sum_expr->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
			"lineitem_q10", "c1", LogicalType::Integer()));

		auto agg = std::make_unique<yaap::LogicalAggregate>(yaap::TableIndex{3}, yaap::TableIndex{4});
		agg->group_names = {"g"};
		agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
			"orders_q10", "c1", LogicalType::Integer()));
		agg->aggregate_names = {"s"};
		agg->expressions.push_back(std::move(sum_expr));
		agg->children.push_back(std::move(ij));

		Q10EagerStats q10_stats;
		yaap::EagerAggregation ea(&q10_stats);
		auto out = ea.Optimize(std::move(agg));
		assert(out != nullptr && out->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
		assert(out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(out->children[0]->children[1]->type == yaap::LogicalOperatorType::LOGICAL_GET);

		/* Positive cases: unfiltered INNER JOIN (TPC-DS Q23: customer[500K] JOIN store_sales[28.8M],
		 * ss_customer_sk n_distinct=122K > 30K) and LEFT JOIN (TPC-H Q13: customer[1.5M] LEFT JOIN
		 * orders[15M], o_custkey n_distinct=859K > 30K) still push down eager aggregation. */
		auto run_positive_case = [&](int join_type,
									 size_t dim_card,
									 size_t fact_card,
									 size_t fact_ndv,
									 bool direct_key_filter,
									 double key_filter_sel) {
			struct PosStats final : yaap::StatsProvider {
				size_t dim_card;
				size_t fact_card;
				size_t fact_ndv;
				double key_filter_sel;
				PosStats(size_t dc, size_t fc, size_t fn, double kfs)
					: dim_card(dc), fact_card(fc), fact_ndv(fn), key_filter_sel(kfs) {}
				bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
				{
					const bool is_fact = (get.table_name == "fact_pos");
					const size_t card = is_fact ? fact_card : dim_card;
					const size_t ndv = is_fact ? fact_ndv : dim_card;
					out.cardinality = card;
					for (size_t i = 0; i < get.output_names.size(); ++i)
					{
						yaap::ColumnStats cs{};
						cs.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
						cs.base_cardinality = card;
						cs.base_table_index = get.table_index.index;
						cs.SetHasCatalogStats();
						cs.distinct.distinct_count = ndv;
						cs.base_distinct_count = ndv;
						cs.filtered_distinct_count = ndv;
						cs.stats_sample_rows = 30000ULL;
						cs.table_name = get.table_name;
						cs.column_name = get.output_names[i];
						out.column_stats[i] = cs;
					}
					return true;
				}
				double EstimateComparisonSelectivity(
					const yaap::ColumnStats &,
					const yaap::BoundConstantExpression *,
					const std::string &) const override
				{
					return key_filter_sel;
				}
				double EstimateCombinedSelectivity(
					const yaap::ColumnStats &,
					const std::vector<yaap::ColumnFilterConstraint> &) const override
				{
					return key_filter_sel;
				}
			};
			auto dim = make_get(1, "dim_pos", 2, dim_card);
			auto fact = make_get(2, "fact_pos", 2, fact_card);
			if (direct_key_filter)
			{
				fact->filters.push_back(yaap::MakeBoundComparison(
					"<",
					std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{0}},
						"fact_pos", "c0", LogicalType::Integer()),
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(500, "500"))));
			}
			auto j = std::make_unique<yaap::LogicalComparisonJoin>(join_type);
			j->conditions.push_back(make_native_eq(1, 0, 2, 0));
			j->children.push_back(std::move(dim));
			j->children.push_back(std::move(fact));

			auto se = std::make_unique<yaap::BoundAggregateExpression>(
				"sum", sum_i64, false, LogicalType::Bigint());
			se->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{2}, yaap::ProjectionIndex{1}},
				"fact_pos", "c1", LogicalType::Integer()));
			auto a = std::make_unique<yaap::LogicalAggregate>(yaap::TableIndex{3}, yaap::TableIndex{4});
			a->group_names = {"g"};
			a->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{1}},
				"dim_pos", "c1", LogicalType::Integer()));
			a->aggregate_names = {"s"};
			a->expressions.push_back(std::move(se));
			a->children.push_back(std::move(j));

			PosStats ps(dim_card, fact_card, fact_ndv, key_filter_sel);
			yaap::EagerAggregation ea_pos(&ps);
			auto res = ea_pos.Optimize(std::move(a));
			assert(res != nullptr && res->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
			assert(res->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
			assert(res->children[0]->children[1]->type ==
				   yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY);
		};

		/* Q23 unfiltered INNER JOIN shape */
		run_positive_case(yaap::JOIN_INNER, 500000ULL, 28800000ULL, 122103ULL, false, 1.0);
		/* Q13 LEFT JOIN shape */
		run_positive_case(yaap::JOIN_LEFT, 1500000ULL, 15000000ULL, 859459ULL, false, 1.0);
		/* Direct range filter on agg_join_col scales FK-NDV saturation domain */
		run_positive_case(yaap::JOIN_INNER, 15000000ULL, 60000000ULL, 392722ULL, true, 0.002);
	}
}

void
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

		BoundSubqueryExpression live_subq(SubqueryKind::EXISTS);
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

		BoundSubqueryExpression detached_subq(SubqueryKind::ANY);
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
			 * expr[1] unreferenced throwing 1 / a_t.k (also elided under Invariant #8). */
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

		/* Under Invariant #8, the completely unreferenced LogicalProjection is elided outright. */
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

void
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

	/* 7. (#360) SingleJoinPlacement pushes an uncorrelated JOIN_SINGLE + non-volatile
	 *    single-only filter (`dim.c0 IS NULL`, non_single.empty()) below an INNER JOIN
	 *    onto the smaller estimated-cardinality arm, while rejecting volatile filters. */
	{
		auto make_case = [&](bool volatile_filter) {
			auto left_t = make_int_get(60, "big_left", 2047, 1);
			auto right_t = make_int_get(61, "small_right", 240, 1);
			auto inner_join = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
			inner_join->estimated_cardinality = 98256;
			inner_join->conditions.push_back(MakeBoundComparison(
				"<",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{60}, ProjectionIndex{0}}, "big_left", "c0", LogicalType::Integer()),
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{61}, ProjectionIndex{0}}, "small_right", "c0", LogicalType::Integer())));
			inner_join->children.push_back(std::move(left_t));
			inner_join->children.push_back(std::move(right_t));

			auto dim_scan = make_int_get(62, "dim", 2049, 1);
			auto dim_lim = std::make_unique<LogicalLimit>();
			dim_lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
			dim_lim->children.push_back(std::move(dim_scan));
			auto sj = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE);
			sj->estimated_cardinality = 98256;
			sj->children.push_back(std::move(inner_join));
			sj->children.push_back(std::move(dim_lim));

			auto flt = std::make_unique<LogicalFilter>();
			auto pred = std::make_unique<BoundFunctionExpression>(volatile_filter ? "vol_check" : "is_null");
			pred->return_type = LogicalType::Boolean();
			pred->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kIsNull, volatile_filter ? "vol_check" : "is_null",
				{LogicalType::Integer()}, LogicalType::Boolean());
			if (volatile_filter)
			{
				pred->bound_fn.properties.deterministic = false;
				pred->bound_fn.properties.env_deps = 0;
			}
			pred->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{62}, ProjectionIndex{0}}, "dim", "c0", LogicalType::Integer()));
			flt->expressions.push_back(std::move(pred));
			flt->children.push_back(std::move(sj));

			auto top_proj = std::make_unique<LogicalProjection>(TableIndex{63});
			top_proj->output_names = {"l_c0", "r_c0"};
			top_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{60}, ProjectionIndex{0}}, "big_left", "c0", LogicalType::Integer()));
			top_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{61}, ProjectionIndex{0}}, "small_right", "c0", LogicalType::Integer()));
			top_proj->children.push_back(std::move(flt));
			return top_proj;
		};

		SingleJoinPlacement sjp;
		auto pushed = sjp.Optimize(make_case(/*volatile_filter=*/false));
		assert(pushed != nullptr && pushed->type == LogicalOperatorType::LOGICAL_PROJECTION);
		assert(pushed->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		const auto *top_ij = static_cast<const LogicalComparisonJoin *>(pushed->children[0].get());
		assert(top_ij->join_type == JOIN_INNER);
		/* Pushed onto the smaller arm (children[1], 240 rows), not the larger arm (children[0], 2047 rows). */
		assert(top_ij->children[0]->type == LogicalOperatorType::LOGICAL_GET);
		assert(top_ij->children[1]->type == LogicalOperatorType::LOGICAL_FILTER);
		assert(top_ij->children[1]->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const LogicalComparisonJoin *>(top_ij->children[1]->children[0].get())->join_type == JOIN_SINGLE);

		auto unpushed = sjp.Optimize(make_case(/*volatile_filter=*/true));
		assert(unpushed != nullptr && unpushed->type == LogicalOperatorType::LOGICAL_PROJECTION);
		assert(unpushed->children[0]->type == LogicalOperatorType::LOGICAL_FILTER);
		assert(unpushed->children[0]->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const LogicalComparisonJoin *>(unpushed->children[0]->children[0].get())->join_type == JOIN_SINGLE);
	}
}

void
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

void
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

	auto make_host_bool_fn = [](const char *name, bool can_throw, bool leakproof = false) {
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
		return bf;
	};

	/* 1. IsGuaranteedNonThrowingExpr respects explicitly leakproof non-throwing
	 *    HOST_ADAPTER functions (e.g. PG *_cmp_timestamptz) while failing closed on
	 *    default-initialized or throwing host functions. */
	{
		auto mk_call = [&](bool can_throw, bool leakproof) {
			auto fn = std::make_unique<BoundFunctionExpression>(
				"host_cmp", make_host_bool_fn("host_cmp", can_throw, leakproof), LogicalType::Boolean());
			fn->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "t", "c0", LogicalType::Varchar()));
			fn->children.push_back(std::make_unique<BoundConstantExpression>(Value::Varchar("x")));
			return fn;
		};
		auto safe_call = mk_call(false, true);
		auto default_non_leakproof = mk_call(false, false);
		auto throwing_call = mk_call(true, true);
		assert(IsGuaranteedNonThrowingExpr(safe_call.get(), true, false));
		assert(!IsGuaranteedNonThrowingExpr(default_non_leakproof.get(), true, false));
		assert(!IsGuaranteedNonThrowingExpr(throwing_call.get(), true, false));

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

void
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

	/* 2. 78501eed4a3d: ChooseCrossProductBuildLeft must choose a 1-row
	 *    LIMIT->PROJECTION->FILTER->JOIN_SINGLE->DUMMY_SCAN arm on the right
	 *    over a large 13,448-row delim-containing subtree on the left. */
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

void
TestPr323ThinQueryBinderReviewFixes()
{
	using namespace yaap;

	/* 1. CanonicalizeExpr (AppendCanonicalLiteralKey) must serialize typed Value
	 *    payloads even when BoundConstantExpression::Text() is empty or formatted
	 *    differently (e.g., DatumToValue without text vs folded Value::Date). */
	{
		const std::map<size_t, size_t> empty_map{};
		bool ok1 = true, ok2 = true, ok3 = true;
		Value raw_i42;
		raw_i42.SetType(LogicalType::Integer());
		raw_i42.SetNull(false);
		raw_i42.SetInt64(42);
		Value raw_i99;
		raw_i99.SetType(LogicalType::Integer());
		raw_i99.SetNull(false);
		raw_i99.SetInt64(99);
		BoundConstantExpression i42_no_text(std::move(raw_i42));
		BoundConstantExpression i42_with_text(Value::Integer(42, "42"));
		BoundConstantExpression i99_no_text(std::move(raw_i99));
		assert(i42_no_text.Text().empty());
		assert(i99_no_text.Text().empty());
		const std::string k42a = CanonicalizeExpr(&i42_no_text, empty_map, ok1);
		const std::string k42b = CanonicalizeExpr(&i42_with_text, empty_map, ok2);
		const std::string k99 = CanonicalizeExpr(&i99_no_text, empty_map, ok3);
		assert(ok1 && ok2 && ok3);
		assert(k42a == k42b);
		assert(k42a != k99);

		bool ok_dt1 = true, ok_dt2 = true;
		BoundConstantExpression dt_iso(Value::Date(42, "2000-02-12"));
		BoundConstantExpression dt_folded(Value::Date(42));
		assert(dt_iso.Text() != dt_folded.Text());
		assert(CanonicalizeExpr(&dt_iso, empty_map, ok_dt1) ==
			   CanonicalizeExpr(&dt_folded, empty_map, ok_dt2));
		assert(ok_dt1 && ok_dt2);

		bool ok_d1 = true, ok_d2 = true;
		BoundConstantExpression dec_a(Value::Decimal(123, 10, 2));
		BoundConstantExpression dec_b(Value::Decimal(456, 10, 2));
		assert(CanonicalizeExpr(&dec_a, empty_map, ok_d1) !=
			   CanonicalizeExpr(&dec_b, empty_map, ok_d2));
		assert(ok_d1 && ok_d2);

		bool ok_f1 = true, ok_f2 = true, ok_f3 = true;
		BoundConstantExpression f_neg_zero(Value::Double(-0.0));
		BoundConstantExpression f_pos_zero(Value::Double(+0.0));
		BoundConstantExpression f_one(Value::Double(1.0));
		/* Signed zeros (-0.0 vs +0.0) must stay distinct in Value::Equals /
		 * CanonicalizeExpr so sign-sensitive calls (e.g. atan2(x, -0.0) vs
		 * atan2(x, +0.0), 1.0/-0.0, (-0.0)::text) are never merged by CSE. */
		assert(CanonicalizeExpr(&f_neg_zero, empty_map, ok_f1) !=
			   CanonicalizeExpr(&f_pos_zero, empty_map, ok_f2));
		assert(CanonicalizeExpr(&f_pos_zero, empty_map, ok_f2) !=
			   CanonicalizeExpr(&f_one, empty_map, ok_f3));
		assert(ok_f1 && ok_f2 && ok_f3);
	}

	/* 2. FoldConstantNullExpr must reduce DATE <op> Const(TIMESTAMP) comparisons
	 *    to native kCmpI32(DATE, Const(DATE)) after constant folding. */
	{
		constexpr int64_t kUsecsPerDay = 86400000000LL;
		BoundFunction host_lt{};
		host_lt.provider = FunctionProviderKind::HOST_ADAPTER;
		host_lt.signature.name = "date_lt_timestamp";
		host_lt.signature.arg_types = {LogicalType::Date(), LogicalType::Timestamp()};
		host_lt.signature.return_type = LogicalType::Boolean();
		host_lt.bind_data = KernelBindData::Cmp(CmpKind::LT);
		host_lt.properties.deterministic = true;

		auto cmp = std::make_unique<BoundFunctionExpression>(
			"<", host_lt, LogicalType::Boolean());
		cmp->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "t", "dt", LogicalType::Date()));
		cmp->children.push_back(std::make_unique<BoundConstantExpression>(
			Value::Timestamp(10 * kUsecsPerDay + 3600000000LL)));
		std::unique_ptr<Expression> expr = std::move(cmp);
		FoldConstantNullExpr(expr, /*in_filter_truth_context=*/true);
		assert(expr != nullptr && expr->type == ExpressionType::BOUND_FUNCTION);
		const auto *reduced = static_cast<const BoundFunctionExpression *>(expr.get());
		assert(reduced->bound_fn.IsNative());
		assert(reduced->bound_fn.native_kernel_id == NativeKernelId::kCmpI32);
		assert(reduced->bound_fn.bind_data.AsCmpKind() == CmpKind::LE);
		assert(reduced->children.size() == 2);
		assert(reduced->children[1]->type == ExpressionType::BOUND_CONSTANT);
		const auto *rhs_date = static_cast<const BoundConstantExpression *>(reduced->children[1].get());
		assert(rhs_date->return_type.id == LogicalTypeId::DATE);
		assert(rhs_date->val.GetInt64() == 10);

		/* Reversed order: Const(TIMESTAMP: day 10 + 1h) <= DATE -> DATE >= ts -> DATE > 10. */
		BoundFunction host_le = host_lt;
		host_le.signature.name = "timestamp_le_date";
		host_le.signature.arg_types = {LogicalType::Timestamp(), LogicalType::Date()};
		host_le.bind_data = KernelBindData::Cmp(CmpKind::LE);
		auto rev_cmp = std::make_unique<BoundFunctionExpression>(
			"<=", host_le, LogicalType::Boolean());
		rev_cmp->children.push_back(std::make_unique<BoundConstantExpression>(
			Value::Timestamp(10 * kUsecsPerDay + 3600000000LL)));
		rev_cmp->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "t", "dt", LogicalType::Date()));
		std::unique_ptr<Expression> rev_expr = std::move(rev_cmp);
		FoldConstantNullExpr(rev_expr, /*in_filter_truth_context=*/true);
		assert(rev_expr != nullptr && rev_expr->type == ExpressionType::BOUND_FUNCTION);
		const auto *rev_red = static_cast<const BoundFunctionExpression *>(rev_expr.get());
		assert(rev_red->bound_fn.IsNative());
		assert(rev_red->bound_fn.native_kernel_id == NativeKernelId::kCmpI32);
		assert(rev_red->bound_fn.bind_data.AsCmpKind() == CmpKind::GT);
	}

	/* 3. allow_all_null_case_fold must propagate through nested CASE/COALESCE/NOT
	 *    so a throwing sibling is not suppressed by premature NULL folding. */
	{
		auto make_nested_all_null_case = []() -> std::unique_ptr<Expression> {
			auto col = std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "t", "b", LogicalType::Boolean());
			auto inner = std::make_unique<BoundCaseExpression>(LogicalType::Integer());
			inner->case_checks.push_back(CaseCheck{
				col->Copy(),
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
			inner->else_expr =
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer()));

			auto outer = std::make_unique<BoundCaseExpression>(LogicalType::Integer());
			outer->case_checks.push_back(CaseCheck{std::move(col), std::move(inner)});
			outer->else_expr =
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer()));
			return outer;
		};

		BoundFunction div_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "/", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Integer());
		auto div_zero = std::make_unique<BoundFunctionExpression>("/", div_bf, LogicalType::Integer());
		div_zero->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
		div_zero->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(0)));

		BoundFunction add_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "+", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Integer());
		auto sum_throwing = std::make_unique<BoundFunctionExpression>("+", add_bf, LogicalType::Integer());
		sum_throwing->children.push_back(make_nested_all_null_case());
		sum_throwing->children.push_back(std::move(div_zero));

		std::unique_ptr<Expression> expr_throw = std::move(sum_throwing);
		FoldConstantNullExpr(expr_throw, /*in_filter_truth_context=*/false);
		/* Must NOT collapse the entire sum to NULL while 1/0 sibling may throw. */
		assert(expr_throw != nullptr && expr_throw->type == ExpressionType::BOUND_FUNCTION);
	}

	/* 4. Dead-branch LOGICAL_WINDOW: statically empty child makes LOGICAL_WINDOW
	 *    guaranteed non-throwing and at-most-one-row, and unreferenced LOGICAL_WINDOW
	 *    with rank_limit == 0 is pruned even if its frame offset could throw on rows. */
	{
		auto dummy = std::make_unique<LogicalDummyScan>(TableIndex{10});
		auto flt = std::make_unique<LogicalFilter>();
		flt->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Boolean(false)));
		flt->children.push_back(std::move(dummy));

		auto make_throwing_win = [](std::unique_ptr<LogicalOperator> child) {
			auto win = std::make_unique<LogicalWindow>(TableIndex{11});
			WindowExprNode we;
			we.function_name = "sum";
			we.kind = WindowFunctionKind::SUM;
			we.return_type = LogicalType::Bigint();
			we.output_name = "w";
			we.frame_mode = WindowFrameMode::ROWS;
			we.frame_start = WindowFrameBound::OFFSET_PRECEDING;
			we.frame_end = WindowFrameBound::CURRENT_ROW;
			we.start_offset = -1; /* negative offset throws if evaluated on live rows */
			we.args.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
			win->function_names.push_back("sum");
			win->output_names.push_back("w");
			win->window_exprs.push_back(std::move(we));
			win->children.push_back(std::move(child));
			return win;
		};

		auto empty_win = make_throwing_win(std::move(flt));
		assert(IsSubplanProvablyAtMostOneRow(empty_win.get()));
		assert(IsSubplanGuaranteedNonThrowing(empty_win.get(), /*allow_single_join_if_at_most_one=*/true));

		auto live_dummy = std::make_unique<LogicalDummyScan>(TableIndex{12});
		auto unused_win = make_throwing_win(std::move(live_dummy));
		auto root_proj = std::make_unique<LogicalProjection>(TableIndex{13});
		root_proj->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(7)));
		root_proj->output_names.push_back("c0");
		root_proj->children.push_back(std::move(unused_win));

		auto pruned = PruneUnusedColumnsInPlan(std::move(root_proj));
		assert(pruned != nullptr && pruned->type == LogicalOperatorType::LOGICAL_PROJECTION);
		assert(pruned->children.size() == 1 &&
			   pruned->children[0]->type == LogicalOperatorType::LOGICAL_DUMMY);
	}

	/* 5. ConstantDecimalExprOverflows128Bit detects constant kDivDec overflow and
	 *    constant unconstrained BOUND_CAST overflow while leaving explicit typmod casts
	 *    to throw PG numeric field overflow at runtime. */
	{
		LogicalType unc_dec38_3 = LogicalType::Decimal(38, 3);
		unc_dec38_3.flags |= kFlagUnconstrainedDecimal;

		/* 10^35 / 0.00001 = 10^40 > 128-bit DECIMAL(38, 3). */
		NumericWideInt p35 = 1;
		for (int i = 0; i < 38; ++i) /* 10^35 scaled by 10^3 */
			p35 *= 10;
		BoundFunction div_dec = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kDivDec, "/",
			{LogicalType::Decimal(38, 3), LogicalType::Decimal(18, 5)},
			unc_dec38_3);
		auto div_expr = std::make_unique<BoundFunctionExpression>("/", div_dec, unc_dec38_3);
		div_expr->children.push_back(std::make_unique<BoundConstantExpression>(
			Value::DecimalWide(p35, 38, 3)));
		div_expr->children.push_back(std::make_unique<BoundConstantExpression>(
			Value::Decimal(1, 18, 5)));
		assert(ConstantDecimalExprOverflows128Bit(*div_expr));

		const std::string huge_str = "1" + std::string(44, '0');
		BoundFunction unc_cast_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCastStrToDec, "cast", {LogicalType::Varchar()}, unc_dec38_3,
			KernelBindData::None());
		BoundCastExpression unc_cast(
			std::make_unique<BoundConstantExpression>(Value::Varchar(huge_str)),
			unc_dec38_3, unc_cast_bf, false);
		assert(ConstantDecimalExprOverflows128Bit(unc_cast));

		const LogicalType constrained_dec = LogicalType::Decimal(20, 2);
		BoundFunction con_cast_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCastStrToDec, "cast", {LogicalType::Varchar()}, constrained_dec,
			KernelBindData::NumericTypmod(20, 2));
		BoundCastExpression con_cast(
			std::make_unique<BoundConstantExpression>(Value::Varchar(huge_str)),
			constrained_dec, con_cast_bf, false);
		assert(!ConstantDecimalExprOverflows128Bit(con_cast));

		/* 6. HostScalarFunction throwing CoreEvalError(NUMERIC_OUT_OF_RANGE) inside
		 *    TryEvaluateConstantExpr must destroy resolved bindings BEFORE
		 *    RunSandboxedConstantEval tears down bind_memory_ctx (no UAF) and
		 *    report overflow = true. */
		struct ScopedBridgeRestore {
			const HostRuntimeBridge *prev = GetHostRuntimeBridge();
			~ScopedBridgeRestore() { RegisterHostRuntimeBridge(prev); }
		} restore_guard;

		class ThrowingSandboxBridge final : public HostRuntimeBridge {
		public:
			mutable bool sandbox_alive = false;
			mutable bool destroyed_while_sandbox_alive = false;

			std::unique_ptr<HostScalarFunction> RebindScalarFunction(
				const uint8_t *,
				uint32_t,
				const FunctionSignature &,
				const FunctionProperties &props,
				void *bind_ctx) const override
			{
				assert(sandbox_alive && bind_ctx != nullptr);
				class OverflowHostFn final : public HostScalarFunction {
				public:
					const ThrowingSandboxBridge &owner;
					OverflowHostFn(FunctionProperties p, const ThrowingSandboxBridge &o)
						: HostScalarFunction(p), owner(o) {}
					~OverflowHostFn() override
					{
						assert(owner.sandbox_alive);
						owner.destroyed_while_sandbox_alive = true;
					}
					void Execute(EvalCtx &,
								 EvalBatch &,
								 const SerializedExprStep &,
								 const ExprProgram &) const override
					{
						throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
											"128-bit DECIMAL overflow in host power()");
					}
				};
				return std::make_unique<OverflowHostFn>(props, *this);
			}

			bool RunSandboxedConstantEval(
				const std::function<bool(void *, void *)> &fn,
				bool *out_numeric_overflow) const override
			{
				if (out_numeric_overflow)
					*out_numeric_overflow = false;
				int dummy_arena = 1;
				sandbox_alive = true;
				bool ok = false;
				try
				{
					ok = fn(&dummy_arena, &dummy_arena);
				}
				catch (const CoreEvalError &e)
				{
					if (out_numeric_overflow &&
						e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE)
						*out_numeric_overflow = true;
					ok = false;
				}
				sandbox_alive = false;
				return ok;
			}
		};

		ThrowingSandboxBridge mock_bridge;
		RegisterHostRuntimeBridge(&mock_bridge);

		BoundFunction host_pow{};
		host_pow.provider = FunctionProviderKind::HOST_ADAPTER;
		host_pow.host_payload = {0x01};
		host_pow.signature.name = "power";
		host_pow.signature.arg_types = {unc_dec38_3, unc_dec38_3};
		host_pow.signature.return_type = unc_dec38_3;
		host_pow.properties.deterministic = true;
		host_pow.properties.default_null_behavior = true;

		auto pow_expr = std::make_unique<BoundFunctionExpression>("power", host_pow, unc_dec38_3);
		pow_expr->children.push_back(std::make_unique<BoundConstantExpression>(
			Value::Decimal(10000, 18, 3)));
		pow_expr->children.push_back(std::make_unique<BoundConstantExpression>(
			Value::Decimal(45000, 18, 3)));
		assert(ConstantDecimalExprOverflows128Bit(*pow_expr));
		assert(mock_bridge.destroyed_while_sandbox_alive);
	}

	/* 7. PropagateEmptySubtreesIfSafe empties uncorrelated JOIN_SEMI and JOIN_SINGLE
	 *    inner subtrees (and enclosing LogicalFilter predicates) when the outer side is
	 *    statically empty and guaranteed non-throwing (e.g. NOT NULL `id IS NULL` or
	 *    self-comparison contradiction `id < id`), eliminating dead throwing
	 *    expressions cleanly. */
	{
		BoundFunction bad_interval_fn{};
		bad_interval_fn.provider = FunctionProviderKind::HOST_ADAPTER;
		bad_interval_fn.host_payload = {0x02};
		bad_interval_fn.signature.name = "interval";
		bad_interval_fn.signature.arg_types = {LogicalType::Interval(), LogicalType::Integer()};
		bad_interval_fn.signature.return_type = LogicalType::Interval();
		bad_interval_fn.properties.deterministic = true;
		bad_interval_fn.properties.default_null_behavior = true;

		auto plan_contains_fn = [](const LogicalOperator *root, const char *fn_name) {
			auto expr_has = [&](auto &&self, const Expression *e) -> bool {
				if (!e)
					return false;
				if (e->type == ExpressionType::BOUND_FUNCTION)
				{
					const auto *bf = static_cast<const BoundFunctionExpression *>(e);
					if (bf->function_name == fn_name)
						return true;
					for (const auto &c : bf->children)
						if (self(self, c.get()))
							return true;
					return self(self, bf->filter_expr.get());
				}
				if (e->type == ExpressionType::BOUND_CONJUNCTION)
				{
					for (const auto &c : static_cast<const BoundConjunctionExpression *>(e)->children)
						if (self(self, c.get()))
							return true;
					return false;
				}
				if (e->type == ExpressionType::BOUND_CASE)
				{
					const auto *ce = static_cast<const BoundCaseExpression *>(e);
					for (const auto &chk : ce->case_checks)
					{
						if (self(self, chk.when_expr.get()) || self(self, chk.then_expr.get()))
							return true;
					}
					return self(self, ce->else_expr.get());
				}
				if (e->type == ExpressionType::BOUND_CAST)
					return self(self, static_cast<const BoundCastExpression *>(e)->child.get());
				return false;
			};
			std::vector<const LogicalOperator *> stack{root};
			while (!stack.empty())
			{
				const LogicalOperator *cur = stack.back();
				stack.pop_back();
				if (!cur)
					continue;
				if (cur->type == LogicalOperatorType::LOGICAL_GET)
				{
					for (const auto &f : static_cast<const LogicalGet *>(cur)->filters)
						if (expr_has(expr_has, f.get()))
							return true;
				}
				else if (cur->type == LogicalOperatorType::LOGICAL_FILTER)
				{
					for (const auto &f : static_cast<const LogicalFilter *>(cur)->expressions)
						if (expr_has(expr_has, f.get()))
							return true;
				}
				else if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION)
				{
					for (const auto &e : static_cast<const LogicalProjection *>(cur)->expressions)
						if (expr_has(expr_has, e.get()))
							return true;
				}
				else if (cur->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
				{
					for (const auto &c : static_cast<const LogicalComparisonJoin *>(cur)->conditions)
						if (expr_has(expr_has, c.get()))
							return true;
				}
				for (const auto &ch : cur->children)
					stack.push_back(ch.get());
			}
			return false;
		};

		auto make_nn_outer_get = []() {
			auto g = std::make_unique<LogicalGet>(TableIndex{1}, 9951u, "r49589_nn");
			g->SetBaseCardinality(8);
			g->output_names = {"id"};
			g->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
			g->projected_columns = {ProjectionIndex{0}};
			return g;
		};

		auto make_bad_interval_exists_rhs = [&]() {
			auto rhs_get = std::make_unique<LogicalGet>(TableIndex{2}, 9952u, "r49589_one");
			rhs_get->SetBaseCardinality(1);
			rhs_get->output_names = {"iv"};
			rhs_get->output_types = {ColumnTypeInfo{LogicalType::Interval()}};
			rhs_get->projected_columns = {ProjectionIndex{0}};

			auto bad_iv = std::make_unique<BoundFunctionExpression>(
				"interval", bad_interval_fn, LogicalType::Interval());
			bad_iv->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{2}, ProjectionIndex{0}}, "r49589_one", "iv",
				LogicalType::Interval()));
			bad_iv->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Integer(40, "40")));

			BoundFunction is_nn_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::Interval()},
				LogicalType::Boolean());
			auto is_nn = std::make_unique<BoundFunctionExpression>(
				"is_not_null", is_nn_bf, LogicalType::Boolean());
			is_nn->children.push_back(std::move(bad_iv));

			auto rhs_flt = std::make_unique<LogicalFilter>();
			rhs_flt->expressions.push_back(std::move(is_nn));
			rhs_flt->children.push_back(std::move(rhs_get));

			auto rhs_proj = std::make_unique<LogicalProjection>(TableIndex{3});
			rhs_proj->output_names = {"one"};
			rhs_proj->expressions.push_back(
				std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
			rhs_proj->children.push_back(std::move(rhs_flt));

			auto rhs_lim = std::make_unique<LogicalLimit>();
			rhs_lim->limit_count =
				std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
			rhs_lim->children.push_back(std::move(rhs_proj));
			return rhs_lim;
		};

		for (bool use_self_contradiction : {false, true})
		{
			auto outer_flt = std::make_unique<LogicalFilter>();
			if (!use_self_contradiction)
			{
				BoundFunction is_null_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kIsNull, "is_null", {LogicalType::Integer()},
					LogicalType::Boolean());
				auto id_ref = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "r49589_nn", "id",
					LogicalType::Integer());
				id_ref->not_null = true;
				auto is_null_fn = std::make_unique<BoundFunctionExpression>(
					"is_null", is_null_bf, LogicalType::Boolean());
				is_null_fn->children.push_back(std::move(id_ref));
				outer_flt->expressions.push_back(std::move(is_null_fn));
			}
			else
			{
				auto self_lt = MakeBoundComparison(
					"<",
					std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "r49589_nn", "id",
						LogicalType::Integer()),
					std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "r49589_nn", "id",
						LogicalType::Integer()));
				self_lt->bound_fn = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCmpI32, "<",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
				outer_flt->expressions.push_back(std::move(self_lt));
			}
			outer_flt->children.push_back(make_nn_outer_get());

			auto semi = std::make_unique<LogicalComparisonJoin>(JOIN_SEMI, CorrelationMode::NONE);
			semi->children.push_back(std::move(outer_flt));
			semi->children.push_back(make_bad_interval_exists_rhs());

			auto root_proj = std::make_unique<LogicalProjection>(TableIndex{4});
			root_proj->output_names = {"c0"};
			root_proj->expressions.push_back(
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())));
			root_proj->children.push_back(std::move(semi));

			assert(plan_contains_fn(root_proj.get(), "interval"));
			LogicalOptimizer opt(nullptr, nullptr, 0, /*verify_plan=*/true);
			auto optimized = opt.Optimize(std::move(root_proj));
			assert(optimized != nullptr);
			assert(optimized->estimated_cardinality == 0);
			assert(!plan_contains_fn(optimized.get(), "interval"));
		}

		/* Uncorrelated JOIN_SINGLE under LogicalFilter(subq.col0 IS NOT NULL) over empty outer. */
		{
			auto outer_flt = std::make_unique<LogicalFilter>();
			outer_flt->expressions.push_back(
				std::make_unique<BoundConstantExpression>(Value::Boolean(false)));
			outer_flt->children.push_back(make_nn_outer_get());

			auto rhs_get = std::make_unique<LogicalGet>(TableIndex{2}, 9952u, "r49589_one");
			rhs_get->SetBaseCardinality(1);
			rhs_get->output_names = {"iv"};
			rhs_get->output_types = {ColumnTypeInfo{LogicalType::Interval()}};
			rhs_get->projected_columns = {ProjectionIndex{0}};

			auto bad_iv = std::make_unique<BoundFunctionExpression>(
				"interval", bad_interval_fn, LogicalType::Interval());
			bad_iv->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{2}, ProjectionIndex{0}}, "r49589_one", "iv",
				LogicalType::Interval()));
			bad_iv->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Integer(40, "40")));

			auto rhs_proj = std::make_unique<LogicalProjection>(TableIndex{3});
			rhs_proj->output_names = {"iv_out"};
			rhs_proj->expressions.push_back(std::move(bad_iv));
			rhs_proj->children.push_back(std::move(rhs_get));

			auto single = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE, CorrelationMode::NONE);
			single->children.push_back(std::move(outer_flt));
			single->children.push_back(std::move(rhs_proj));

			BoundFunction is_nn_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::Interval()},
				LogicalType::Boolean());
			auto top_is_nn = std::make_unique<BoundFunctionExpression>(
				"is_not_null", is_nn_bf, LogicalType::Boolean());
			top_is_nn->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{3}, ProjectionIndex{0}}, "subq", "iv_out",
				LogicalType::Interval()));

			auto top_flt = std::make_unique<LogicalFilter>();
			top_flt->expressions.push_back(std::move(top_is_nn));
			top_flt->children.push_back(std::move(single));

			auto root_proj = std::make_unique<LogicalProjection>(TableIndex{4});
			root_proj->output_names = {"c0"};
			root_proj->expressions.push_back(
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())));
			root_proj->children.push_back(std::move(top_flt));

			assert(plan_contains_fn(root_proj.get(), "interval"));
			LogicalOptimizer opt(nullptr, nullptr, 0, /*verify_plan=*/true);
			auto optimized = opt.Optimize(std::move(root_proj));
			assert(optimized != nullptr);
			assert(optimized->estimated_cardinality == 0);
			assert(!plan_contains_fn(optimized.get(), "interval"));
		}

		/* 8. Surviving JOIN_SINGLE whose scalar output becomes unreferenced after
		 *    strict NULL folding (e.g. `SELECT NULL::int = ANY(ARRAY[(SELECT 1 / 0)])`
		 *    and decorrelated / multi-column variants) must preserve its RHS projection
		 *    expressions across LogicalPlanner::Normalize, LogicalOptimizer::Optimize,
		 *    and PhysicalPlanner::CreatePlan (NormalizePhysicalPlan), while pre-normalize
		 *    syntactically dead scalar subqueries (`allow_unsafe_single_prune=true`)
		 *    are still pruned cleanly. */
		auto make_div_zero_expr = []() {
			BoundFunction div_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kDivI32Checked, "/",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			auto div_fn = std::make_unique<BoundFunctionExpression>(
				"/", std::move(div_bf), LogicalType::Integer());
			div_fn->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
			div_fn->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Integer(0, "0")));
			return div_fn;
		};

		auto phys_contains_div = [](const PhysicalOperator *root) {
			auto expr_has_div = [](auto &&self, const Expression *e) -> bool {
				if (!e)
					return false;
				if (e->type == ExpressionType::BOUND_FUNCTION)
				{
					const auto *bf = static_cast<const BoundFunctionExpression *>(e);
					if (bf->function_name == "/")
						return true;
					for (const auto &c : bf->children)
						if (self(self, c.get()))
							return true;
				}
				return false;
			};
			std::vector<const PhysicalOperator *> stack{root};
			while (!stack.empty())
			{
				const PhysicalOperator *cur = stack.back();
				stack.pop_back();
				if (!cur)
					continue;
				if (cur->type == PhysicalOperatorType::PROJECTION)
				{
					for (const Expression *e : static_cast<const PhysicalProjection *>(cur)->select_list)
						if (expr_has_div(expr_has_div, e))
							return true;
				}
				for (const auto &ch : cur->children)
					stack.push_back(ch.get());
			}
			return false;
		};

		/* (a) Uncorrelated 1-col JOIN_SINGLE + ORDER BY (`pr323_sublink_scalar_array_op_evaluates_array_1`). */
		{
			auto outer_get = std::make_unique<LogicalGet>(TableIndex{10}, 9960u, "pr323_t");
			outer_get->SetBaseCardinality(4);
			outer_get->output_names = {"id", "unused_a"};
			outer_get->output_types = {
				ColumnTypeInfo{LogicalType::Integer()},
				ColumnTypeInfo{LogicalType::Integer()}};
			outer_get->projected_columns = {ProjectionIndex{0}, ProjectionIndex{1}};

			auto subq_dummy = std::make_unique<LogicalDummyScan>(TableIndex{11});
			auto subq_proj = std::make_unique<LogicalProjection>(TableIndex{12});
			subq_proj->output_names = {"div0"};
			subq_proj->expressions.push_back(make_div_zero_expr());
			subq_proj->children.push_back(std::move(subq_dummy));

			auto single_j = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE, CorrelationMode::NONE);
			single_j->children.push_back(std::move(outer_get));
			single_j->children.push_back(std::move(subq_proj));

			auto ord = std::make_unique<LogicalOrder>();
			ord->orders.push_back(OrderByNode{
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{10}, ProjectionIndex{0}}, "pr323_t", "id",
					LogicalType::Integer()),
				/*ascending=*/true,
				/*nulls_first=*/false});
			ord->children.push_back(std::move(single_j));

			auto null_eq = MakeBoundComparison(
				"=",
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())),
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{12}, ProjectionIndex{0}}, "subq", "div0",
					LogicalType::Integer()));
			null_eq->bound_fn = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());

			auto root_proj = std::make_unique<LogicalProjection>(TableIndex{13});
			root_proj->output_names = {"res"};
			root_proj->expressions.push_back(std::move(null_eq));
			root_proj->children.push_back(std::move(ord));

			LogicalPlanner lplanner(nullptr, /*verify_plan=*/true);
			auto norm = lplanner.Normalize(std::move(root_proj));
			assert(norm != nullptr && plan_contains_fn(norm.get(), "/"));

			LogicalOptimizer lopt(nullptr, nullptr, 0, /*verify_plan=*/true);
			auto opt_plan = lopt.Optimize(std::move(norm));
			assert(opt_plan != nullptr && plan_contains_fn(opt_plan.get(), "/"));

			PhysicalPlanner pplanner;
			PhysicalPlan phys = pplanner.CreatePlan(std::move(opt_plan), nullptr, {}, /*verify_plan=*/true);
			assert(phys && phys.root != nullptr);
			assert(phys_contains_div(phys.root.get()));
		}

		/* (b) Keyed 2-col JOIN_SINGLE where join key (col 1) is referenced in conditions
		 *     and throwing payload (col 0) becomes unreferenced after NULL folding:
		 *     neither CompactDeadProjectionColumns nor PrunePhysicalPlanColumns may drop col 0. */
		{
			auto outer_get = std::make_unique<LogicalGet>(TableIndex{20}, 9961u, "pr323_o");
			outer_get->SetBaseCardinality(4);
			outer_get->output_names = {"id"};
			outer_get->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
			outer_get->projected_columns = {ProjectionIndex{0}};

			auto inner_get = std::make_unique<LogicalGet>(TableIndex{21}, 9962u, "pr323_i");
			inner_get->SetBaseCardinality(4);
			inner_get->output_names = {"id"};
			inner_get->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
			inner_get->projected_columns = {ProjectionIndex{0}};

			auto subq_proj = std::make_unique<LogicalProjection>(TableIndex{22});
			subq_proj->output_names = {"div0", "k"};
			subq_proj->expressions.push_back(make_div_zero_expr());
			subq_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{21}, ProjectionIndex{0}}, "pr323_i", "id",
				LogicalType::Integer()));
			subq_proj->children.push_back(std::move(inner_get));

			auto single_j = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE, CorrelationMode::NONE);
			auto key_eq = MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{20}, ProjectionIndex{0}}, "pr323_o", "id",
					LogicalType::Integer()),
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{22}, ProjectionIndex{1}}, "subq", "k",
					LogicalType::Integer()));
			key_eq->bound_fn = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
			single_j->conditions.push_back(std::move(key_eq));
			single_j->children.push_back(std::move(outer_get));
			single_j->children.push_back(std::move(subq_proj));

			auto null_eq = MakeBoundComparison(
				"=",
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())),
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{22}, ProjectionIndex{0}}, "subq", "div0",
					LogicalType::Integer()));
			null_eq->bound_fn = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());

			auto root_proj = std::make_unique<LogicalProjection>(TableIndex{23});
			root_proj->output_names = {"res"};
			root_proj->expressions.push_back(std::move(null_eq));
			root_proj->children.push_back(std::move(single_j));

			LogicalPlanner lplanner(nullptr, /*verify_plan=*/true);
			auto norm = lplanner.Normalize(std::move(root_proj));
			assert(norm != nullptr && plan_contains_fn(norm.get(), "/"));

			LogicalOptimizer lopt(nullptr, nullptr, 0, /*verify_plan=*/true);
			auto opt_plan = lopt.Optimize(std::move(norm));
			assert(opt_plan != nullptr && plan_contains_fn(opt_plan.get(), "/"));

			PhysicalPlanner pplanner;
			PhysicalPlan phys = pplanner.CreatePlan(std::move(opt_plan), nullptr, {}, /*verify_plan=*/true);
			assert(phys && phys.root != nullptr);
			assert(phys_contains_div(phys.root.get()));
		}

		/* 7. Non-nullability propagation through CASE and COALESCE for IS [NOT] NULL
		 *    folding (matching DuckDB StatisticsPropagator and PG 19 expr_is_nonnullable). */
		{
			const auto &freg = FunctionRegistry::Instance();
			auto make_col = [](size_t tid, size_t cid, bool not_null) {
				auto col = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{tid}, ProjectionIndex{cid}},
					"t", not_null ? "nn" : "nu", LogicalType::Integer());
				col->not_null = not_null;
				return col;
			};
			auto make_is_null = [&](std::unique_ptr<Expression> arg, bool is_not_null) {
				const NativeKernelId kid = is_not_null ? NativeKernelId::kIsNotNull : NativeKernelId::kIsNull;
				const char *nm = is_not_null ? "is_not_null" : "is_null";
				BoundFunction bf = freg.MakeNativeBoundFunction(
					kid, nm, {arg->return_type}, LogicalType::Boolean());
				auto fn = std::make_unique<BoundFunctionExpression>(nm, std::move(bf), LogicalType::Boolean());
				fn->children.push_back(std::move(arg));
				return fn;
			};
			auto make_div_cond = [&](size_t tid) {
				BoundFunction div_bf = freg.MakeNativeBoundFunction(
					NativeKernelId::kDivI32Checked, "/", {LogicalType::Integer(), LogicalType::Integer()},
					LogicalType::Integer());
				auto div_fn = std::make_unique<BoundFunctionExpression>("/", div_bf, LogicalType::Integer());
				div_fn->children.push_back(make_col(tid, 0, true));
				div_fn->children.push_back(make_col(tid, 1, false));
				auto cmp = MakeBoundComparison(
					">=", std::move(div_fn),
					std::make_unique<BoundConstantExpression>(Value::Integer(0)));
				cmp->bound_fn = freg.MakeNativeBoundFunction(
					NativeKernelId::kCmpI32, ">=",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean());
				return cmp;
			};

			/* (a) CASE WHEN <pure throwing> THEN nn ELSE nn END IS NULL -> false; IS NOT NULL -> true */
			for (bool is_not_null : {false, true})
			{
				auto c = std::make_unique<BoundCaseExpression>(LogicalType::Integer());
				c->case_checks.push_back(CaseCheck{make_div_cond(1), make_col(1, 0, true)});
				c->else_expr = make_col(1, 0, true);
				std::unique_ptr<Expression> e = make_is_null(std::move(c), is_not_null);
				FoldConstantNullExpr(e, /*in_filter_truth_context=*/false);
				assert(e != nullptr && e->type == ExpressionType::BOUND_CONSTANT);
				const auto *bc = static_cast<const BoundConstantExpression *>(e.get());
				assert(!bc->IsNull() && bc->val.Equals(Value::Boolean(is_not_null)));
			}

			/* (b) CASE with nullable ELSE or missing ELSE must NOT fold */
			for (bool has_null_else : {false, true})
			{
				auto c = std::make_unique<BoundCaseExpression>(LogicalType::Integer());
				c->case_checks.push_back(CaseCheck{make_div_cond(1), make_col(1, 0, true)});
				if (has_null_else)
					c->else_expr = make_col(1, 1, false);
				std::unique_ptr<Expression> e = make_is_null(std::move(c), false);
				FoldConstantNullExpr(e, /*in_filter_truth_context=*/false);
				assert(e != nullptr && e->type == ExpressionType::BOUND_FUNCTION);
			}

			/* (c) CASE with volatile WHEN must NOT fold */
			{
				BoundFunction vol_bf;
				vol_bf.provider = FunctionProviderKind::HOST_ADAPTER;
				vol_bf.host_payload = {1};
				vol_bf.signature.name = "random_pred";
				vol_bf.signature.return_type = LogicalType::Boolean();
				vol_bf.properties.deterministic = false;
				vol_bf.properties.env_deps = core::kFuncEnvDepNone;
				auto vol_call = std::make_unique<BoundFunctionExpression>(
					"random_pred", vol_bf, LogicalType::Boolean());
				auto c = std::make_unique<BoundCaseExpression>(LogicalType::Integer());
				c->case_checks.push_back(CaseCheck{std::move(vol_call), make_col(1, 0, true)});
				c->else_expr = make_col(1, 0, true);
				std::unique_ptr<Expression> e = make_is_null(std::move(c), false);
				FoldConstantNullExpr(e, /*in_filter_truth_context=*/false);
				assert(e != nullptr && e->type == ExpressionType::BOUND_FUNCTION);
			}

			/* (d) COALESCE(nullable_col, 1) IS NULL -> false; COALESCE(throwing, 1) IS NULL stays */
			{
				BoundFunction coal_bf = freg.MakeNativeBoundFunction(
					NativeKernelId::kCoalesce, "coalesce",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
				auto c_safe = std::make_unique<BoundFunctionExpression>("coalesce", coal_bf, LogicalType::Integer());
				c_safe->children.push_back(make_col(1, 1, false));
				c_safe->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
				std::unique_ptr<Expression> e_safe = make_is_null(std::move(c_safe), false);
				FoldConstantNullExpr(e_safe, /*in_filter_truth_context=*/false);
				assert(e_safe != nullptr && e_safe->type == ExpressionType::BOUND_CONSTANT);
				assert(static_cast<const BoundConstantExpression *>(e_safe.get())
						   ->val.Equals(Value::Boolean(false)));

				BoundFunction div_bf = freg.MakeNativeBoundFunction(
					NativeKernelId::kDivI32Checked, "/", {LogicalType::Integer(), LogicalType::Integer()},
					LogicalType::Integer());
				auto div_fn = std::make_unique<BoundFunctionExpression>("/", div_bf, LogicalType::Integer());
				div_fn->children.push_back(make_col(1, 0, true));
				div_fn->children.push_back(make_col(1, 1, false));
				auto c_throw = std::make_unique<BoundFunctionExpression>("coalesce", coal_bf, LogicalType::Integer());
				c_throw->children.push_back(std::move(div_fn));
				c_throw->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
				std::unique_ptr<Expression> e_throw = make_is_null(std::move(c_throw), false);
				FoldConstantNullExpr(e_throw, /*in_filter_truth_context=*/false);
				assert(e_throw != nullptr && e_throw->type == ExpressionType::BOUND_FUNCTION);
			}
		}
	}

	/* 6. Nightly Qualification #53063760201 regressions:
	 *    (a) Signed zero (-0.0 vs +0.0) must remain distinct in Value::Equals,
	 *        BoundConstantExpression::Equals, and ExprCompiler CSE (while SQL
	 *        0.0 = -0.0 still folds to true via float comparison).
	 *    (b) Deep nested projection/CTE constant chains (> 8 levels) must fold
	 *        bottom-up in PropagateNonNullableProjectionConstants so
	 *        LogicalPlanner::Normalize converges well within 8 rounds. */
	{
		const auto &freg = FunctionRegistry::Instance();

		/* (a) Signed zero identity & CSE non-deduplication */
		const Value pos_z = Value::Double(+0.0);
		const Value neg_z = Value::Double(-0.0);
		assert(!pos_z.Equals(neg_z));
		assert(!Value::Float(+0.0f).Equals(Value::Float(-0.0f)));
		assert(pos_z.Equals(Value::Double(+0.0)));
		assert(neg_z.Equals(Value::Double(-0.0)));

		/* SQL equality 0.0 = -0.0 still folds to true via TryEvaluateConstantExpr. */
		{
			BoundFunction eq_f64 = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, "=",
				{LogicalType::Double(), LogicalType::Double()}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ));
			auto cmp = std::make_unique<BoundFunctionExpression>("=", eq_f64, LogicalType::Boolean());
			cmp->children.push_back(std::make_unique<BoundConstantExpression>(pos_z));
			cmp->children.push_back(std::make_unique<BoundConstantExpression>(neg_z));
			std::unique_ptr<Expression> e = std::move(cmp);
			FoldConstantNullExpr(e, /*in_filter_truth_context=*/false);
			assert(e != nullptr && e->type == ExpressionType::BOUND_CONSTANT);
			assert(static_cast<const BoundConstantExpression *>(e.get())
					   ->val.Equals(Value::Boolean(true)));
		}

		/* ExprCompiler CSE must NOT collapse fn(x, +0.0) and fn(x, -0.0). */
		{
			BoundFunction add_f64 = freg.MakeNativeBoundFunction(
				NativeKernelId::kAddF64, "+",
				{LogicalType::Double(), LogicalType::Double()}, LogicalType::Double());
			auto make_call = [&](double rhs) {
				auto fn = std::make_unique<BoundFunctionExpression>("+", add_f64, LogicalType::Double());
				fn->children.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "t", "x", LogicalType::Double()));
				fn->children.push_back(std::make_unique<BoundConstantExpression>(Value::Double(rhs)));
				return fn;
			};
			auto a = make_call(+0.0);
			auto b = make_call(-0.0);
			auto c = make_call(+0.0);
			assert(!a->Equals(*b));
			assert(a->Equals(*c));

			auto root_diff = std::make_unique<BoundFunctionExpression>("+", add_f64, LogicalType::Double());
			root_diff->children.push_back(std::move(a));
			root_diff->children.push_back(std::move(b));

			auto root_same = std::make_unique<BoundFunctionExpression>("+", add_f64, LogicalType::Double());
			root_same->children.push_back(make_call(+0.0));
			root_same->children.push_back(std::move(c));

			std::vector<ExprInputColumn> inputs;
			ExprInputColumn ic{};
			ic.primary_binding = ColumnBinding{TableIndex{1}, ProjectionIndex{0}};
			ic.has_primary = true;
			ic.chunk_slot = 0;
			ic.storage_phys = PhysicalType::FLOAT64;
			ic.type = LogicalType::Double();
			inputs.push_back(ic);

			ExprProgram prog_diff;
			ExprProgram prog_same;
			uint16_t next_slot_diff = 1;
			uint16_t next_slot_same = 1;
			ExprCompileResult res_diff{};
			ExprCompileResult res_same{};
			assert(CompileExpr(root_diff.get(), prog_diff, next_slot_diff, inputs, nullptr, res_diff));
			assert(CompileExpr(root_same.get(), prog_same, next_slot_same, inputs, nullptr, res_same));
			auto count_add_steps = [](const ExprProgram &p) {
				size_t cnt = 0;
				for (const auto &s : p.steps)
				{
					if (s.kind == StepKind::CALL_SCALAR &&
						s.func_binding_idx < p.func_bindings.size() &&
						p.func_bindings[s.func_binding_idx].native_kernel_id == NativeKernelId::kAddF64)
						++cnt;
				}
				return cnt;
			};
			/* root_same shares the (+0.0) subexpression (2 add steps total),
			 * while root_diff keeps (+0.0) and (-0.0) separate (3 add steps). */
			assert(count_add_steps(prog_same) == 2);
			assert(count_add_steps(prog_diff) == 3);
		}

		/* (b) 16-level nested projection constant chain (v = 0; v = v + 1 ...)
		 *     must converge inside LogicalPlanner::Normalize with verify=true. */
		{
			BoundFunction add_i32 = freg.MakeNativeBoundFunction(
				NativeKernelId::kAddI32Checked, "+",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			std::unique_ptr<LogicalOperator> plan =
				std::make_unique<LogicalDummyScan>(TableIndex{1});
			auto p0 = std::make_unique<LogicalProjection>(TableIndex{2});
			p0->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(0)));
			p0->output_names.push_back("v");
			p0->children.push_back(std::move(plan));
			plan = std::move(p0);

			constexpr size_t kDepth = 15;
			for (size_t i = 0; i < kDepth; ++i)
			{
				const size_t prev_ti = 2 + i;
				const size_t cur_ti = 3 + i;
				auto add = std::make_unique<BoundFunctionExpression>("+", add_i32, LogicalType::Integer());
				add->children.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{prev_ti}, ProjectionIndex{0}},
					"a", "v", LogicalType::Integer()));
				add->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
				auto p = std::make_unique<LogicalProjection>(TableIndex{cur_ti});
				p->expressions.push_back(std::move(add));
				p->output_names.push_back("v");
				p->children.push_back(std::move(plan));
				plan = std::move(p);
			}

			LogicalPlanner planner(nullptr, /*verify=*/true);
			plan = planner.Normalize(std::move(plan));
			assert(plan != nullptr && plan->type == LogicalOperatorType::LOGICAL_PROJECTION);
			const auto *top = static_cast<const LogicalProjection *>(plan.get());
			assert(top->expressions.size() == 1);
			assert(top->expressions[0] &&
				   top->expressions[0]->type == ExpressionType::BOUND_CONSTANT);
			const auto *folded =
				static_cast<const BoundConstantExpression *>(top->expressions[0].get());
			assert(folded->val.Equals(Value::Integer(static_cast<int32_t>(kDepth))));
		}
	}
}

void
TestPostBatch4ReviewRemediation()
{
	using namespace yaap;
	const auto &freg = FunctionRegistry::Instance();

	auto make_get = [](size_t tid, const char *name, size_t ncols = 1, size_t card = 128) {
		auto g = std::make_unique<LogicalGet>(
			TableIndex{tid}, static_cast<unsigned int>(13000u + tid), name);
		g->SetBaseCardinality(card);
		g->estimated_cardinality = card;
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(ProjectionIndex{c});
		}
		return g;
	};

	auto make_native_eq = [&](size_t l_tid, size_t l_col, size_t r_tid, size_t r_col) {
		auto eq = MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{l_tid}, ProjectionIndex{l_col}},
				"l", "c", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{r_tid}, ProjectionIndex{r_col}},
				"r", "c", LogicalType::Integer()));
		eq->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "=",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ));
		return eq;
	};

	/* 1. P1-1: Subquery-bearing branch-guard gate (FILTER -> JOIN_SINGLE(DELIM_SCAN, DUMMY))
	 *    with estimated_cardinality == 1 against an inner HASH_JOIN arm must:
	 *    (a) be recognized by IsPhysicalDelimGateSubtree across the uncorrelated JOIN_SINGLE,
	 *    (b) choose the gate side as CROSS_PRODUCT build side regardless of child order,
	 *    (c) attach depends_on + gate_channels to independent inner HASH_JOIN build pipelines
	 *        inside PipelineCompiler. */
	for (bool gate_on_left : {true, false})
	{
		auto gate_outer = make_get(1, "p1_outer", 1, 1);
		auto probe_base = make_get(2, "p1_probe", 1, 10000);
		auto inner_build = make_get(3, "p1_build", 1, 64);
		auto inner_hj = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
		inner_hj->estimated_cardinality = 1000;
		inner_hj->conditions.push_back(make_native_eq(2, 0, 3, 0));
		inner_hj->children.push_back(std::move(probe_base));
		inner_hj->children.push_back(std::move(inner_build));

		auto delim_get = std::make_unique<LogicalDelimGet>(TableIndex{4});
		delim_get->output_names = {"c0"};
		delim_get->output_types = {LogicalType::Integer()};
		delim_get->correlated_columns = {
			ColumnBinding{TableIndex{4}, ProjectionIndex{0}}};
		delim_get->outer_bindings = {
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}};
		delim_get->estimated_cardinality = 1;

		/* Uncorrelated scalar subquery join (JOIN_SINGLE) inside the branch guard:
		 * FILTER(c0 < sub.s0) -> JOIN_SINGLE(DELIM_GET, PROJECTION(DUMMY_SCAN)) */
		auto sub_dummy = std::make_unique<LogicalDummyScan>(TableIndex{5});
		auto sub_proj = std::make_unique<LogicalProjection>(TableIndex{6});
		sub_proj->estimated_cardinality = 1;
		sub_proj->output_names = {"s0"};
		sub_proj->expressions.push_back(
			std::make_unique<BoundConstantExpression>(Value::Integer(0, "0")));
		sub_proj->children.push_back(std::move(sub_dummy));

		auto guard_single = std::make_unique<LogicalComparisonJoin>(JOIN_SINGLE);
		guard_single->estimated_cardinality = 1;
		guard_single->children.push_back(std::move(delim_get));
		guard_single->children.push_back(std::move(sub_proj));

		auto guard_lt = MakeBoundComparison(
			"<",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{4}, ProjectionIndex{0}},
				"delim", "c0", LogicalType::Integer()),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{6}, ProjectionIndex{0}},
				"sub", "s0", LogicalType::Integer()));
		guard_lt->bound_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "<",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::LT));
		auto gate_flt = std::make_unique<LogicalFilter>();
		gate_flt->estimated_cardinality = 1;
		gate_flt->expressions.push_back(std::move(guard_lt));
		gate_flt->children.push_back(std::move(guard_single));

		auto gate_cp = std::make_unique<LogicalCrossProduct>();
		gate_cp->estimated_cardinality = 1000;
		if (gate_on_left)
		{
			gate_cp->children.push_back(std::move(gate_flt));
			gate_cp->children.push_back(std::move(inner_hj));
		}
		else
		{
			gate_cp->children.push_back(std::move(inner_hj));
			gate_cp->children.push_back(std::move(gate_flt));
		}

		auto delim_lj = std::make_unique<LogicalComparisonJoin>(
			JOIN_LEFT, CorrelationMode::DELIM);
		delim_lj->has_branch_guard = true;
		delim_lj->null_keys_match = true;
		delim_lj->estimated_cardinality = 1;
		delim_lj->correlated_columns = {
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}};
		delim_lj->conditions.push_back(make_native_eq(1, 0, 4, 0));
		delim_lj->children.push_back(std::move(gate_outer));
		delim_lj->children.push_back(std::move(gate_cp));

		PhysicalPlanner pp;
		pg_yaap::OptimizerPlanBundle bundle;
		bundle.physical_plan = pp.CreatePlan(
			std::move(delim_lj), nullptr, {}, /*verify_plan=*/true);
		assert(bundle.physical_plan && bundle.physical_plan.root != nullptr);
		assert(bundle.physical_plan.root->type == PhysicalOperatorType::HASH_JOIN);
		assert(bundle.physical_plan.root->children.size() == 2);
		const PhysicalOperator *rhs_phys = bundle.physical_plan.root->children[1].get();
		assert(rhs_phys != nullptr && rhs_phys->type == PhysicalOperatorType::CROSS_PRODUCT);
		const auto *phys_cp = static_cast<const PhysicalCrossProduct *>(rhs_phys);
		assert(phys_cp->build_left == gate_on_left);
		const PhysicalOperator *gate_phys =
			gate_on_left ? phys_cp->children[0].get() : phys_cp->children[1].get();
		assert(IsPhysicalDelimGateSubtree(gate_phys));

		std::vector<RuntimeParamSpec> pspecs;
		auto frozen = pg_yaap::CompileOptimizerPlan(bundle, nullptr, pspecs);
		assert(!frozen.empty());
		const void *base = frozen.data();
		const uint32_t bytes = frozen.size();
		const auto *hdr = frozen.Header<pg_yaap::pipeline::CompiledPlanHeader>();
		const auto pipes = hdr->pipelines.ResolveSpan(base, bytes);
		const auto stages = hdr->stages.ResolveSpan(base, bytes);
		int32_t inner_build_pid = -1;
		int32_t gate_build_pid = -1;
		uint32_t cp_ch_id = pg_yaap::pipeline::kInvalidRuntimeId;
		for (const auto &ps : pipes)
		{
			const auto &src = stages[ps.stage_offset];
			const auto &snk = stages[ps.stage_offset + ps.stage_count - 1u];
			if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
			    snk.kind == pg_yaap::pipeline::OpKind::HASH_JOIN &&
			    src.body.seq_scan.relid == 13003u)
			{
				inner_build_pid = ps.pipeline_id;
			}
			else if (src.kind == pg_yaap::pipeline::OpKind::DELIM_SCAN &&
			         snk.kind == pg_yaap::pipeline::OpKind::CROSS_PRODUCT)
			{
				gate_build_pid = ps.pipeline_id;
				cp_ch_id = snk.shared_channel_id;
			}
		}
		assert(inner_build_pid >= 0 && gate_build_pid >= 0 &&
		       cp_ch_id != pg_yaap::pipeline::kInvalidRuntimeId);
		const auto &inner_ps = pipes[static_cast<uint32_t>(inner_build_pid)];
		const auto deps = inner_ps.depends_on.ResolveSpan(base, bytes);
		const auto gates = inner_ps.gate_channels.ResolveSpan(base, bytes);
		assert(std::find(deps.begin(), deps.end(),
		                 static_cast<uint32_t>(gate_build_pid)) != deps.end());
		assert(std::find(gates.begin(), gates.end(), cp_ch_id) != gates.end());
	}

	/* 1b. P1-1 & PR #351 review: IsPhysicalDelimGateSubtree traverses uncorrelated
	 *     SINGLE/MARK/SEMI/ANTI subquery joins (including SEMI/ANTI right_output=true),
	 *     conditionless scalar-broadcast INNER joins, and CROSS_PRODUCT nodes with one
	 *     ungrouped scalar aggregate arm down to PhysicalDelimScan, while rejecting
	 *     unfiltered SINGLE/MARK/scalar-broadcast, delim_join=true, keyed/non-scalar
	 *     INNER joins, non-scalar CROSS_PRODUCT, and TABLE_SCAN roots. */
	{
		auto make_hj_over_delim = [](JoinType jt, bool is_delim_join, bool table_root = false, size_t card = 1) {
			auto hj = std::make_unique<PhysicalHashJoin>(
				jt, std::vector<Expression *>{}, card);
			hj->delim_join = is_delim_join;
			if (table_root)
			{
				hj->children.push_back(std::make_unique<PhysicalTableScan>(
					TableIndex{90}, 13090u, "tbl", std::vector<ColumnTypeInfo>{},
					std::vector<ProjectionIndex>{}, std::vector<Expression *>{}, card));
			}
			else
			{
				hj->children.push_back(std::make_unique<PhysicalDelimScan>(TableIndex{91}, card));
			}
			hj->children.push_back(std::make_unique<PhysicalDummyScan>(TableIndex{92}, 1));
			return hj;
		};

		auto make_scalar_agg_phys = [](size_t tid) {
			auto agg = std::make_unique<PhysicalHashAggregate>(
				TableIndex{tid}, TableIndex{tid + 1},
				std::vector<Expression *>{}, std::vector<Expression *>{},
				std::vector<std::string>{}, std::vector<std::string>{"m"}, 1);
			agg->children.push_back(std::make_unique<PhysicalDummyScan>(TableIndex{tid + 2}, 1));
			return agg;
		};

		/* FILTER -> HASH_JOIN(SINGLE|MARK, delim_join=false) -> DELIM_SCAN => true */
		for (JoinType jt : {JoinType::SINGLE, JoinType::MARK})
		{
			auto bare_hj = make_hj_over_delim(jt, /*is_delim_join=*/false);
			assert(!IsPhysicalDelimGateSubtree(bare_hj.get()));

			auto flt = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, 1);
			flt->children.push_back(std::move(bare_hj));
			assert(IsPhysicalDelimGateSubtree(flt.get()));

			PhysicalDummyScan one_row_rhs(TableIndex{99}, 1);
			assert(ChooseCrossProductBuildLeft(*flt, one_row_rhs));
			assert(!ChooseCrossProductBuildLeft(one_row_rhs, *flt));
		}

		/* HASH_JOIN(SEMI|ANTI, delim_join=false) -> DELIM_SCAN filters rows itself => true,
		 * including finalized right_output=true orientation (BUILD_SEMI with BUILD_RIGHT). */
		for (JoinType jt : {JoinType::SEMI, JoinType::ANTI})
		{
			auto semi_hj = make_hj_over_delim(jt, /*is_delim_join=*/false);
			assert(IsPhysicalDelimGateSubtree(semi_hj.get()));

			auto bad_tbl_semi = make_hj_over_delim(jt, /*is_delim_join=*/false, /*table_root=*/true);
			assert(!IsPhysicalDelimGateSubtree(bad_tbl_semi.get()));

			auto ro_semi = std::make_unique<PhysicalHashJoin>(jt, std::vector<Expression *>{}, 1);
			ro_semi->build_side = PhysicalJoinBuildSide::BUILD_RIGHT;
			ro_semi->exec_mode = (jt == JoinType::SEMI)
				? PhysicalHashJoinExecMode::BUILD_SEMI
				: PhysicalHashJoinExecMode::BUILD_ANTI;
			ro_semi->children.push_back(std::make_unique<PhysicalDummyScan>(TableIndex{92}, 1));
			ro_semi->children.push_back(std::make_unique<PhysicalDelimScan>(TableIndex{91}, 1));
			assert(IsPhysicalDelimGateSubtree(ro_semi.get()));

			auto ro_semi_wrong_side = std::make_unique<PhysicalHashJoin>(
				jt, std::vector<Expression *>{}, 1);
			ro_semi_wrong_side->build_side = PhysicalJoinBuildSide::BUILD_RIGHT;
			ro_semi_wrong_side->exec_mode = (jt == JoinType::SEMI)
				? PhysicalHashJoinExecMode::BUILD_SEMI
				: PhysicalHashJoinExecMode::BUILD_ANTI;
			ro_semi_wrong_side->children.push_back(
				std::make_unique<PhysicalDelimScan>(TableIndex{91}, 1));
			ro_semi_wrong_side->children.push_back(
				std::make_unique<PhysicalDummyScan>(TableIndex{92}, 1));
			assert(!IsPhysicalDelimGateSubtree(ro_semi_wrong_side.get()));
		}

		/* Scalar-broadcast HASH_JOIN(INNER) & CROSS_PRODUCT with one IsScalarPhysicalNode arm */
		for (bool scalar_on_right : {true, false})
		{
			auto sb_hj = std::make_unique<PhysicalHashJoin>(
				JoinType::INNER, std::vector<Expression *>{}, 1);
			if (scalar_on_right)
			{
				sb_hj->children.push_back(std::make_unique<PhysicalDelimScan>(TableIndex{91}, 1));
				sb_hj->children.push_back(make_scalar_agg_phys(93));
			}
			else
			{
				sb_hj->children.push_back(make_scalar_agg_phys(93));
				sb_hj->children.push_back(std::make_unique<PhysicalDelimScan>(TableIndex{91}, 1));
			}
			/* Unfiltered scalar-broadcast INNER is NOT a filtering gate on its own */
			assert(!IsPhysicalDelimGateSubtree(sb_hj.get()));

			auto flt_sb = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, 1);
			flt_sb->children.push_back(std::move(sb_hj));
			assert(IsPhysicalDelimGateSubtree(flt_sb.get()));

			auto sb_cp = std::make_unique<PhysicalCrossProduct>(1);
			if (scalar_on_right)
			{
				sb_cp->children.push_back(std::make_unique<PhysicalDelimScan>(TableIndex{91}, 1));
				sb_cp->children.push_back(make_scalar_agg_phys(96));
			}
			else
			{
				sb_cp->children.push_back(make_scalar_agg_phys(96));
				sb_cp->children.push_back(std::make_unique<PhysicalDelimScan>(TableIndex{91}, 1));
			}
			assert(!IsPhysicalDelimGateSubtree(sb_cp.get()));
			auto flt_cp = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, 1);
			flt_cp->children.push_back(std::move(sb_cp));
			assert(IsPhysicalDelimGateSubtree(flt_cp.get()));
		}

		/* delim_join=true, non-scalar INNER, keyed scalar INNER, and non-scalar CROSS_PRODUCT
		 * must return false even under FILTER */
		{
			auto flt_delim_hj = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, 1);
			flt_delim_hj->children.push_back(
				make_hj_over_delim(JoinType::SINGLE, /*is_delim_join=*/true));
			assert(!IsPhysicalDelimGateSubtree(flt_delim_hj.get()));

			auto flt_inner_hj = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, 1);
			flt_inner_hj->children.push_back(
				make_hj_over_delim(JoinType::INNER, /*is_delim_join=*/false));
			assert(!IsPhysicalDelimGateSubtree(flt_inner_hj.get()));

			auto eq_cond = make_native_eq(91, 0, 94, 0);
			auto keyed_sb_hj = std::make_unique<PhysicalHashJoin>(
				JoinType::INNER, std::vector<Expression *>{eq_cond.get()}, 1);
			keyed_sb_hj->OwnExpression(std::move(eq_cond));
			keyed_sb_hj->children.push_back(std::make_unique<PhysicalDelimScan>(TableIndex{91}, 1));
			keyed_sb_hj->children.push_back(make_scalar_agg_phys(93));
			auto flt_keyed_sb = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, 1);
			flt_keyed_sb->children.push_back(std::move(keyed_sb_hj));
			assert(!IsPhysicalDelimGateSubtree(flt_keyed_sb.get()));

			auto non_scalar_cp = std::make_unique<PhysicalCrossProduct>(1);
			non_scalar_cp->children.push_back(std::make_unique<PhysicalDelimScan>(TableIndex{91}, 1));
			non_scalar_cp->children.push_back(std::make_unique<PhysicalDummyScan>(TableIndex{92}, 1));
			auto flt_non_scalar_cp = std::make_unique<PhysicalFilter>(std::vector<Expression *>{}, 1);
			flt_non_scalar_cp->children.push_back(std::move(non_scalar_cp));
			assert(!IsPhysicalDelimGateSubtree(flt_non_scalar_cp.get()));
		}

		/* End-to-end PhysicalPlanner + PipelineCompiler gating when the branch guard
		 * compares DELIM_GET against an ungrouped scalar aggregate subquery across both
		 * delim_card == 1 (PhysicalCrossProduct) and delim_card == 8 (scalar-broadcast
		 * PhysicalHashJoin(INNER)). */
		for (size_t delim_card : {size_t{1}, size_t{8}})
		{
			auto gate_outer = make_get(1, "p1_sb_outer", 1, delim_card);
			auto probe_base = make_get(2, "p1_sb_probe", 1, 10000);
			auto inner_build = make_get(3, "p1_sb_build", 1, 64);
			auto inner_hj = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
			inner_hj->estimated_cardinality = 1000;
			inner_hj->conditions.push_back(make_native_eq(2, 0, 3, 0));
			inner_hj->children.push_back(std::move(probe_base));
			inner_hj->children.push_back(std::move(inner_build));

			auto delim_get = std::make_unique<LogicalDelimGet>(TableIndex{4});
			delim_get->output_names = {"c0"};
			delim_get->output_types = {LogicalType::Integer()};
			delim_get->correlated_columns = {
				ColumnBinding{TableIndex{4}, ProjectionIndex{0}}};
			delim_get->outer_bindings = {
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}};
			delim_get->estimated_cardinality = delim_card;

			auto agg_scan = make_get(5, "p1_sb_agg_src", 1, 32);
			const auto min_i32 = AggregateRegistry::Instance().Resolve(
				"min", {LogicalType::Integer()}, false, LogicalType::Integer());
			auto min_expr = std::make_unique<BoundAggregateExpression>(
				"min", min_i32, /*is_distinct=*/false, LogicalType::Integer());
			min_expr->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{5}, ProjectionIndex{0}},
				"p1_sb_agg_src", "p1_sb_agg_src_c0", LogicalType::Integer()));
			auto scalar_agg = std::make_unique<LogicalAggregate>(TableIndex{6}, TableIndex{7});
			scalar_agg->estimated_cardinality = 1;
			scalar_agg->aggregate_names = {"min_c0"};
			scalar_agg->expressions.push_back(std::move(min_expr));
			scalar_agg->children.push_back(std::move(agg_scan));

			auto guard_cp = std::make_unique<LogicalCrossProduct>();
			guard_cp->estimated_cardinality = delim_card;
			guard_cp->children.push_back(std::move(delim_get));
			guard_cp->children.push_back(std::move(scalar_agg));

			auto guard_lt = MakeBoundComparison(
				"<",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{4}, ProjectionIndex{0}},
					"delim", "c0", LogicalType::Integer()),
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{7}, ProjectionIndex{0}},
					"agg", "min_c0", LogicalType::Integer()));
			guard_lt->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "<",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::LT));

			auto gate_flt = std::make_unique<LogicalFilter>();
			gate_flt->estimated_cardinality = delim_card;
			gate_flt->expressions.push_back(std::move(guard_lt));
			gate_flt->children.push_back(std::move(guard_cp));

			auto outer_cp = std::make_unique<LogicalCrossProduct>();
			outer_cp->estimated_cardinality = 1000;
			outer_cp->children.push_back(std::move(gate_flt));
			outer_cp->children.push_back(std::move(inner_hj));

			auto delim_lj = std::make_unique<LogicalComparisonJoin>(
				JOIN_LEFT, CorrelationMode::DELIM);
			delim_lj->has_branch_guard = true;
			delim_lj->null_keys_match = true;
			delim_lj->estimated_cardinality = delim_card;
			delim_lj->correlated_columns = {
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}};
			delim_lj->conditions.push_back(make_native_eq(1, 0, 4, 0));
			delim_lj->children.push_back(std::move(gate_outer));
			delim_lj->children.push_back(std::move(outer_cp));

			PhysicalPlanner pp;
			pg_yaap::OptimizerPlanBundle bundle;
			bundle.physical_plan = pp.CreatePlan(
				std::move(delim_lj), nullptr, {}, /*verify_plan=*/true);
			assert(bundle.physical_plan && bundle.physical_plan.root != nullptr);
			const auto *phys_cp = static_cast<const PhysicalCrossProduct *>(
				bundle.physical_plan.root->children[1].get());
			assert(phys_cp != nullptr && phys_cp->type == PhysicalOperatorType::CROSS_PRODUCT);
			assert(phys_cp->build_left);
			assert(IsPhysicalDelimGateSubtree(phys_cp->children[0].get()));
			assert(!phys_cp->children[0]->children.empty());
			assert(phys_cp->children[0]->children[0]->type ==
			       (delim_card == 1
			            ? PhysicalOperatorType::CROSS_PRODUCT
			            : PhysicalOperatorType::HASH_JOIN));

			std::vector<RuntimeParamSpec> pspecs;
			auto frozen = pg_yaap::CompileOptimizerPlan(bundle, nullptr, pspecs);
			assert(!frozen.empty());
			const void *base = frozen.data();
			const uint32_t bytes = frozen.size();
			const auto *hdr = frozen.Header<pg_yaap::pipeline::CompiledPlanHeader>();
			const auto pipes = hdr->pipelines.ResolveSpan(base, bytes);
			const auto stages = hdr->stages.ResolveSpan(base, bytes);
			int32_t probe_pid = -1;
			int32_t inner_build_pid = -1;
			for (const auto &ps : pipes)
			{
				const auto &src = stages[ps.stage_offset];
				const auto &snk = stages[ps.stage_offset + ps.stage_count - 1u];
				if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				    src.body.seq_scan.relid == 13002u)
				{
					probe_pid = ps.pipeline_id;
				}
				else if (src.kind == pg_yaap::pipeline::OpKind::SEQ_SCAN &&
				         snk.kind == pg_yaap::pipeline::OpKind::HASH_JOIN &&
				         src.body.seq_scan.relid == 13003u)
				{
					inner_build_pid = ps.pipeline_id;
				}
			}
			assert(probe_pid >= 0 && inner_build_pid >= 0);
			const auto probe_gates =
				pipes[static_cast<uint32_t>(probe_pid)].gate_channels.ResolveSpan(base, bytes);
			int32_t gate_build_pid = -1;
			uint32_t cp_ch_id = pg_yaap::pipeline::kInvalidRuntimeId;
			for (const auto &ps : pipes)
			{
				const auto &snk = stages[ps.stage_offset + ps.stage_count - 1u];
				if (snk.kind == pg_yaap::pipeline::OpKind::CROSS_PRODUCT &&
				    std::find(probe_gates.begin(), probe_gates.end(),
				              snk.shared_channel_id) != probe_gates.end())
				{
					gate_build_pid = ps.pipeline_id;
					cp_ch_id = snk.shared_channel_id;
					break;
				}
			}
			assert(gate_build_pid >= 0 && cp_ch_id != pg_yaap::pipeline::kInvalidRuntimeId);
			const auto &inner_ps = pipes[static_cast<uint32_t>(inner_build_pid)];
			const auto deps = inner_ps.depends_on.ResolveSpan(base, bytes);
			const auto gates = inner_ps.gate_channels.ResolveSpan(base, bytes);
			assert(std::find(deps.begin(), deps.end(),
			                 static_cast<uint32_t>(gate_build_pid)) != deps.end());
			assert(std::find(gates.begin(), gates.end(), cp_ch_id) != gates.end());
		}
	}

	/* 2. P1-2: ParseDecimalStringScaled enforces PostgreSQL NUMERIC_DSCALE_MAX (16383)
	 *    and INT32_MAX / 2 exponent cap so over-wide fractional strings raise 22003
	 *    ("value overflows numeric format") matching PG numeric_in. */
	{
		auto parse_scaled0 = [](const std::string &txt, int64_t &out_i64, bool &ovf) {
			int8_t out_scale = 0;
			NumericWideInt out_wide = 0;
			bool out_is_wide = false;
			ovf = false;
			return ParseDecimalStringScaled(
				txt, /*target_scale=*/0, /*auto_scale=*/false,
				out_scale, out_i64, out_wide, out_is_wide, &ovf);
		};
		int64_t out = -1;
		bool ovf = false;

		/* raw_dscale = 16383 succeeds */
		const std::string ok_16383 = "0." + std::string(16382, '0') + "5e0";
		assert(parse_scaled0(ok_16383, out, ovf));
		assert(!ovf && out == 0);

		/* raw_dscale = 16384 and 32769 overflow numeric format */
		for (size_t zcnt : {size_t{16383}, size_t{32768}})
		{
			const std::string bad_frac = "0." + std::string(zcnt, '0') + "5e0";
			assert(!parse_scaled0(bad_frac, out, ovf));
			assert(ovf);
		}

		/* Negative exponent boundary: 5e-16383 ok, 5e-16384 overflows */
		assert(parse_scaled0("5e-16383", out, ovf) && !ovf && out == 0);
		assert(!parse_scaled0("5e-16384", out, ovf) && ovf);

		/* Exponent cap INT32_MAX / 2 = 1073741823 */
		assert(parse_scaled0("0e1073741823", out, ovf) && !ovf && out == 0);
		assert(!parse_scaled0("0e1073741824", out, ovf) && ovf);
		assert(!parse_scaled0("0e-1073741824", out, ovf) && ovf);
	}

	/* 3. P2-3: PropagateNonNullableProjectionConstants ground candidate filtering,
	 *    accurate `changed` reporting on in-place child folding, and multi-consumer
	 *    LogicalMaterializedCTE -> LogicalCTERef constant propagation. */
	{
		BoundFunction add_i32 = freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "+",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());

		/* (a) In-place child folding inside an opaque host function sets changed=true once,
		 *     then changed=false on the second pass (idempotent). */
		BoundFunction opaque_fn{};
		opaque_fn.provider = FunctionProviderKind::HOST_ADAPTER;
		opaque_fn.host_payload = {0x01};
		opaque_fn.signature.name = "opaque_host_fn";
		opaque_fn.signature.arg_types = {LogicalType::Integer()};
		opaque_fn.signature.return_type = LogicalType::Varchar();
		opaque_fn.properties.deterministic = true;
		opaque_fn.properties.default_null_behavior = true;

		auto sum_0_1 = std::make_unique<BoundFunctionExpression>("+", add_i32, LogicalType::Integer());
		sum_0_1->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(0)));
		sum_0_1->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
		auto outer_host = std::make_unique<BoundFunctionExpression>(
			"opaque_host_fn", opaque_fn, LogicalType::Varchar());
		outer_host->children.push_back(std::move(sum_0_1));

		auto proj_inplace = std::make_unique<LogicalProjection>(TableIndex{2});
		proj_inplace->output_names = {"s"};
		proj_inplace->expressions.push_back(std::move(outer_host));
		proj_inplace->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{1}));

		bool changed_pass1 = false;
		(void) PropagateNonNullableProjectionConstants(proj_inplace.get(), changed_pass1);
		assert(changed_pass1);
		assert(proj_inplace->expressions[0]->type == ExpressionType::BOUND_FUNCTION);
		const auto *folded_child =
			static_cast<const BoundFunctionExpression *>(proj_inplace->expressions[0].get())
				->children[0]
				.get();
		assert(folded_child != nullptr && folded_child->type == ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const BoundConstantExpression *>(folded_child)
		           ->val.Equals(Value::Integer(1)));

		bool changed_pass2 = false;
		(void) PropagateNonNullableProjectionConstants(proj_inplace.get(), changed_pass2);
		assert(!changed_pass2);

		/* (b) BOUND_PARAM and BOUND_SQL_VALUE are not ground constant fold candidates. */
		auto param_add = std::make_unique<BoundFunctionExpression>("+", add_i32, LogicalType::Integer());
		param_add->children.push_back(std::make_unique<BoundParamExpression>(
			1u, 23u, -1, 0u, "$1", LogicalType::Integer()));
		param_add->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
		auto proj_param = std::make_unique<LogicalProjection>(TableIndex{4});
		proj_param->output_names = {"p"};
		proj_param->expressions.push_back(std::move(param_add));
		proj_param->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{3}));
		bool changed_param = false;
		(void) PropagateNonNullableProjectionConstants(proj_param.get(), changed_param);
		assert(!changed_param);

		/* (c) 14-level multi-consumer LogicalMaterializedCTE -> LogicalCTERef chain
		 *     converges cleanly inside LogicalPlanner::Normalize(verify=true). */
		constexpr size_t kMatDepth = 14;
		size_t next_ti = 10;
		auto base_dummy = std::make_unique<LogicalDummyScan>(TableIndex{next_ti++});
		const size_t p0_ti = next_ti++;
		auto p0 = std::make_unique<LogicalProjection>(TableIndex{p0_ti});
		p0->output_names = {"v"};
		p0->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(0)));
		p0->children.push_back(std::move(base_dummy));

		/* Build bottom-up or top-down: in LogicalMaterializedCTE, children[0] is the
		 * producer of cte_ti, and children[1] is the consumer subtree referencing cte_ti. */
		struct MatLevelSpec {
			size_t cte_ti;
			size_t prod_proj_ti;
			std::unique_ptr<LogicalOperator> producer;
		};
		std::vector<MatLevelSpec> levels;
		levels.push_back(MatLevelSpec{next_ti++, p0_ti, std::move(p0)});

		for (size_t lvl = 1; lvl < kMatDepth; ++lvl)
		{
			const size_t prev_cte_ti = levels.back().cte_ti;
			const size_t ref_l_ti = next_ti++;
			const size_t ref_r_ti = next_ti++;
			auto ref_l = std::make_unique<LogicalCTERef>(
				TableIndex{ref_l_ti}, TableIndex{prev_cte_ti}, "cte");
			ref_l->output_names = {"v"};
			ref_l->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
			auto ref_r = std::make_unique<LogicalCTERef>(
				TableIndex{ref_r_ti}, TableIndex{prev_cte_ti}, "cte");
			ref_r->output_names = {"v"};
			ref_r->output_types = {ColumnTypeInfo{LogicalType::Integer()}};

			auto cp = std::make_unique<LogicalCrossProduct>();
			cp->children.push_back(std::move(ref_l));
			cp->children.push_back(std::move(ref_r));

			/* (ref_l.v - ref_r.v) + (ref_l.v + 1) => 0 + (lvl) = lvl */
			BoundFunction sub_i32 = freg.MakeNativeBoundFunction(
				NativeKernelId::kSubI32Checked, "-",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
			auto diff = std::make_unique<BoundFunctionExpression>("-", sub_i32, LogicalType::Integer());
			diff->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{ref_l_ti}, ProjectionIndex{0}},
				"l", "v", LogicalType::Integer()));
			diff->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{ref_r_ti}, ProjectionIndex{0}},
				"r", "v", LogicalType::Integer()));

			auto inc = std::make_unique<BoundFunctionExpression>("+", add_i32, LogicalType::Integer());
			inc->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{ref_l_ti}, ProjectionIndex{0}},
				"l", "v", LogicalType::Integer()));
			inc->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));

			auto step_expr = std::make_unique<BoundFunctionExpression>("+", add_i32, LogicalType::Integer());
			step_expr->children.push_back(std::move(diff));
			step_expr->children.push_back(std::move(inc));

			const size_t prod_ti = next_ti++;
			auto prod_proj = std::make_unique<LogicalProjection>(TableIndex{prod_ti});
			prod_proj->output_names = {"v"};
			prod_proj->expressions.push_back(std::move(step_expr));
			prod_proj->children.push_back(std::move(cp));

			levels.push_back(MatLevelSpec{next_ti++, prod_ti, std::move(prod_proj)});
		}

		/* Final consumer of levels.back() */
		const size_t last_cte_ti = levels.back().cte_ti;
		const size_t final_ref_l_ti = next_ti++;
		const size_t final_ref_r_ti = next_ti++;
		auto final_l = std::make_unique<LogicalCTERef>(
			TableIndex{final_ref_l_ti}, TableIndex{last_cte_ti}, "cte");
		final_l->output_names = {"v"};
		final_l->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
		auto final_r = std::make_unique<LogicalCTERef>(
			TableIndex{final_ref_r_ti}, TableIndex{last_cte_ti}, "cte");
		final_r->output_names = {"v"};
		final_r->output_types = {ColumnTypeInfo{LogicalType::Integer()}};
		auto final_cp = std::make_unique<LogicalCrossProduct>();
		final_cp->children.push_back(std::move(final_l));
		final_cp->children.push_back(std::move(final_r));

		auto final_add = std::make_unique<BoundFunctionExpression>("+", add_i32, LogicalType::Integer());
		final_add->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{final_ref_l_ti}, ProjectionIndex{0}},
			"l", "v", LogicalType::Integer()));
		final_add->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1)));
		const size_t root_proj_ti = next_ti++;
		auto consumer_tree = std::make_unique<LogicalProjection>(TableIndex{root_proj_ti});
		consumer_tree->output_names = {"v"};
		consumer_tree->expressions.push_back(std::move(final_add));
		consumer_tree->children.push_back(std::move(final_cp));

		std::unique_ptr<LogicalOperator> nested_mat = std::move(consumer_tree);
		for (size_t idx = levels.size(); idx-- > 0;)
		{
			auto &lv = levels[idx];
			auto mat = std::make_unique<LogicalMaterializedCTE>(TableIndex{lv.cte_ti}, "cte");
			mat->output_names = {"v"};
			mat->output_bindings = {ColumnBinding{TableIndex{lv.prod_proj_ti}, ProjectionIndex{0}}};
			mat->children.push_back(std::move(lv.producer));
			mat->children.push_back(std::move(nested_mat));
			nested_mat = std::move(mat);
		}

		LogicalPlanner mat_planner(nullptr, /*verify=*/true);
		auto norm_mat = mat_planner.Normalize(std::move(nested_mat));
		assert(norm_mat != nullptr);
		const LogicalOperator *leaf_cons = norm_mat.get();
		while (leaf_cons && leaf_cons->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE)
			leaf_cons = leaf_cons->children[1].get();
		assert(leaf_cons != nullptr && leaf_cons->type == LogicalOperatorType::LOGICAL_PROJECTION);
		const auto *final_proj = static_cast<const LogicalProjection *>(leaf_cons);
		assert(final_proj->expressions.size() == 1 &&
		       final_proj->expressions[0]->type == ExpressionType::BOUND_CONSTANT);
		assert(static_cast<const BoundConstantExpression *>(final_proj->expressions[0].get())
		           ->val.Equals(Value::Integer(static_cast<int32_t>(kMatDepth))));
	}

	/* 4. P2-5: EstimatePhysicalOperatorCost accuracy for 0-row VALUES_SCAN, LIMIT 0,
	 *    build_left joins, and MATERIALIZED_CTE startup barrier. */
	{
		PhysicalValuesScan empty_op(
			TableIndex{1}, std::vector<std::string>{}, std::vector<ColumnTypeInfo>{},
			std::vector<ProjectionIndex>{}, std::vector<std::vector<Expression *>>{}, 0);
		const PhysicalPlanCost empty_cost = EstimatePhysicalOperatorCost(&empty_op);
		assert(empty_cost.startup == 0.0 && empty_cost.total == 0.01);

		auto make_phys_scan = [](size_t tid, size_t rows) {
			return std::make_unique<PhysicalTableScan>(
				TableIndex{tid}, static_cast<unsigned int>(14000u + tid), "cost_t",
				std::vector<ColumnTypeInfo>{}, std::vector<ProjectionIndex>{},
				std::vector<Expression *>{}, rows);
		};

		/* LIMIT 0 has frac = 0.0 -> total floors to 0.01 instead of charging child scan rows */
		BoundConstantExpression lim_zero(Value::Bigint(0, "0"));
		PhysicalLimit lim0(&lim_zero, nullptr, /*estimated_cardinality=*/0);
		lim0.children.push_back(make_phys_scan(1, 100000));
		const PhysicalPlanCost lim0_cost = EstimatePhysicalOperatorCost(&lim0);
		assert(lim0_cost.startup == 0.0 && lim0_cost.total == 0.01);

		/* build_left=true charges small left child (10 rows) into startup instead of huge right probe (100000 rows) */
		auto hj_bl = std::make_unique<PhysicalHashJoin>(
			JoinType::INNER, std::vector<Expression *>{}, 10);
		hj_bl->build_side = PhysicalJoinBuildSide::BUILD_LEFT;
		assert(hj_bl->BuildLeft());
		hj_bl->children.push_back(make_phys_scan(2, 10));
		hj_bl->children.push_back(make_phys_scan(3, 100000));
		const PhysicalPlanCost hj_bl_cost = EstimatePhysicalOperatorCost(hj_bl.get());
		assert(hj_bl_cost.startup < 1.0);
		assert(hj_bl_cost.total > 400.0);

		/* MATERIALIZED_CTE charges producer total into startup */
		PhysicalMaterializedCTE mat_cte(
			TableIndex{4}, "mcte", std::vector<ColumnBinding>{}, 10);
		mat_cte.children.push_back(make_phys_scan(5, 50000));
		mat_cte.children.push_back(std::make_unique<PhysicalCTEScan>(
			TableIndex{6}, TableIndex{4}, "mcte", 10));
		const PhysicalPlanCost prod_only = EstimatePhysicalOperatorCost(mat_cte.children[0].get());
		const PhysicalPlanCost mat_cost = EstimatePhysicalOperatorCost(&mat_cte);
		assert(mat_cost.startup >= prod_only.total);
		assert(mat_cost.total > mat_cost.startup);
	}

	/* 5. PR #351 review: IsWindowSumAvgSupportedArgType accepts VARNUMERIC so strict
	 *    unconstrained NUMERIC window SUM/AVG executes on YAAP instead of falling back. */
	{
		assert(IsWindowSumAvgSupportedArgType(LogicalType::VarNumeric()));
		assert(IsWindowSumAvgSupportedArgType(LogicalType::Decimal(38, 10)));
		assert(!IsWindowSumAvgSupportedArgType(LogicalType::Varchar()));
	}
}

void
TestDepgifyBatch5ThinBinderAndOptimizerLowering()
{
	using namespace yaap;
	const auto &freg = FunctionRegistry::Instance();

	auto make_get = [](size_t tid, const char *name, size_t ncols = 2, size_t card = 64) {
		auto g = std::make_unique<LogicalGet>(
			TableIndex{tid}, static_cast<unsigned int>(15000u + tid), name);
		g->SetBaseCardinality(card);
		g->estimated_cardinality = card;
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(ColumnTypeInfo{LogicalType::Integer()});
			g->projected_columns.push_back(ProjectionIndex{c});
		}
		return g;
	};

	/* 1. ConstantNullFolding:
	 *    (a) kStrSubstring(vcol, 1, 3) = 'a_b' -> kStrLike(vcol, 'a\_b%');
	 *    (b) NULL + (SELECT 1) folds to NULL, whereas NULL + (SELECT 1/0) and
	 *        NULL + (SELECT c0 FROM multi_row_t) preserve runtime errors. */
	{
		const LogicalType vlt = LogicalType::Varchar(0, LogicalType::kFullCaps);
		BoundFunction substr_bf = freg.MakeNativeBoundFunction(
			NativeKernelId::kStrSubstring, "substring",
			{vlt, LogicalType::Integer(), LogicalType::Integer()}, vlt);
		auto substr_fn = std::make_unique<BoundFunctionExpression>("substring", substr_bf, vlt);
		substr_fn->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "t", "s", vlt));
		substr_fn->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
		substr_fn->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(3, "3")));

		BoundFunction eq_str_bf = freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpStrEqNe, "=",
			{vlt, vlt}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ));
		std::unique_ptr<Expression> eq_expr =
			std::make_unique<BoundFunctionExpression>("=", eq_str_bf, LogicalType::Boolean());
		static_cast<BoundFunctionExpression *>(eq_expr.get())->children.push_back(std::move(substr_fn));
		static_cast<BoundFunctionExpression *>(eq_expr.get())->children.push_back(
			std::make_unique<BoundConstantExpression>(Value::Varchar("a_b", vlt)));

		FoldConstantNullExpr(eq_expr, /*in_filter_truth_context=*/true);
		assert(eq_expr != nullptr && eq_expr->type == ExpressionType::BOUND_FUNCTION);
		const auto *like_fn = static_cast<const BoundFunctionExpression *>(eq_expr.get());
		assert(like_fn->bound_fn.IsNative() &&
		       like_fn->bound_fn.native_kernel_id == NativeKernelId::kStrLike);
		assert(like_fn->children.size() == 2 &&
		       like_fn->children[1]->type == ExpressionType::BOUND_CONSTANT);
		const auto *pat_c = static_cast<const BoundConstantExpression *>(like_fn->children[1].get());
		const std::string &pat_str = pat_c->val.HasRawBytes() ? pat_c->val.GetRawBytes() : pat_c->Text();
		assert(pat_str == "a\\_b%");

		BoundFunction add_bf = freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "+",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		BoundFunction div_bf = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "/",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());

		/* Safe 1-row scalar subquery folds NULL + (SELECT 1) -> NULL */
		{
			auto sq_safe = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
			sq_safe->return_type = LogicalType::Integer();
			auto sp = std::make_unique<LogicalProjection>(TableIndex{2});
			sp->output_names = {"one"};
			sp->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
			sp->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{1}));
			sq_safe->subquery_plan = std::move(sp);

			std::unique_ptr<Expression> add_safe =
				std::make_unique<BoundFunctionExpression>("+", add_bf, LogicalType::Integer());
			static_cast<BoundFunctionExpression *>(add_safe.get())->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())));
			static_cast<BoundFunctionExpression *>(add_safe.get())->children.push_back(std::move(sq_safe));
			FoldConstantNullExpr(add_safe, false);
			assert(add_safe != nullptr && add_safe->type == ExpressionType::BOUND_CONSTANT);
			assert(static_cast<const BoundConstantExpression *>(add_safe.get())->IsNull());
		}

		/* Throwing 1-row scalar subquery NULL + (SELECT 1/0) must NOT fold to NULL */
		{
			auto sq_throw = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
			sq_throw->return_type = LogicalType::Integer();
			auto div0 = std::make_unique<BoundFunctionExpression>("/", div_bf, LogicalType::Integer());
			div0->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
			div0->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(0, "0")));
			auto sp = std::make_unique<LogicalProjection>(TableIndex{2});
			sp->output_names = {"bad"};
			sp->expressions.push_back(std::move(div0));
			sp->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{1}));
			sq_throw->subquery_plan = std::move(sp);

			std::unique_ptr<Expression> add_throw =
				std::make_unique<BoundFunctionExpression>("+", add_bf, LogicalType::Integer());
			static_cast<BoundFunctionExpression *>(add_throw.get())->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())));
			static_cast<BoundFunctionExpression *>(add_throw.get())->children.push_back(std::move(sq_throw));
			FoldConstantNullExpr(add_throw, false);
			assert(add_throw != nullptr && add_throw->type == ExpressionType::BOUND_FUNCTION);
		}

		/* Multi-row scalar subquery NULL + (SELECT c0 FROM t) must NOT fold away SQLSTATE 21000 */
		{
			auto sq_multi = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
			sq_multi->return_type = LogicalType::Integer();
			sq_multi->subquery_plan = make_get(1, "multi_t", 1, 16);

			std::unique_ptr<Expression> add_multi =
				std::make_unique<BoundFunctionExpression>("+", add_bf, LogicalType::Integer());
			static_cast<BoundFunctionExpression *>(add_multi.get())->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())));
			static_cast<BoundFunctionExpression *>(add_multi.get())->children.push_back(std::move(sq_multi));
			FoldConstantNullExpr(add_multi, false);
			assert(add_multi != nullptr && add_multi->type == ExpressionType::BOUND_FUNCTION);
		}
	}

	/* 2. LowerSubqueriesInPlan:
	 *    Positional root LogicalOrder -> LogicalDistinct (`SELECT DISTINCT a FROM t ORDER BY a + (SELECT 1)`)
	 *    and BoundLetExpression with subquery binding preserve root schema and verify at Executable level. */
	{
		BoundFunction add_bf = freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "+",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());

		auto base = make_get(1, "pos_t", 1, 32);
		auto dist = std::make_unique<LogicalDistinct>();
		dist->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
			"pos_t", "pos_t_c0", LogicalType::Integer()));
		dist->children.push_back(std::move(base));

		auto sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
		sq->return_type = LogicalType::Integer();
		auto sq_proj = std::make_unique<LogicalProjection>(TableIndex{3});
		sq_proj->output_names = {"one"};
		sq_proj->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
		sq_proj->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{2}));
		sq->subquery_plan = std::move(sq_proj);

		std::vector<std::unique_ptr<Expression>> let_bindings;
		let_bindings.push_back(std::move(sq));
		auto let_add = std::make_unique<BoundFunctionExpression>("+", add_bf, LogicalType::Integer());
		let_add->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
			"pos_t", "pos_t_c0", LogicalType::Integer()));
		let_add->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{4}, ProjectionIndex{0}},
			"$let", "b0", LogicalType::Integer()));
		auto let_expr = std::make_unique<BoundLetExpression>(
			TableIndex{4}, std::move(let_bindings), std::move(let_add), LogicalType::Integer());

		auto ord = std::make_unique<LogicalOrder>();
		ord->orders.push_back(OrderByNode{std::move(let_expr), true, false});
		ord->children.push_back(std::move(dist));

		LogicalPlanner planner(nullptr, /*verify=*/true);
		auto norm = planner.Normalize(std::move(ord));
		assert(norm != nullptr);
		LogicalPlanVerifyOptions exec_opts{};
		exec_opts.level = InvariantLevel::Executable;
		VerifyLogicalPlan(*norm, "batch5_positional_order_subquery_let", exec_opts);
		const auto root_schema = CaptureLogicalRootSchema(*norm);
		assert(root_schema.IsKnown() && root_schema.types.size() == 1);
	}

	/* 3. LowerGroupingSetsInPlan:
	 *    GROUPING SETS ((c0, c1), (c0), ()) + GROUPING(c0, c1) lowers cleanly and verifies. */
	{
		const auto cnt_fn = AggregateRegistry::Instance().Resolve(
			"count", {}, true, LogicalType::Bigint());
		auto base = make_get(1, "gs_t", 2, 100);
		auto agg = std::make_unique<LogicalAggregate>(TableIndex{2}, TableIndex{3});
		agg->grouping_func_index = TableIndex{4};
		agg->group_names = {"g0", "g1"};
		agg->groups.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "gs_t", "gs_t_c0", LogicalType::Integer()));
		agg->groups.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{1}}, "gs_t", "gs_t_c1", LogicalType::Integer()));
		agg->aggregate_names = {"cnt"};
		agg->expressions.push_back(std::make_unique<BoundAggregateExpression>(
			"count", cnt_fn, false, LogicalType::Bigint()));
		agg->grouping_sets = {{0, 1}, {0}, {}};
		agg->grouping_functions = {{0, 1}};
		agg->children.push_back(std::move(base));

		auto proj = std::make_unique<LogicalProjection>(TableIndex{5});
		proj->output_names = {"g0", "g1", "cnt", "gmask"};
		proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{2}, ProjectionIndex{0}}, "grp", "g0", LogicalType::Integer()));
		proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{2}, ProjectionIndex{1}}, "grp", "g1", LogicalType::Integer()));
		proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{3}, ProjectionIndex{0}}, "agg", "cnt", LogicalType::Bigint()));
		proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{4}, ProjectionIndex{0}}, "gfn", "grouping", LogicalType::Integer()));
		proj->children.push_back(std::move(agg));

		LogicalPlanner planner(nullptr, /*verify=*/true);
		auto norm = planner.Normalize(std::move(proj));
		assert(norm != nullptr);
		LogicalPlanVerifyOptions exec_opts{};
		exec_opts.level = InvariantLevel::Executable;
		VerifyLogicalPlan(*norm, "batch5_grouping_sets_lowering", exec_opts);
	}

	/* 4. LowerAlgebraicConstructsInPlan & Batch 5 review regressions:
	 *    (a) 0-group, 0-agg LogicalAggregate lowers to LogicalDummyScan;
	 *    (b) INTERSECT ALL lowers to null-safe JOIN_INNER + LogicalExpandRows;
	 *    (c) DISTINCT ON lowers to ROW_NUMBER() LogicalWindow (rank_limit=1) + LogicalFilter. */
	{
		/* (a1) Safe input -> LogicalDummyScan */
		auto safe_agg = std::make_unique<LogicalAggregate>(TableIndex{2}, TableIndex{3});
		safe_agg->children.push_back(make_get(1, "bare_safe", 1, 16));
		auto safe_proj = std::make_unique<LogicalProjection>(TableIndex{4});
		safe_proj->output_names = {"one"};
		safe_proj->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
		safe_proj->children.push_back(std::move(safe_agg));

		size_t next_tid = 10;
		std::unique_ptr<LogicalOperator> safe_plan = std::move(safe_proj);
		LowerAlgebraicConstructsInPlan(safe_plan, next_tid);
		assert(safe_plan && safe_plan->children.size() == 1 &&
		       safe_plan->children[0]->type == LogicalOperatorType::LOGICAL_DUMMY);

		/* (a2) Dead throwing input under 0-group 0-agg aggregate -> LogicalDummyScan */
		BoundFunction div_bf = freg.MakeNativeBoundFunction(
			NativeKernelId::kDivI32Checked, "/",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		auto throw_get = make_get(1, "bare_throw", 1, 16);
		auto div_e = std::make_unique<BoundFunctionExpression>("/", div_bf, LogicalType::Integer());
		div_e->children.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(100, "100")));
		div_e->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "bare_throw", "bare_throw_c0", LogicalType::Integer()));
		throw_get->filters.push_back(MakeBoundComparison(
			">", std::move(div_e), std::make_unique<BoundConstantExpression>(Value::Integer(0, "0"))));

		auto throw_agg = std::make_unique<LogicalAggregate>(TableIndex{2}, TableIndex{3});
		throw_agg->children.push_back(std::move(throw_get));
		auto throw_proj = std::make_unique<LogicalProjection>(TableIndex{4});
		throw_proj->output_names = {"one"};
		throw_proj->expressions.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
		throw_proj->children.push_back(std::move(throw_agg));

		std::unique_ptr<LogicalOperator> throw_plan = std::move(throw_proj);
		LowerAlgebraicConstructsInPlan(throw_plan, next_tid);
		assert(throw_plan && throw_plan->children.size() == 1 &&
		       throw_plan->children[0]->type == LogicalOperatorType::LOGICAL_DUMMY);

		/* (b) INTERSECT ALL */
		auto isect = std::make_unique<LogicalSetOperation>(
			TableIndex{20}, SetOperationType::INTERSECT, /*all=*/true);
		isect->output_names = {"k"};
		isect->output_types = {LogicalType::Integer()};
		isect->children.push_back(make_get(18, "il", 1, 32));
		isect->children.push_back(make_get(19, "ir", 1, 32));

		LogicalPlanner planner(nullptr, /*verify=*/true);
		auto norm_isect = planner.Normalize(std::move(isect));
		assert(norm_isect != nullptr);
		LogicalPlanVerifyOptions exec_opts{};
		exec_opts.level = InvariantLevel::Executable;
		VerifyLogicalPlan(*norm_isect, "batch5_intersect_all_lowering", exec_opts);

		/* (c) DISTINCT ON */
		auto dist_base = make_get(30, "don_t", 2, 64);
		auto dist_on = std::make_unique<LogicalDistinct>();
		dist_on->is_distinct_on = true;
		dist_on->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "don_t", "don_t_c0", LogicalType::Integer()));
		dist_on->distinct_on_orders.push_back(OrderByNode{
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "don_t", "don_t_c0", LogicalType::Integer()),
			true, false});
		dist_on->distinct_on_orders.push_back(OrderByNode{
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{30}, ProjectionIndex{1}}, "don_t", "don_t_c1", LogicalType::Integer()),
			false, true});
		dist_on->children.push_back(std::move(dist_base));

		auto norm_don = planner.Normalize(std::move(dist_on));
		assert(norm_don != nullptr);
		VerifyLogicalPlan(*norm_don, "batch5_distinct_on_lowering", exec_opts);
		const auto don_schema = CaptureLogicalRootSchema(*norm_don);
		assert(don_schema.IsKnown() && don_schema.types.size() == 2);

		/* (c2) DISTINCT ON with scalar subquery in partition key */
		BoundFunction add_bf = freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "+",
			{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
		auto don_sq_base = make_get(40, "don_sq_t", 2, 64);
		auto don_sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
		don_sq->return_type = LogicalType::Integer();
		auto don_sq_proj = std::make_unique<LogicalProjection>(TableIndex{42});
		don_sq_proj->output_names = {"one"};
		don_sq_proj->expressions.push_back(
			std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
		don_sq_proj->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{41}));
		don_sq->subquery_plan = std::move(don_sq_proj);

		auto don_part_add = std::make_unique<BoundFunctionExpression>("+", add_bf, LogicalType::Integer());
		don_part_add->children.push_back(std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{40}, ProjectionIndex{0}},
			"don_sq_t", "don_sq_t_c0", LogicalType::Integer()));
		don_part_add->children.push_back(std::move(don_sq));

		auto dist_on_sq = std::make_unique<LogicalDistinct>();
		dist_on_sq->is_distinct_on = true;
		dist_on_sq->expressions.push_back(std::move(don_part_add));
		dist_on_sq->children.push_back(std::move(don_sq_base));

		auto norm_don_sq = planner.Normalize(std::move(dist_on_sq));
		assert(norm_don_sq != nullptr);
		VerifyLogicalPlan(*norm_don_sq, "batch5_distinct_on_subquery_lowering", exec_opts);
		const auto don_sq_schema = CaptureLogicalRootSchema(*norm_don_sq);
		assert(don_sq_schema.IsKnown() && don_sq_schema.types.size() == 2);

		/* (d) BoundLetExpression whose binding AND body both hold live BoundSubqueryExpressions
		 *     (e.g. NULLIF((SELECT c0 LIMIT 1), (SELECT NULL))) folds and lowers in-place
		 *     without cloning live BoundSubqueryExpression::subquery_plan. */
		auto nl_outer = make_get(50, "nl_t", 1, 16);
		auto nl_sq_a = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
		nl_sq_a->return_type = LogicalType::Integer();
		auto nl_lim_a = std::make_unique<LogicalLimit>();
		nl_lim_a->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(1, "1"));
		nl_lim_a->children.push_back(make_get(51, "nl_a", 1, 4));
		nl_sq_a->subquery_plan = std::move(nl_lim_a);

		auto nl_sq_b = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
		nl_sq_b->return_type = LogicalType::Integer();
		auto nl_proj_b = std::make_unique<LogicalProjection>(TableIndex{53});
		nl_proj_b->output_names = {"nil"};
		nl_proj_b->expressions.push_back(
			std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer())));
		nl_proj_b->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{52}));
		nl_sq_b->subquery_plan = std::move(nl_proj_b);

		std::vector<std::unique_ptr<Expression>> nl_let_bindings;
		nl_let_bindings.push_back(std::move(nl_sq_a));
		auto nl_case = std::make_unique<BoundCaseExpression>(LogicalType::Integer());
		nl_case->case_checks.push_back(CaseCheck{
			MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{54}, ProjectionIndex{0}},
					"let", "a", LogicalType::Integer()),
				std::move(nl_sq_b)),
			std::make_unique<BoundConstantExpression>(Value::Null(LogicalType::Integer()))});
		nl_case->else_expr = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{54}, ProjectionIndex{0}},
			"let", "a", LogicalType::Integer());

		auto nl_let = std::make_unique<BoundLetExpression>(
			TableIndex{54}, std::move(nl_let_bindings), std::move(nl_case), LogicalType::Integer());
		auto nl_root = std::make_unique<LogicalProjection>(TableIndex{55});
		nl_root->output_names = {"v"};
		nl_root->expressions.push_back(std::move(nl_let));
		nl_root->children.push_back(std::move(nl_outer));

		auto norm_nl = planner.Normalize(std::move(nl_root));
		assert(norm_nl != nullptr);
		VerifyLogicalPlan(*norm_nl, "batch5_nullif_dual_subquery_let", exec_opts);

		/* (e) Alpha-equivalence of BoundLetExpression and BoundSubqueryExpression across
		 *     distinct bind-time TableIndex / inner_output_bindings (e.g. GROUP BY vs SELECT). */
		auto make_alpha_let = [](size_t let_tid, size_t body_proj_idx = 0) {
			auto sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
			sq->return_type = LogicalType::Integer();
			sq->subplan_semantic_key = "subq_max_rv";
			std::vector<std::unique_ptr<Expression>> lb;
			lb.push_back(std::move(sq));
			lb.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(205, "205")));
			auto body = MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{let_tid}, ProjectionIndex{body_proj_idx}},
					"$let", "b", LogicalType::Integer()),
				std::make_unique<BoundConstantExpression>(Value::Integer(205, "205")));
			return std::make_unique<BoundLetExpression>(
				TableIndex{let_tid}, std::move(lb), std::move(body), LogicalType::Boolean());
		};
		auto let_t71 = make_alpha_let(71, 0);
		auto let_t72 = make_alpha_let(72, 0);
		auto let_bad = make_alpha_let(72, 1);
		assert(let_t71->Equals(*let_t72));
		assert(let_t71->Hash() == let_t72->Hash());
		assert(SerializeExpression(let_t71.get()) == SerializeExpression(let_t72.get()));
		assert(!let_t71->Equals(*let_bad));
		assert(SerializeExpression(let_t71.get()) != SerializeExpression(let_bad.get()));

		auto make_alpha_any = [](size_t inner_tid, size_t inner_proj_idx = 0) {
			auto sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::ANY);
			sq->return_type = LogicalType::Boolean();
			sq->subplan_semantic_key = "subq_any_k";
			sq->inner_output_bindings = {
				ColumnBinding{TableIndex{inner_tid}, ProjectionIndex{0}},
				ColumnBinding{TableIndex{inner_tid}, ProjectionIndex{1}}};
			sq->children.push_back(MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
					"outer", "k", LogicalType::Integer()),
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{inner_tid}, ProjectionIndex{inner_proj_idx}},
					"inner", "k", LogicalType::Integer())));
			return sq;
		};
		auto any_t81 = make_alpha_any(81, 0);
		auto any_t82 = make_alpha_any(82, 0);
		auto any_bad = make_alpha_any(82, 1);
		assert(any_t81->Equals(*any_t82));
		assert(any_t81->Hash() == any_t82->Hash());
		assert(!any_t81->Equals(*any_bad));

		/* (f) ANY subquery over positional LogicalOrder -> LogicalDistinct with an inner
		 *     scalar subquery in ORDER BY remaps testexpr (subquery->children[0]) and
		 *     inner_output_bindings when RestorePositionalOutputsIfNeeded wraps the subplan
		 *     in a new LogicalProjection, plus pure BoundLet condition expansion. */
		for (bool in_where : {true, false})
		{
			auto any_outer = make_get(90, "any_out", 1, 16);
			auto any_inner = make_get(91, "any_in", 1, 16);
			auto any_dist = std::make_unique<LogicalDistinct>();
			any_dist->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{91}, ProjectionIndex{0}},
				"any_in", "any_in_c0", LogicalType::Integer()));
			any_dist->children.push_back(std::move(any_inner));

			auto ord_sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
			ord_sq->return_type = LogicalType::Integer();
			auto ord_sq_proj = std::make_unique<LogicalProjection>(TableIndex{93});
			ord_sq_proj->output_names = {"one"};
			ord_sq_proj->expressions.push_back(
				std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
			ord_sq_proj->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{92}));
			ord_sq->subquery_plan = std::move(ord_sq_proj);

			auto ord_add = std::make_unique<BoundFunctionExpression>("+", add_bf, LogicalType::Integer());
			ord_add->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{91}, ProjectionIndex{0}},
				"any_in", "any_in_c0", LogicalType::Integer()));
			ord_add->children.push_back(std::move(ord_sq));
			auto any_ord = std::make_unique<LogicalOrder>();
			any_ord->orders.push_back(OrderByNode{std::move(ord_add), true, false});
			any_ord->children.push_back(std::move(any_dist));

			auto any_sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::ANY);
			any_sq->return_type = LogicalType::Boolean();
			any_sq->inner_output_bindings = {ColumnBinding{TableIndex{91}, ProjectionIndex{0}}};
			/* Wrap comparison testexpr in a pure BoundLetExpression to exercise both
			 * RestorePositionalOutputsIfNeeded remapping and BuildDependentJoin Let expansion. */
			std::vector<std::unique_ptr<Expression>> cond_let_b;
			cond_let_b.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{90}, ProjectionIndex{0}},
				"any_out", "any_out_c0", LogicalType::Integer()));
			auto cond_eq = MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{94}, ProjectionIndex{0}},
					"$let", "lhs", LogicalType::Integer()),
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{91}, ProjectionIndex{0}},
					"any_in", "any_in_c0", LogicalType::Integer()));
			any_sq->children.push_back(std::make_unique<BoundLetExpression>(
				TableIndex{94}, std::move(cond_let_b), std::move(cond_eq), LogicalType::Boolean()));
			any_sq->subquery_plan = std::move(any_ord);

			std::unique_ptr<LogicalOperator> any_root;
			if (in_where)
			{
				auto flt = std::make_unique<LogicalFilter>();
				flt->expressions.push_back(std::move(any_sq));
				flt->children.push_back(std::move(any_outer));
				auto out_p = std::make_unique<LogicalProjection>(TableIndex{95});
				out_p->output_names = {"c0"};
				out_p->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{90}, ProjectionIndex{0}},
					"any_out", "any_out_c0", LogicalType::Integer()));
				out_p->children.push_back(std::move(flt));
				any_root = std::move(out_p);
			}
			else
			{
				auto out_p = std::make_unique<LogicalProjection>(TableIndex{95});
				out_p->output_names = {"m"};
				out_p->expressions.push_back(std::move(any_sq));
				out_p->children.push_back(std::move(any_outer));
				any_root = std::move(out_p);
			}

			auto norm_any = planner.Normalize(std::move(any_root));
			assert(norm_any != nullptr);
			VerifyLogicalPlan(*norm_any, "batch5_any_positional_remap_and_let_cond", exec_opts);
		}

		/* (g) Correlated EXISTS (both SELECT mark-join and WHERE semi-join) over 0-group/0-agg
		 *     bare-HAVING and all-empty GROUPING SETS ((), ()) clears stale outer correlation
		 *     and avoids orphaned LogicalMaterializedCTE producers. */
		for (bool use_gsets : {false, true})
		{
			for (bool in_select : {true, false})
			{
				auto ex_outer = make_get(100, "ex_out", 1, 16);
				auto ex_inner = make_get(101, "ex_in", 1, 16);
				auto corr_flt = std::make_unique<LogicalFilter>();
				corr_flt->expressions.push_back(MakeBoundComparison(
					"=",
					std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{101}, ProjectionIndex{0}},
						"ex_in", "ex_in_c0", LogicalType::Integer()),
					std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{100}, ProjectionIndex{0}},
						"ex_out", "ex_out_c0", LogicalType::Integer())));
				corr_flt->children.push_back(std::move(ex_inner));

				auto ex_agg = std::make_unique<LogicalAggregate>(TableIndex{102}, TableIndex{103});
				if (use_gsets)
					ex_agg->grouping_sets = {{}, {}};
				ex_agg->children.push_back(std::move(corr_flt));

				auto ex_sub_proj = std::make_unique<LogicalProjection>(TableIndex{104});
				ex_sub_proj->output_names = {"one"};
				ex_sub_proj->expressions.push_back(
					std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));
				ex_sub_proj->children.push_back(std::move(ex_agg));

				auto ex_sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::EXISTS);
				ex_sq->return_type = LogicalType::Boolean();
				ex_sq->subquery_plan = std::move(ex_sub_proj);

				std::unique_ptr<LogicalOperator> ex_root;
				if (in_select)
				{
					auto out_p = std::make_unique<LogicalProjection>(TableIndex{105});
					out_p->output_names = {"flag"};
					out_p->expressions.push_back(std::move(ex_sq));
					out_p->children.push_back(std::move(ex_outer));
					ex_root = std::move(out_p);
				}
				else
				{
					auto flt = std::make_unique<LogicalFilter>();
					flt->expressions.push_back(std::move(ex_sq));
					flt->children.push_back(std::move(ex_outer));
					auto out_p = std::make_unique<LogicalProjection>(TableIndex{105});
					out_p->output_names = {"c0"};
					out_p->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{100}, ProjectionIndex{0}},
						"ex_out", "ex_out_c0", LogicalType::Integer()));
					out_p->children.push_back(std::move(flt));
					ex_root = std::move(out_p);
				}

				auto norm_ex = planner.Normalize(std::move(ex_root));
				assert(norm_ex != nullptr);
				VerifyLogicalPlan(*norm_ex, "batch5_corr_exists_empty_agg_gsets", exec_opts);
			}
		}

		/* (h) Multi-use BoundLetExpression rejects truly volatile bindings (avoiding duplicate
		 *     evaluation of random()/nextval()) while allowing single-use volatile bindings
		 *     and multi-use BoundParamExpression / BoundSqlValueExpression bindings. */
		{
			BoundFunction vol_fn{};
			vol_fn.provider = FunctionProviderKind::HOST_ADAPTER;
			vol_fn.host_payload = {0x42};
			vol_fn.signature.name = "volatile_rand_i32";
			vol_fn.signature.return_type = LogicalType::Integer();
			vol_fn.properties.deterministic = false;
			vol_fn.properties.default_null_behavior = true;

			auto make_vol_let_plan = [&](bool multi_use, bool use_param_instead) {
				std::vector<std::unique_ptr<Expression>> lb;
				if (use_param_instead)
				{
					lb.push_back(std::make_unique<BoundParamExpression>(
						1u, 23u, -1, 0u, "$1", LogicalType::Integer()));
				}
				else
				{
					lb.push_back(std::make_unique<BoundFunctionExpression>(
						"volatile_rand_i32", vol_fn, LogicalType::Integer()));
				}
				std::unique_ptr<Expression> body;
				if (multi_use)
				{
					auto sum2 = std::make_unique<BoundFunctionExpression>(
						"+", add_bf, LogicalType::Integer());
					sum2->children.push_back(std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{111}, ProjectionIndex{0}},
						"$let", "v", LogicalType::Integer()));
					sum2->children.push_back(std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{111}, ProjectionIndex{0}},
						"$let", "v", LogicalType::Integer()));
					body = std::move(sum2);
				}
				else
				{
					body = std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{111}, ProjectionIndex{0}},
						"$let", "v", LogicalType::Integer());
				}
				auto let_e = std::make_unique<BoundLetExpression>(
					TableIndex{111}, std::move(lb), std::move(body), LogicalType::Integer());
				auto p = std::make_unique<LogicalProjection>(TableIndex{112});
				p->output_names = {"r"};
				p->expressions.push_back(std::move(let_e));
				p->children.push_back(make_get(110, "vol_t", 1, 8));
				return p;
			};

			bool rejected_multi_vol = false;
			try
			{
				(void) planner.Normalize(make_vol_let_plan(/*multi_use=*/true, /*use_param_instead=*/false));
			}
			catch (const UnsupportedQueryException &)
			{
				rejected_multi_vol = true;
			}
			assert(rejected_multi_vol);

			auto ok_single_vol = planner.Normalize(
				make_vol_let_plan(/*multi_use=*/false, /*use_param_instead=*/false));
			assert(ok_single_vol != nullptr);
			VerifyLogicalPlan(*ok_single_vol, "batch5_single_use_volatile_let", exec_opts);

			auto ok_multi_param = planner.Normalize(
				make_vol_let_plan(/*multi_use=*/true, /*use_param_instead=*/true));
			assert(ok_multi_param != nullptr);
			VerifyLogicalPlan(*ok_multi_param, "batch5_multi_use_param_let", exec_opts);
		}

		/* (i) Regression for #366 / #367: BoundCastExpression(kCastReinterpret,
		 *     unconstrained BPCHAR) wrapping a BoundLetExpression whose return_type
		 *     matches its BPCHAR(10) body (from RelabelType / CollateExpr over
		 *     NULLIF(subquery, NULL)) must preserve the root output BPCHAR type across
		 *     both constant-null folding and subquery lowering. */
		{
			const LogicalType bpchar_unconstrained =
				LogicalType::Bpchar(0, 100u, LogicalType::kFullCaps);
			const LogicalType bpchar10 =
				LogicalType::Bpchar(10, 100u, LogicalType::kFullCaps);
			const BoundFunction reinterp_bpchar = freg.MakeNativeBoundFunction(
				NativeKernelId::kCastReinterpret, "cast",
				{bpchar10}, bpchar_unconstrained);

			auto make_bpchar_get = [&](size_t tid, const std::string &name) {
				auto g = std::make_unique<LogicalGet>(
					TableIndex{tid}, static_cast<uint32_t>(9800 + tid), name);
				g->estimated_cardinality = 4;
				g->output_names = {"p_brand"};
				g->output_types = {ColumnTypeInfo{bpchar10}};
				g->projected_columns = {ProjectionIndex{0}};
				return g;
			};

			/* Case 1: BoundLet binding is a scalar subquery (lowered via LowerSubqueriesInPlan). */
			{
				auto sub_get = make_bpchar_get(120, "bp_part");
				auto sub_proj = std::make_unique<LogicalProjection>(TableIndex{121});
				sub_proj->output_names = {"p_brand"};
				sub_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{120}, ProjectionIndex{0}},
					"bp_part", "p_brand", bpchar10));
				sub_proj->children.push_back(std::move(sub_get));

				auto sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
				sq->return_type = bpchar10;
				sq->subquery_plan = std::move(sub_proj);

				std::vector<std::unique_ptr<Expression>> lb;
				lb.push_back(std::move(sq));
				auto body = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{122}, ProjectionIndex{0}},
					"let", "a", bpchar10);
				auto let_e = std::make_unique<BoundLetExpression>(
					TableIndex{122}, std::move(lb), std::move(body));
				assert(let_e->return_type.ExactEquals(bpchar10));
				auto cast_e = std::make_unique<BoundCastExpression>(
					std::move(let_e), bpchar_unconstrained, reinterp_bpchar, /*try_cast=*/false);

				auto root_p = std::make_unique<LogicalProjection>(TableIndex{123});
				root_p->output_names = {"c0"};
				root_p->expressions.push_back(std::move(cast_e));
				root_p->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{124}));

				auto norm = planner.Normalize(std::move(root_p));
				assert(norm != nullptr);
				VerifyLogicalPlan(*norm, "ss53165_366_let_subquery_bpchar_typmod", exec_opts);
				const LogicalRootSchema out_schema = CaptureLogicalRootSchema(*norm);
				assert(out_schema.types.size() == 1);
				assert(out_schema.types[0].id == LogicalTypeId::BPCHAR);
				assert(out_schema.types[0].fixed_byte_len == 0);
			}

			/* Case 2: BoundLet binding is a column ref (inlined via FoldConstantNullExpressionsInPlan). */
			{
				std::vector<std::unique_ptr<Expression>> lb;
				lb.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{125}, ProjectionIndex{0}},
					"bp_reg", "p_brand", bpchar10));
				auto body = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{126}, ProjectionIndex{0}},
					"let", "a", bpchar10);
				auto let_e = std::make_unique<BoundLetExpression>(
					TableIndex{126}, std::move(lb), std::move(body));
				assert(let_e->return_type.ExactEquals(bpchar10));
				auto cast_e = std::make_unique<BoundCastExpression>(
					std::move(let_e), bpchar_unconstrained, reinterp_bpchar, /*try_cast=*/false);

				auto root_p = std::make_unique<LogicalProjection>(TableIndex{127});
				root_p->output_names = {"c0"};
				root_p->expressions.push_back(std::move(cast_e));
				root_p->children.push_back(make_bpchar_get(125, "bp_reg"));

				auto norm = planner.Normalize(std::move(root_p));
				assert(norm != nullptr);
				VerifyLogicalPlan(*norm, "ss53165_367_let_fold_bpchar_typmod", exec_opts);
				const LogicalRootSchema out_schema = CaptureLogicalRootSchema(*norm);
				assert(out_schema.types.size() == 1);
				assert(out_schema.types[0].id == LogicalTypeId::BPCHAR);
				assert(out_schema.types[0].fixed_byte_len == 0);
			}
		}
	}
}

void
TestPostPr375DepgifyAuditFixes()
{
	using namespace yaap;
	const auto &freg = FunctionRegistry::Instance();

	auto make_get = [](size_t tid, const char *name, size_t ncols = 2, size_t card = 64,
					   LogicalType col_lt = LogicalType::Integer()) {
		auto g = std::make_unique<LogicalGet>(
			TableIndex{tid}, static_cast<unsigned int>(19000u + tid), name);
		g->SetBaseCardinality(card);
		g->estimated_cardinality = card;
		for (size_t c = 0; c < ncols; ++c)
		{
			g->output_names.push_back(std::string(name) + "_c" + std::to_string(c));
			g->output_types.push_back(ColumnTypeInfo{col_lt});
			g->projected_columns.push_back(ProjectionIndex{c});
		}
		return g;
	};

	auto make_native_eq = [&](size_t l_tid, size_t l_col, size_t r_tid, size_t r_col,
							  LogicalType lt = LogicalType::Integer()) {
		auto eq = MakeBoundComparison(
			"=",
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{l_tid}, ProjectionIndex{l_col}}, "l", "c", lt),
			std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{r_tid}, ProjectionIndex{r_col}}, "r", "c", lt));
		if (lt.id == LogicalTypeId::INTEGER)
		{
			eq->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "=",
				{lt, lt}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ));
		}
		return eq;
	};

	/* 1. Item 1: ColumnStats::stats_sample_rows & IsSampleNdvSaturated() eliminate
	 *    hardcoded 30,000 PG sample assumptions in EstimatePreJoinGroupCount and
	 *    EstimateCompositeJoinDivisor. */
	{
		ColumnStats cs{};
		cs.SetHasCatalogStats();
		cs.base_cardinality = 60000000ULL;
		cs.base_distinct_count = 50000ULL;
		cs.distinct.distinct_count = 50000ULL;
		cs.filtered_distinct_count = 50000ULL;
		/* Without stats_sample_rows populated (0), optimizer never invents a 30,000 ceiling. */
		assert(cs.stats_sample_rows == 0);
		assert(!cs.IsSampleNdvSaturated());

		/* With default STATISTICS 100 (30,000 sample rows), 50,000 > 30,000 is sample-saturated. */
		cs.stats_sample_rows = 30000ULL;
		assert(cs.IsSampleNdvSaturated());

		/* With ALTER TABLE ... SET STATISTICS 5000 (1,500,000 sample rows), 50,000 <= 1,500,000
		 * is an unsaturated true low-cardinality column! */
		cs.stats_sample_rows = 1500000ULL;
		assert(!cs.IsSampleNdvSaturated());

		ColumnStats domain_cs{};
		domain_cs.SetHasCatalogStats();
		domain_cs.base_cardinality = 15000000ULL;
		domain_cs.base_distinct_count = 15000000ULL;
		domain_cs.distinct.distinct_count = 15000000ULL;
		domain_cs.filtered_distinct_count = 15000000ULL;
		domain_cs.stats_sample_rows = 30000ULL;

		/* Saturated (30K sample): expands NDV to joined PK domain (capped by input rows). */
		ColumnStats sat_fk = cs;
		sat_fk.stats_sample_rows = 30000ULL;
		const size_t sat_groups =
			RelationStatisticsHelper::EstimatePreJoinGroupCount(15000000ULL, sat_fk, domain_cs);
		assert(sat_groups > 5000000ULL);

		/* Unsaturated (1.5M sample): trusts catalog NDV (~50,000) instead of inflating to 15M! */
		const size_t unsat_groups =
			RelationStatisticsHelper::EstimatePreJoinGroupCount(15000000ULL, cs, domain_cs);
		assert(unsat_groups <= 50000ULL);

		/* Composite join divisor respects explicit left_sample_rows / right_sample_rows
		 * on filtered asymmetric FK (base NDV 40K) <-> PK (base NDV 1M) composite keys. */
		JoinKeyStats k0{};
		k0.left_distinct = 4000ULL;
		k0.right_distinct = 10000ULL;
		k0.left_base_distinct = 40000ULL;
		k0.right_base_distinct = 1000000ULL;
		k0.left_base_cardinality = 10000000ULL;
		k0.right_base_cardinality = 10000000ULL;
		k0.left_table_index = 1;
		k0.right_table_index = 2;
		k0.left_sample_rows = 30000ULL;
		k0.right_sample_rows = 30000ULL;
		JoinKeyStats k1 = k0;
		k1.left_distinct = 10ULL;
		k1.right_distinct = 10ULL;
		k1.left_base_distinct = 10ULL;
		k1.right_base_distinct = 10ULL;

		const double div_saturated =
			RelationStatisticsHelper::EstimateCompositeJoinDivisor(
				{k0, k1}, 10000000ULL, 10000000ULL);
		k0.left_sample_rows = 1500000ULL;
		k0.right_sample_rows = 1500000ULL;
		const double div_unsaturated =
			RelationStatisticsHelper::EstimateCompositeJoinDivisor(
				{k0, k1}, 10000000ULL, 10000000ULL);
		assert(div_saturated > div_unsaturated * 10.0);
	}

	/* 2. Item 2: LogicalPlanVerifier strictly enforces BoundLetExpression
	 *    let->return_type.ExactEquals(let->body->return_type), and in-place rewrites
	 *    keep let->return_type synchronized. */
	{
		const LogicalType bpchar_unconstrained =
			LogicalType::Bpchar(0, 100u, LogicalType::kFullCaps);
		const LogicalType bpchar10 =
			LogicalType::Bpchar(10, 100u, LogicalType::kFullCaps);

		std::vector<std::unique_ptr<Expression>> bad_lb;
		bad_lb.push_back(std::make_unique<BoundConstantExpression>(
			Value::Varchar("Brand#12  ", bpchar10)));
		auto bad_body = std::make_unique<BoundColumnRefExpression>(
			ColumnBinding{TableIndex{201}, ProjectionIndex{0}}, "$let", "b0", bpchar10);
		auto bad_let = std::make_unique<BoundLetExpression>(
			TableIndex{201}, std::move(bad_lb), std::move(bad_body), bpchar_unconstrained);
		/* Explicitly violate invariant after construction to ensure verifier catches any drift. */
		bad_let->return_type = bpchar_unconstrained;

		auto bad_proj = std::make_unique<LogicalProjection>(TableIndex{202});
		bad_proj->output_names = {"c0"};
		bad_proj->expressions.push_back(std::move(bad_let));
		bad_proj->children.push_back(std::make_unique<LogicalDummyScan>(TableIndex{200}));

		bool caught_mismatch = false;
		try
		{
			VerifyLogicalPlan(*bad_proj, "let_return_type_mismatch_must_fail");
		}
		catch (const InternalPlanInvariantException &)
		{
			caught_mismatch = true;
		}
		assert(caught_mismatch);
	}

	/* 3. Item 3a: PushInnerJoinsBelowLeftJoins pushes a selective INNER JOIN with a
	 *    throwing equi-join expression (checked integer addition) below an unfiltered
	 *    LEFT JOIN (which preserves all rows of A), while holding it above a filtered
	 *    LEFT JOIN (`WHERE b.c1 IS NULL`) that excludes rows of A (matching DuckDB). */
	{
		auto build_lj_ij = [&](bool with_anti_filter, bool throwing_ij_cond) {
			auto tbl_a = make_get(1, "lj_a", 2, 10000);
			auto tbl_b = make_get(2, "lj_b", 2, 5000);
			auto tbl_c = make_get(3, "ij_c", 2, 3);

			auto lj = std::make_unique<LogicalComparisonJoin>(JOIN_LEFT);
			lj->estimated_cardinality = 10000;
			lj->conditions.push_back(make_native_eq(1, 0, 2, 0));
			lj->children.push_back(std::move(tbl_a));
			lj->children.push_back(std::move(tbl_b));

			std::unique_ptr<LogicalOperator> lhs_op = std::move(lj);
			if (with_anti_filter)
			{
				auto b_is_null = std::make_unique<BoundFunctionExpression>("is_null");
				b_is_null->return_type = LogicalType::Boolean();
				b_is_null->bound_fn = freg.MakeNativeBoundFunction(
					NativeKernelId::kIsNull, "is_null",
					{LogicalType::Integer()}, LogicalType::Boolean());
				b_is_null->children.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{2}, ProjectionIndex{1}},
					"lj_b", "lj_b_c1", LogicalType::Integer()));

				auto anti_flt = std::make_unique<LogicalFilter>();
				anti_flt->estimated_cardinality = 5000;
				anti_flt->expressions.push_back(std::move(b_is_null));
				anti_flt->children.push_back(std::move(lhs_op));
				lhs_op = std::move(anti_flt);
			}

			std::unique_ptr<Expression> ij_cond;
			if (throwing_ij_cond)
			{
				BoundFunction add_checked = freg.MakeNativeBoundFunction(
					NativeKernelId::kAddI32Checked, "+",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
				assert(add_checked.properties.can_throw_on_active_row);
				auto a_plus_1 = std::make_unique<BoundFunctionExpression>(
					"+", add_checked, LogicalType::Integer());
				a_plus_1->children.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{0}},
					"lj_a", "lj_a_c0", LogicalType::Integer()));
				a_plus_1->children.push_back(
					std::make_unique<BoundConstantExpression>(Value::Integer(1, "1")));

				auto throwing_eq = MakeBoundComparison(
					"=", std::move(a_plus_1),
					std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{3}, ProjectionIndex{0}},
						"ij_c", "ij_c_c0", LogicalType::Integer()));
				throwing_eq->bound_fn = freg.MakeNativeBoundFunction(
					NativeKernelId::kCmpI32, "=",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
					KernelBindData::Cmp(CmpKind::EQ));
				ij_cond = std::move(throwing_eq);
			}
			else
			{
				ij_cond = make_native_eq(1, 0, 3, 0);
			}

			auto top_ij = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
			top_ij->estimated_cardinality = 3;
			top_ij->conditions.push_back(make_native_eq(1, 0, 3, 0));
			if (throwing_ij_cond)
				top_ij->conditions.push_back(std::move(ij_cond));
			top_ij->children.push_back(std::move(lhs_op));
			top_ij->children.push_back(std::move(tbl_c));
			return top_ij;
		};

		JoinOrderOptimizer joo(nullptr);

		/* Unfiltered LEFT JOIN + throwing INNER JOIN -> pushes INNER below LEFT */
		auto pushed_unfiltered = joo.Optimize(build_lj_ij(/*with_anti_filter=*/false, /*throwing_ij_cond=*/true));
		assert(pushed_unfiltered != nullptr);
		VerifyLogicalPlan(*pushed_unfiltered, "push_throwing_inner_below_unfiltered_left_join");
		assert(pushed_unfiltered->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const LogicalComparisonJoin *>(pushed_unfiltered.get())->join_type == JOIN_LEFT);

		/* Filtered LEFT JOIN + non-throwing INNER JOIN -> pushes INNER below LEFT */
		auto pushed_safe_anti = joo.Optimize(build_lj_ij(/*with_anti_filter=*/true, /*throwing_ij_cond=*/false));
		assert(pushed_safe_anti != nullptr);
		VerifyLogicalPlan(*pushed_safe_anti, "push_safe_inner_below_filtered_left_join");
		assert(pushed_safe_anti->type == LogicalOperatorType::LOGICAL_FILTER);
		assert(static_cast<const LogicalComparisonJoin *>(pushed_safe_anti->children[0].get())->join_type == JOIN_LEFT);

		/* Filtered LEFT JOIN + throwing INNER JOIN -> stays above filtered LEFT JOIN (DuckDB == PG) */
		auto held_throwing_anti = joo.Optimize(build_lj_ij(/*with_anti_filter=*/true, /*throwing_ij_cond=*/true));
		assert(held_throwing_anti != nullptr);
		VerifyLogicalPlan(*held_throwing_anti, "hold_throwing_inner_above_filtered_left_join");
		assert(held_throwing_anti->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		assert(static_cast<const LogicalComparisonJoin *>(held_throwing_anti.get())->join_type == JOIN_INNER);
	}

	/* 4. Item 3b: ExpressionUsesOnlyInjectiveEqualityColumns & generalized set-op
	 *    FilterPushdown push arbitrary deterministic non-throwing predicates over
	 *    congruence-preserving types into INTERSECT/EXCEPT joins while holding back
	 *    representation-sensitive predicates on FLOAT/BPCHAR/VARNUMERIC/INTERVAL and
	 *    any throwing predicate. */
	{
		auto col_of = [](LogicalType lt) {
			return std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "s", "c0", lt);
		};
		assert(ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::Integer()).get()));
		assert(ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::Bigint()).get()));
		assert(ExpressionUsesOnlyInjectiveEqualityColumns(
			col_of(LogicalType::Varchar(0, LogicalType::kFullCaps)).get()));
		assert(ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::Decimal(12, 2)).get()));
		assert(ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::Date()).get()));
		assert(ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::Uuid()).get()));

		assert(!ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::Double()).get()));
		assert(!ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::Real()).get()));
		assert(!ExpressionUsesOnlyInjectiveEqualityColumns(
			col_of(LogicalType::Bpchar(8, 100u, LogicalType::kFullCaps)).get()));
		assert(!ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::VarNumeric()).get()));
		assert(!ExpressionUsesOnlyInjectiveEqualityColumns(col_of(LogicalType::Interval()).get()));
		assert(!ExpressionUsesOnlyInjectiveEqualityColumns(
			col_of(LogicalType::Varchar(999u, kCapPassThroughSafe)).get()));

		FilterPushdown fp;
		const LogicalType vlt = LogicalType::Varchar(0, LogicalType::kFullCaps);

		/* (a) LIKE + COALESCE on VARCHAR/INTEGER pushes below set-op JOIN_ANTI (null_keys_match=true). */
		{
			auto setop_join = std::make_unique<LogicalComparisonJoin>(JOIN_ANTI);
			setop_join->null_keys_match = true;
			setop_join->conditions.push_back(make_native_eq(1, 0, 2, 0, vlt));
			setop_join->children.push_back(make_get(1, "setop_l", 1, 100, vlt));
			setop_join->children.push_back(make_get(2, "setop_r", 1, 100, vlt));

			BoundFunction like_bf = freg.MakeNativeBoundFunction(
				NativeKernelId::kStrLike, "~~",
				{vlt, vlt}, LogicalType::Boolean());
			auto like_fn = std::make_unique<BoundFunctionExpression>("~~", like_bf, LogicalType::Boolean());
			like_fn->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "setop_l", "c0", vlt));
			like_fn->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Varchar("abc%", vlt)));

			auto flt = std::make_unique<LogicalFilter>();
			flt->expressions.push_back(std::move(like_fn));
			flt->children.push_back(std::move(setop_join));

			auto pushed = fp.Optimize(std::move(flt));
			assert(pushed != nullptr &&
			       pushed->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
			assert(pushed->children[0]->type == LogicalOperatorType::LOGICAL_FILTER ||
			       (pushed->children[0]->type == LogicalOperatorType::LOGICAL_GET &&
			        static_cast<const LogicalGet *>(pushed->children[0].get())->filters.size() == 1));

			/* Dangling escape pattern 'abc\' can throw 22025 -> must NOT be marked non-throwing. */
			auto bad_like = std::make_unique<BoundFunctionExpression>("~~", like_bf, LogicalType::Boolean());
			bad_like->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "setop_l", "c0", vlt));
			bad_like->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Varchar("abc\\", vlt)));
			assert(!IsGuaranteedNonThrowingOptimizerExpr(bad_like.get()));
		}

		/* (b) Representation-sensitive non-leaf predicate on DOUBLE (`COALESCE(d, 1.0) = 0.0`
		 *     or `CASE`) stays above set-op join, while leaf `d > 0.0` pushes cleanly. */
		{
			const LogicalType dlt = LogicalType::Double();
			auto make_double_setop = [&]() {
				auto sj = std::make_unique<LogicalComparisonJoin>(JOIN_SEMI);
				sj->null_keys_match = true;
				sj->conditions.push_back(make_native_eq(1, 0, 2, 0, dlt));
				sj->children.push_back(make_get(1, "dbl_l", 1, 100, dlt));
				sj->children.push_back(make_get(2, "dbl_r", 1, 100, dlt));
				return sj;
			};

			auto case_d = std::make_unique<BoundCaseExpression>(LogicalType::Boolean());
			auto eq0 = MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "dbl_l", "c0", dlt),
				std::make_unique<BoundConstantExpression>(Value::Double(0.0)));
			eq0->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, "=",
				{dlt, dlt}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::EQ));
			case_d->case_checks.push_back(CaseCheck{
				std::move(eq0),
				std::make_unique<BoundConstantExpression>(Value::Boolean(true, "true"))});
			case_d->else_expr =
				std::make_unique<BoundConstantExpression>(Value::Boolean(false, "false"));

			auto flt_hold = std::make_unique<LogicalFilter>();
			flt_hold->expressions.push_back(std::move(case_d));
			flt_hold->children.push_back(make_double_setop());
			auto held = fp.Optimize(std::move(flt_hold));
			assert(held != nullptr && held->type == LogicalOperatorType::LOGICAL_FILTER);

			auto gt0 = MakeBoundComparison(
				">",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "dbl_l", "c0", dlt),
				std::make_unique<BoundConstantExpression>(Value::Double(0.0)));
			gt0->bound_fn = freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, ">",
				{dlt, dlt}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::GT));
			auto flt_leaf = std::make_unique<LogicalFilter>();
			flt_leaf->expressions.push_back(std::move(gt0));
			flt_leaf->children.push_back(make_double_setop());
			auto leaf_pushed = fp.Optimize(std::move(flt_leaf));
			assert(leaf_pushed != nullptr &&
			       leaf_pushed->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		}
	}

	/* 5. Item 4 & Item 5: Host-neutral dsa_allocation.hpp geometry constants,
	 *    CloneSemanticKeyExpression, and CollectDefinedTablesInSubtree. */
	{
		static_assert(pg_yaap::kYaapShmemPageBytes == 4096u);
		static_assert(pg_yaap::kYaapShmemSegmentHeaderReserveBytes == 1280u);
		assert(pg_yaap::YaapDsaSafeAllocBytes(4096u) == 4096u);

		/* CloneSemanticKeyExpression preserves BoundSubqueryExpression metadata without
		 * cloning any attached subquery_plan. */
		auto sq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::ANY);
		sq->return_type = LogicalType::Boolean();
		sq->subplan_semantic_key = "sem_key_123";
		sq->empty_array_const =
			std::make_unique<BoundConstantExpression>(Value::Boolean(false, "false"));
		sq->inner_output_bindings = {ColumnBinding{TableIndex{77}, ProjectionIndex{0}}};
		sq->subquery_plan = make_get(77, "live_sq_tbl", 1, 8);
		sq->children.push_back(make_native_eq(1, 0, 77, 0));

		auto cloned = CloneSemanticKeyExpression(sq.get());
		assert(cloned != nullptr && cloned->type == ExpressionType::BOUND_SUBQUERY);
		const auto *cloned_sq = static_cast<const BoundSubqueryExpression *>(cloned.get());
		assert(cloned_sq->subquery_plan == nullptr);
		assert(sq->subquery_plan != nullptr);
		assert(cloned_sq->empty_array_const != nullptr &&
		       cloned_sq->empty_array_const.get() != sq->empty_array_const.get());
		assert(cloned_sq->subplan_semantic_key == "sem_key_123");
		assert(cloned_sq->inner_output_bindings == sq->inner_output_bindings);
		assert(cloned_sq->Equals(*sq));

		/* CollectDefinedTablesInSubtree gathers all operator-defined TableIndexes. */
		auto g = make_get(10, "def_g", 1, 8);
		auto agg = std::make_unique<LogicalAggregate>(TableIndex{11}, TableIndex{12});
		agg->grouping_func_index = TableIndex{13};
		agg->children.push_back(std::move(g));
		auto win = std::make_unique<LogicalWindow>(TableIndex{14});
		win->children.push_back(std::move(agg));
		auto mj = std::make_unique<LogicalComparisonJoin>(JOIN_MARK);
		mj->mark_index = TableIndex{15};
		mj->children.push_back(std::move(win));
		mj->children.push_back(make_get(16, "def_r", 1, 4));

		std::set<size_t> defs;
		CollectDefinedTablesInSubtree(mj.get(), defs);
		for (size_t expected_ti : {10ULL, 11ULL, 12ULL, 13ULL, 14ULL, 15ULL, 16ULL})
			assert(defs.count(expected_ti) == 1);
	}

	/* 6. Post-PR376 de-PG-ify & set-op pushdown invariants:
	 *    (a) Lowered EXCEPT (LogicalProjection -> LogicalDistinct -> JOIN_ANTI[null_keys_match])
	 *        keeps representation-sensitive predicates on INTERVAL/DOUBLE above LogicalDistinct
	 *        (never wedging them between LogicalDistinct and JOIN_ANTI), while pushing injective
	 *        INTEGER predicates all the way into the left scan.
	 *    (b) Lowered EXCEPT ALL (LogicalProjection -> LogicalExpandRows -> ... -> JOIN_LEFT[null_keys_match])
	 *        keeps throwing predicates above LogicalExpandRows (repeat_count == 0 safety) and
	 *        keeps representation-sensitive predicates above JOIN_LEFT.
	 *    (c) PhysicalJoinRuntimeFilter and PhysicalTopNDynamicFilterSpec identify target scans
	 *        via optimizer TableIndex + 0-based column index (with zero PG relid/attno in
	 *        src/optimizer/), disambiguating self-joins even when both scans share relid == 0. */
	{
		LogicalPlanner setop_planner(nullptr, /*verify=*/true);
		const LogicalType iv_lt = LogicalType::Interval();

		/* (6a) Lowered EXCEPT on INTERVAL with outer non-leaf predicate stays above LogicalDistinct */
		{
			auto exc = std::make_unique<LogicalSetOperation>(
				TableIndex{30}, SetOperationType::EXCEPT, /*all=*/false);
			exc->output_names = {"iv"};
			exc->output_types = {iv_lt};
			exc->children.push_back(make_get(21, "exc_l", 1, 16, iv_lt));
			exc->children.push_back(make_get(22, "exc_r", 1, 16, iv_lt));

			BoundFunction fake_extract{};
			fake_extract.provider = FunctionProviderKind::HOST_ADAPTER;
			fake_extract.host_payload = {0x42};
			fake_extract.signature.name = "extract_month_iv";
			fake_extract.signature.arg_types = {iv_lt};
			fake_extract.signature.return_type = LogicalType::Integer();
			fake_extract.properties.deterministic = true;
			fake_extract.properties.default_null_behavior = true;
			fake_extract.properties.can_throw_on_active_row = false;

			auto ext_call = std::make_unique<BoundFunctionExpression>(
				"extract_month_iv", fake_extract, LogicalType::Integer());
			ext_call->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{30}, ProjectionIndex{0}}, "u", "iv", iv_lt));
			auto eq_zero = MakeBoundComparison(
				"=", std::move(ext_call),
				std::make_unique<BoundConstantExpression>(Value::Integer(0)));

			auto outer_flt = std::make_unique<LogicalFilter>();
			outer_flt->expressions.push_back(std::move(eq_zero));
			outer_flt->children.push_back(std::move(exc));

			auto norm_exc = setop_planner.Normalize(std::move(outer_flt));
			LogicalOptimizer lopt(nullptr, nullptr, 0, /*verify_plan=*/true);
			auto opt_exc = lopt.Optimize(std::move(norm_exc));
			assert(opt_exc != nullptr);

			/* Walk down past any root projection: LogicalFilter MUST appear ABOVE LogicalDistinct,
			 * and LogicalDistinct's direct child MUST be JOIN_ANTI (no filter wedged in between). */
			const LogicalOperator *cur = opt_exc.get();
			bool saw_filter_above_distinct = false;
			const LogicalDistinct *found_distinct = nullptr;
			while (cur != nullptr && cur->children.size() == 1)
			{
				if (cur->type == LogicalOperatorType::LOGICAL_FILTER)
					saw_filter_above_distinct = true;
				if (cur->type == LogicalOperatorType::LOGICAL_DISTINCT)
				{
					found_distinct = static_cast<const LogicalDistinct *>(cur);
					break;
				}
				cur = cur->children[0].get();
			}
			assert(found_distinct != nullptr);
			assert(saw_filter_above_distinct);
			assert(found_distinct->children.size() == 1 &&
			       found_distinct->children[0]->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN);
		}

		/* (6b) Lowered EXCEPT ALL holds throwing filter above LogicalExpandRows, and holds
		 *      representation-sensitive filter above JOIN_LEFT[null_keys_match]. */
		{
			BoundFunction div_i32 = freg.MakeNativeBoundFunction(
				NativeKernelId::kDivI32Checked, "/",
				{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());

			auto exc_all = std::make_unique<LogicalSetOperation>(
				TableIndex{40}, SetOperationType::EXCEPT, /*all=*/true);
			exc_all->output_names = {"k"};
			exc_all->output_types = {LogicalType::Integer()};
			exc_all->children.push_back(make_get(31, "exca_l", 1, 16, LogicalType::Integer()));
			exc_all->children.push_back(make_get(32, "exca_r", 1, 16, LogicalType::Integer()));

			auto div_call = std::make_unique<BoundFunctionExpression>(
				"/", div_i32, LogicalType::Integer());
			div_call->children.push_back(
				std::make_unique<BoundConstantExpression>(Value::Integer(100)));
			div_call->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{40}, ProjectionIndex{0}},
				"u", "k", LogicalType::Integer()));
			auto gt_zero = MakeBoundComparison(
				">", std::move(div_call),
				std::make_unique<BoundConstantExpression>(Value::Integer(0)));

			auto outer_flt = std::make_unique<LogicalFilter>();
			outer_flt->expressions.push_back(std::move(gt_zero));
			outer_flt->children.push_back(std::move(exc_all));

			auto norm_exca = setop_planner.Normalize(std::move(outer_flt));
			LogicalOptimizer lopt(nullptr, nullptr, 0, /*verify_plan=*/true);
			auto opt_exca = lopt.Optimize(std::move(norm_exca));
			assert(opt_exca != nullptr);

			const LogicalOperator *cur = opt_exca.get();
			bool saw_filter_above_expand = false;
			bool found_expand = false;
			while (cur != nullptr && cur->children.size() == 1)
			{
				if (cur->type == LogicalOperatorType::LOGICAL_FILTER)
					saw_filter_above_expand = true;
				if (cur->type == LogicalOperatorType::LOGICAL_EXPAND_ROWS)
				{
					found_expand = true;
					break;
				}
				cur = cur->children[0].get();
			}
			assert(found_expand && saw_filter_above_expand);
		}

		/* (6c) Self-join with identical relid == 0 attaches runtime filter and TopN dynamic
		 *      filter strictly to the probe scan's TableIndex with 0-based col_idx -> 1-based attno. */
		{
			auto make_zero_relid_get = [](size_t tid, const char *name, size_t card) {
				auto g = std::make_unique<LogicalGet>(TableIndex{tid}, /*relid=*/0u, name);
				g->SetBaseCardinality(card);
				g->estimated_cardinality = card;
				g->output_names = {"c0", "c1"};
				g->output_types = {
					ColumnTypeInfo{LogicalType::Integer()},
					ColumnTypeInfo{LogicalType::Bigint()}};
				g->projected_columns = {ProjectionIndex{0}, ProjectionIndex{1}};
				return g;
			};

			auto probe_get = make_zero_relid_get(1, "self_probe", 50000);
			auto build_get = make_zero_relid_get(2, "self_build", 16);
			auto join_op = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
			join_op->conditions.push_back(MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{1}},
					"self_probe", "c1", LogicalType::Bigint()),
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{2}, ProjectionIndex{1}},
					"self_build", "c1", LogicalType::Bigint())));
			join_op->estimated_cardinality = 500;
			join_op->children.push_back(std::move(probe_get));
			join_op->children.push_back(std::move(build_get));

			auto ord = std::make_unique<LogicalOrder>();
			ord->orders.push_back(OrderByNode{
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{1}},
					"self_probe", "c1", LogicalType::Bigint()),
				/*ascending=*/true,
				/*nulls_first=*/false});
			ord->estimated_cardinality = 500;
			ord->children.push_back(std::move(join_op));

			auto lim = std::make_unique<LogicalLimit>();
			lim->limit_count = std::make_unique<BoundConstantExpression>(Value::Bigint(5));
			lim->estimated_cardinality = 5;
			lim->children.push_back(std::move(ord));

			auto proj = std::make_unique<LogicalProjection>(TableIndex{3});
			proj->output_names = {"k"};
			proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{1}},
				"self_probe", "c1", LogicalType::Bigint()));
			proj->estimated_cardinality = 5;
			proj->children.push_back(std::move(lim));

			PhysicalPlanner phys_planner;
			pg_yaap::OptimizerPlanBundle bundle{};
			bundle.physical_plan = phys_planner.CreatePlan(
				std::move(proj),
				/*access_path_provider=*/nullptr,
				core::TypeRegistry{},
				/*verify_plan=*/true,
				/*enable_join_runtime_filters=*/true);
			assert(bundle.physical_plan.root != nullptr);

			/* Find PhysicalTopN and PhysicalHashJoin in physical plan */
			const PhysicalTopN *found_topn = nullptr;
			const PhysicalHashJoin *found_hj = nullptr;
			auto walk_phys = [&](auto &self, const PhysicalOperator *op) -> void {
				if (!op)
					return;
				if (op->type == PhysicalOperatorType::TOP_N)
					found_topn = static_cast<const PhysicalTopN *>(op);
				if (op->type == PhysicalOperatorType::HASH_JOIN)
					found_hj = static_cast<const PhysicalHashJoin *>(op);
				for (const auto &ch : op->children)
					self(self, ch.get());
			};
			walk_phys(walk_phys, bundle.physical_plan.root.get());
			assert(found_topn != nullptr && found_hj != nullptr);
			assert(found_hj->runtime_filters.size() == 1);
			assert(found_hj->runtime_filters[0].has_target_scan);
			assert(found_hj->runtime_filters[0].target_scan_table_index == TableIndex{1});
			assert(found_hj->runtime_filters[0].target_scan_col_idx == 1u);

			assert(found_topn->dynamic_filter.kind == PhysicalTopNDynamicFilterKind::SCAN_BOUND);
			assert(found_topn->dynamic_filter.has_scan_pushdown);
			assert(found_topn->dynamic_filter.target_scan_table_index == TableIndex{1});
			assert(found_topn->dynamic_filter.target_scan_col_idx == 1u);

			std::vector<core::RuntimeParamSpec> param_specs;
			std::string fail_reason;
			auto frozen = pg_yaap::CompileOptimizerPlan(
				bundle, nullptr, param_specs, &fail_reason);
			assert(!frozen.empty());
			pg_yaap::VerifyCompiledPlanInvariants(frozen, /*expected_output_cols=*/1);

			const auto *hdr = frozen.Header<pg_yaap::pipeline::CompiledPlanHeader>();
			const auto *stages = hdr->stages.Resolve(hdr, hdr->total_bytes);
			size_t seq_scans_with_rf = 0;
			size_t seq_scans_without_rf = 0;
			for (uint32_t s = 0; s < hdr->num_stages; ++s)
			{
				if (stages[s].kind != pg_yaap::pipeline::OpKind::SEQ_SCAN)
					continue;
				const auto &ss = stages[s].body.seq_scan;
				if (ss.n_runtime_filters > 0)
				{
					assert(ss.n_runtime_filters == 1);
					assert(ss.runtime_filters[0].attno == 2u);
					assert(ss.topn_filter.enabled == 1u);
					assert(ss.topn_filter.attno == 2u);
					++seq_scans_with_rf;
				}
				else
				{
					assert(ss.topn_filter.enabled == 0u);
					++seq_scans_without_rf;
				}
			}
			assert(seq_scans_with_rf == 1 && seq_scans_without_rf == 1);
		}

		/* (7a) PR #376 review fix 1: Single-byte BPCHAR(1) StoragePhysicalType transitions
		 *      (INT8 "C" <-> STRING non-"C", and STRING non-"C" -> STRING "C" without
		 *      re-enabling kFlagBpcharSingleByte) preserve column-ref & BoundLet invariants. */
		{
			const LogicalType bp1_c_i8 =
				LogicalType::Bpchar(1, 0u, LogicalType::kFullCaps, /*single_byte_encoding=*/true);
			const LogicalType bp1_loc_str =
				LogicalType::Bpchar(1, 200u, core::kCapPassThroughSafe, /*single_byte_encoding=*/true);
			LogicalType bp1_c_str = bp1_c_i8;
			bp1_c_str.flags &= ~core::kFlagBpcharSingleByte;
			assert(bp1_c_i8.IsSingleByteChar() &&
			       bp1_c_i8.StoragePhysicalType() == core::PhysicalType::INT8);
			assert(!bp1_loc_str.IsSingleByteChar() &&
			       bp1_loc_str.StoragePhysicalType() == core::PhysicalType::STRING);
			assert(!bp1_c_str.IsSingleByteChar() &&
			       bp1_c_str.StoragePhysicalType() == core::PhysicalType::STRING &&
			       bp1_c_str.SupportsByteOrder());

			/* Direction 1: INT8 single-byte BPCHAR(1) ("C") -> STRING BPCHAR(1) (locale) via kChar1ByteToStr */
			{
				const BoundFunction char1_to_str = freg.MakeNativeBoundFunction(
					NativeKernelId::kChar1ByteToStr, "cast", {bp1_c_i8}, bp1_loc_str);

				auto g1 = make_get(130, "sb_c_tbl", 1, 8, bp1_c_i8);
				auto col_cast = std::make_unique<BoundCastExpression>(
					std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{130}, ProjectionIndex{0}},
						"sb_c_tbl", "sb_c_tbl_c0", bp1_c_i8),
					bp1_loc_str, char1_to_str, false);

				std::vector<std::unique_ptr<Expression>> lb;
				lb.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{130}, ProjectionIndex{0}},
					"sb_c_tbl", "sb_c_tbl_c0", bp1_c_i8));
				auto let_body = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{131}, ProjectionIndex{0}},
					"let", "a", bp1_c_i8);
				auto let_e = std::make_unique<BoundLetExpression>(
					TableIndex{131}, std::move(lb), std::move(let_body));
				auto let_cast = std::make_unique<BoundCastExpression>(
					std::move(let_e), bp1_loc_str, char1_to_str, false);

				auto proj = std::make_unique<LogicalProjection>(TableIndex{132});
				proj->output_names = {"c_col", "c_let"};
				proj->expressions.push_back(std::move(col_cast));
				proj->expressions.push_back(std::move(let_cast));
				proj->children.push_back(std::move(g1));

				LogicalPlanner lp(nullptr, /*verify=*/true);
				auto norm = lp.Normalize(std::move(proj));
				LogicalOptimizer lopt(nullptr, nullptr, 0, /*verify_plan=*/true);
				auto opt = lopt.Optimize(std::move(norm));
				assert(opt != nullptr);
				LogicalPlanVerifyOptions exec_opts{};
				exec_opts.level = InvariantLevel::Executable;
				VerifyLogicalPlan(*opt, "pr376_bpchar1_i8_to_str_collate", exec_opts);
				const LogicalRootSchema out_s = CaptureLogicalRootSchema(*opt);
				assert(out_s.types.size() == 2);
				assert(out_s.types[0].StoragePhysicalType() == core::PhysicalType::STRING);
				assert(out_s.types[1].StoragePhysicalType() == core::PhysicalType::STRING);
			}

			/* Direction 2: STRING BPCHAR(1) (locale) -> STRING BPCHAR(1) ("C", kFlagBpcharSingleByte cleared) */
			{
				const BoundFunction reinterp_c = freg.MakeNativeBoundFunction(
					NativeKernelId::kCastReinterpret, "cast", {bp1_loc_str}, bp1_c_str);

				auto g2 = make_get(135, "sb_loc_tbl", 1, 8, bp1_loc_str);
				auto col_ref = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{135}, ProjectionIndex{0}},
					"sb_loc_tbl", "sb_loc_tbl_c0", bp1_c_str);

				std::vector<std::unique_ptr<Expression>> lb;
				lb.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{135}, ProjectionIndex{0}},
					"sb_loc_tbl", "sb_loc_tbl_c0", bp1_loc_str));
				auto let_body = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{136}, ProjectionIndex{0}},
					"let", "a", bp1_loc_str);
				auto let_e = std::make_unique<BoundLetExpression>(
					TableIndex{136}, std::move(lb), std::move(let_body));
				auto let_cast = std::make_unique<BoundCastExpression>(
					std::move(let_e), bp1_c_str, reinterp_c, false);

				auto proj = std::make_unique<LogicalProjection>(TableIndex{137});
				proj->output_names = {"loc_col", "loc_let"};
				proj->expressions.push_back(std::move(col_ref));
				proj->expressions.push_back(std::move(let_cast));
				proj->children.push_back(std::move(g2));

				LogicalPlanner lp(nullptr, /*verify=*/true);
				auto norm = lp.Normalize(std::move(proj));
				LogicalOptimizer lopt(nullptr, nullptr, 0, /*verify_plan=*/true);
				auto opt = lopt.Optimize(std::move(norm));
				assert(opt != nullptr);
				LogicalPlanVerifyOptions exec_opts{};
				exec_opts.level = InvariantLevel::Executable;
				VerifyLogicalPlan(*opt, "pr376_bpchar1_str_to_c_str_collate", exec_opts);
				const LogicalRootSchema out_s = CaptureLogicalRootSchema(*opt);
				assert(out_s.types.size() == 2);
				assert(out_s.types[0].StoragePhysicalType() == core::PhysicalType::STRING);
				assert(out_s.types[1].StoragePhysicalType() == core::PhysicalType::STRING);
			}
		}

		/* (7b) PR #376 review fix 2: Mixed-typmod IN_LIST index scan key lowering preserves
		 *      each parameter's own typmod while keeping wider constants untruncated. */
		{
			struct ScopedHostOpsRestore {
				pg_yaap::ExecHostTypeOps prev = pg_yaap::GetExecHostTypeOps();
				~ScopedHostOpsRestore() { pg_yaap::RegisterExecHostTypeOps(prev); }
			} restore_ops;

			pg_yaap::ExecHostTypeOps mock_ops = pg_yaap::GetExecHostTypeOps();
			mock_ops.unpack_index_key_binding =
				[](const void *ptr, pg_yaap::HostIndexKeyBindingInfo &out) noexcept -> bool {
					if (!ptr)
						return false;
					out = *static_cast<const pg_yaap::HostIndexKeyBindingInfo *>(ptr);
					return true;
				};
			mock_ops.encode_index_key_const =
				[](const core::Value &val,
				   uint32_t /*rhs_oid*/,
				   int32_t rhs_tm,
				   int16_t /*typlen*/,
				   bool /*typbyval*/,
				   const core::TypeRegistry &,
				   bool &out_isnull,
				   uint64_t &out_inline,
				   core::CoreHostVector<uint8_t> &out_bytes) -> bool {
					out_isnull = val.IsNull();
					out_inline = 0;
					out_bytes.clear();
					if (out_isnull)
						return true;
					std::string s = val.HasRawBytes() ? val.GetRawBytes() : val.Text();
					/* Mirror bpcharin(22001): non-space chars beyond (rhs_tm - 4) fail,
					 * while shorter strings are blank-padded to (rhs_tm - 4). */
					if (rhs_tm >= 4)
					{
						const size_t max_len = static_cast<size_t>(rhs_tm - 4);
						if (s.size() > max_len)
							return false;
						if (s.size() < max_len)
							s.append(max_len - s.size(), ' ');
					}
					out_bytes.assign(reinterpret_cast<const uint8_t *>(s.data()),
					                 reinterpret_cast<const uint8_t *>(s.data()) + s.size());
					return true;
				};
			pg_yaap::RegisterExecHostTypeOps(mock_ops);

			const LogicalType bp8 = LogicalType::Bpchar(8, 0u, LogicalType::kFullCaps);
			const LogicalType bp2 = LogicalType::Bpchar(2, 0u, LogicalType::kFullCaps);
			const LogicalType bp6 = LogicalType::Bpchar(6, 0u, LogicalType::kFullCaps);
			const LogicalType bp_unc = LogicalType::Bpchar(0, 0u, LogicalType::kFullCaps);

			auto p1 = std::make_unique<BoundParamExpression>(1u, 1042u, 6, 0u, "$1", bp2);
			auto p2 = std::make_unique<BoundParamExpression>(2u, 1042u, 10, 0u, "$2", bp6);
			auto p3 = std::make_unique<BoundParamExpression>(3u, 1042u, -1, 0u, "$3", bp_unc);
			auto c6 = std::make_unique<BoundConstantExpression>(Value::Varchar("abcdef", bp6));

			auto host_bind = std::make_shared<pg_yaap::HostIndexKeyBindingInfo>();
			host_bind->strategy_num = 3;
			host_bind->op_func_oid = 1054u;
			host_bind->rhs_type_oid = 1042u;
			host_bind->rhs_typmod = -1; /* mixed IN_LIST: per-arg typmods differ */
			host_bind->rhs_typlen = -1;
			host_bind->rhs_typbyval = false;
			host_bind->rhs_typalign = 'i';
			host_bind->array_type_oid = 1014u;

			IndexScanKeyBound kb{};
			kb.kind = IndexKeyBoundKind::IN_LIST;
			kb.index_attno = 1;
			kb.table_col_idx = 0;
			kb.args = {p1.get(), p2.get(), p3.get(), c6.get()};
			kb.host_key_binding = host_bind;

			auto build_idx_bundle = [&]() {
				auto scan = std::make_unique<PhysicalTableScan>(
					TableIndex{1}, 19501u, "idx_bp_t",
					std::vector<ColumnTypeInfo>{ColumnTypeInfo{bp8}},
					std::vector<ProjectionIndex>{ProjectionIndex{0}},
					std::vector<Expression *>{}, 16);
				scan->outputs.push_back(PhysicalOperator::OutputColumn{
					ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "idx_bp_t", "ch", bp8});
				scan->access_path.method = TableAccessMethod::INDEX_SCAN;
				scan->access_path.index_id = 19502u;
				scan->access_path.estimated_heap_pages = 4;
				scan->access_path.estimated_index_rows = 4;
				scan->access_path.index_keys = {kb};
				pg_yaap::OptimizerPlanBundle b;
				b.physical_plan.root = std::move(scan);
				return b;
			};

			/* Generic parameterized lowering: each param slot retains its own host_type_mod,
			 * and the 6-byte constant 'abcdef' compiles cleanly without truncation failure. */
			{
				auto b = build_idx_bundle();
				std::vector<core::RuntimeParamSpec> pspecs;
				std::string reason;
				auto frozen = pg_yaap::CompileOptimizerPlan(b, nullptr, pspecs, &reason);
				assert(!frozen.empty());
				assert(pspecs.size() == 3);
				const auto *hdr = frozen.Header<pg_yaap::pipeline::CompiledPlanHeader>();
				const auto *stages = hdr->stages.Resolve(hdr, hdr->total_bytes);
				bool checked_idx = false;
				for (uint32_t s = 0; s < hdr->num_stages; ++s)
				{
					if (stages[s].kind != pg_yaap::pipeline::OpKind::INDEX_SCAN)
						continue;
					const auto keys =
						stages[s].body.index_scan.index_keys.ResolveSpan(hdr, hdr->total_bytes);
					assert(keys.size() == 1);
					const auto args = keys[0].args.ResolveSpan(hdr, hdr->total_bytes);
					assert(args.size() == 4);
					assert(args[0].param_slot == 0 && args[0].codec.host_type_mod == 6);
					assert(args[1].param_slot == 1 && args[1].codec.host_type_mod == 10);
					assert(args[2].param_slot == 2 && args[2].codec.host_type_mod == -1);
					assert(args[3].param_slot == UINT16_MAX && args[3].datum_len == 6u);
					checked_idx = true;
				}
				assert(checked_idx);
			}

			/* PreCompileOptimizerPlan preserves distinct RuntimeParamSpec::typmod entries,
			 * whereas forcing a narrow uniform rhs_typmod=6 rejects the wider 'abcdef' constant. */
			{
				auto b = build_idx_bundle();
				std::string reason;
				assert(pg_yaap::PreCompileOptimizerPlan(b, &reason));
				const auto cached_specs = pg_yaap::GetPrecompiledParamSpecs(b);
				assert(cached_specs.size() == 3);
				assert(cached_specs[0].typmod == 6);
				assert(cached_specs[1].typmod == 10);
				assert(cached_specs[2].typmod == -1);

				host_bind->rhs_typmod = 6; /* simulated old buggy first-element typmod */
				auto bad_b = build_idx_bundle();
				assert(!pg_yaap::PreCompileOptimizerPlan(bad_b, &reason));
				host_bind->rhs_typmod = -1;
			}
		}

		/* (7c) PR #376 review fix 3: ApplyJoinStatsPropagation preserves the true domain
		 *      base_distinct_count (and scaled filtered_distinct_count) when one join side
		 *      is sample-NDV-saturated, while taking min() when unsaturated. */
		{
			RelationStatisticsHelper helper(nullptr);

			auto run_join_prop = [&](size_t fk_base_ndv,
			                         size_t fk_filt_ndv,
			                         size_t fk_sample_rows,
			                         size_t pk_base_ndv) {
				RelationStats l_stats;
				l_stats.cardinality = 60000000ULL;
				l_stats.stats_initialized = true;
				ColumnStats lc{};
				lc.binding = ColumnBinding{TableIndex{1}, ProjectionIndex{0}};
				lc.SetHasCatalogStats();
				lc.base_cardinality = 60000000ULL;
				lc.base_table_index = 1;
				lc.distinct.distinct_count = fk_filt_ndv;
				lc.base_distinct_count = fk_base_ndv;
				lc.filtered_distinct_count = fk_filt_ndv;
				lc.stats_sample_rows = fk_sample_rows;
				l_stats.column_stats[MakeColumnBindingKey(lc.binding)] = lc;

				RelationStats r_stats;
				r_stats.cardinality = pk_base_ndv;
				r_stats.stats_initialized = true;
				ColumnStats rc{};
				rc.binding = ColumnBinding{TableIndex{2}, ProjectionIndex{0}};
				rc.SetHasCatalogStats();
				rc.base_cardinality = pk_base_ndv;
				rc.base_table_index = 2;
				rc.distinct.distinct_count = pk_base_ndv;
				rc.base_distinct_count = pk_base_ndv;
				rc.filtered_distinct_count = pk_base_ndv;
				rc.stats_sample_rows = 30000ULL;
				r_stats.column_stats[MakeColumnBindingKey(rc.binding)] = rc;

				auto eq = make_native_eq(1, 0, 2, 0);
				std::vector<Expression *> conds{eq.get()};
				const size_t joined_card = helper.EstimateJoinCardinality(l_stats, r_stats, conds);
				RelationStats combined = helper.CombineReorderableStats(l_stats, r_stats, joined_card);
				helper.ApplyJoinStatsPropagation(combined, l_stats, r_stats, conds, JOIN_INNER);
				return combined;
			};

			/* Unfiltered saturated FK (392,722 > 30,000 sample) JOIN PK (15,000,000):
			 * both base_distinct_count and filtered_distinct_count preserve 15,000,000. */
			const RelationStats sat_unfilt =
				run_join_prop(392722ULL, 392722ULL, 30000ULL, 15000000ULL);
			const auto &sat_lc =
				sat_unfilt.column_stats.at(MakeColumnBindingKey(ColumnBinding{TableIndex{1}, ProjectionIndex{0}}));
			const auto &sat_rc =
				sat_unfilt.column_stats.at(MakeColumnBindingKey(ColumnBinding{TableIndex{2}, ProjectionIndex{0}}));
			assert(sat_lc.base_distinct_count == 15000000ULL);
			assert(sat_rc.base_distinct_count == 15000000ULL);
			assert(sat_lc.filtered_distinct_count == 15000000ULL);
			assert(sat_rc.filtered_distinct_count == 15000000ULL);

			/* Filtered saturated FK (20% direct key filter: 78,544 / 392,722) scales
			 * filtered_distinct_count proportionally against the 15M unified base (~3M). */
			const RelationStats sat_filt =
				run_join_prop(392722ULL, 78544ULL, 30000ULL, 15000000ULL);
			const auto &filt_lc =
				sat_filt.column_stats.at(MakeColumnBindingKey(ColumnBinding{TableIndex{1}, ProjectionIndex{0}}));
			assert(filt_lc.base_distinct_count == 15000000ULL);
			assert(filt_lc.filtered_distinct_count >= 2999000ULL &&
			       filt_lc.filtered_distinct_count <= 3001000ULL);

			/* Unsaturated FK (50,000 <= 1,500,000 sample rows) keeps true min base 50,000. */
			const RelationStats unsat =
				run_join_prop(50000ULL, 50000ULL, 1500000ULL, 15000000ULL);
			const auto &unsat_lc =
				unsat.column_stats.at(MakeColumnBindingKey(ColumnBinding{TableIndex{1}, ProjectionIndex{0}}));
			assert(unsat_lc.base_distinct_count == 50000ULL);
			assert(unsat_lc.filtered_distinct_count == 50000ULL);
		}

		/* (7d) PR #376 review fix 4: IsSafeSetopPushFilter & FilterPushdown push predicates
		 *      containing BOUND_PARAM and BOUND_SQL_VALUE across INTERSECT / EXCEPT while
		 *      continuing to block representation-sensitive expressions on non-injective types. */
		{
			const LogicalType iv_lt = LogicalType::Interval(core::kCapPassThroughSafe);
			const LogicalType bp4_lt = LogicalType::Bpchar(4, 0u, LogicalType::kFullCaps);

			/* Injective column + BOUND_PARAM + BOUND_SQL_VALUE -> safe */
			auto id_ge_param = MakeBoundComparison(
				">=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{50}, ProjectionIndex{0}},
					"u", "id", LogicalType::Integer()),
				std::make_unique<BoundParamExpression>(
					1u, 23u, -1, 0u, "$1", LogicalType::Integer()));
			assert(IsSafeSetopPushFilter(id_ge_param.get()));

			auto dt_eq_svf = MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{50}, ProjectionIndex{1}},
					"u", "dt", LogicalType::Date()),
				std::make_unique<BoundSqlValueExpression>(
					0u, 1082u, -1, "CURRENT_DATE", LogicalType::Date()));
			assert(IsSafeSetopPushFilter(dt_eq_svf.get()));

			/* Leaf BPCHAR native "=" against BOUND_PARAM -> safe */
			auto bp_eq_param = MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{50}, ProjectionIndex{2}},
					"u", "ch", bp4_lt),
				std::make_unique<BoundParamExpression>(
					2u, 1042u, 8, 0u, "$2", bp4_lt));
			assert(IsSafeSetopPushFilter(bp_eq_param.get()));

			/* Non-injective INTERVAL inside representation-inspecting function = $1 -> blocked */
			BoundFunction fake_extract;
			fake_extract.provider = FunctionProviderKind::HOST_ADAPTER;
			fake_extract.host_payload = {1};
			fake_extract.signature.name = "extract_month_iv";
			fake_extract.signature.arg_types = {iv_lt};
			fake_extract.signature.return_type = LogicalType::Integer();
			fake_extract.properties.deterministic = true;
			fake_extract.properties.default_null_behavior = true;
			fake_extract.properties.leakproof = true;
			fake_extract.properties.can_throw_on_active_row = false;

			auto ext_fn = std::make_unique<BoundFunctionExpression>(
				"extract_month_iv", fake_extract, LogicalType::Integer());
			ext_fn->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{50}, ProjectionIndex{0}}, "u", "iv", iv_lt));
			auto ext_eq_param = MakeBoundComparison(
				"=", std::move(ext_fn),
				std::make_unique<BoundParamExpression>(
					1u, 23u, -1, 0u, "$1", LogicalType::Integer()));
			assert(!IsSafeSetopPushFilter(ext_eq_param.get()));

			/* End-to-end EXCEPT pushdown with BOUND_PARAM pushes filter into both leaf scans. */
			auto exc_p = std::make_unique<LogicalSetOperation>(
				TableIndex{60}, SetOperationType::EXCEPT, /*all=*/false);
			exc_p->output_names = {"id"};
			exc_p->output_types = {LogicalType::Integer()};
			exc_p->children.push_back(make_get(51, "excp_l", 1, 32, LogicalType::Integer()));
			exc_p->children.push_back(make_get(52, "excp_r", 1, 32, LogicalType::Integer()));

			auto flt_p = std::make_unique<LogicalFilter>();
			flt_p->expressions.push_back(MakeBoundComparison(
				">=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{60}, ProjectionIndex{0}},
					"u", "id", LogicalType::Integer()),
				std::make_unique<BoundParamExpression>(
					1u, 23u, -1, 0u, "$1", LogicalType::Integer())));
			flt_p->children.push_back(std::move(exc_p));

			auto norm_p = setop_planner.Normalize(std::move(flt_p));
			LogicalOptimizer lopt(nullptr, nullptr, 0, /*verify_plan=*/true);
			auto opt_p = lopt.Optimize(std::move(norm_p));
			assert(opt_p != nullptr);

			size_t scans_with_param_filter = 0;
			auto walk_scans = [&](auto &self, const LogicalOperator *op) -> void {
				if (!op)
					return;
				assert(op->type != LogicalOperatorType::LOGICAL_FILTER);
				if (op->type == LogicalOperatorType::LOGICAL_GET)
				{
					const auto *g = static_cast<const LogicalGet *>(op);
					if (!g->filters.empty())
						++scans_with_param_filter;
				}
				for (const auto &ch : op->children)
					self(self, ch.get());
			};
			walk_scans(walk_scans, opt_p.get());
			assert(scans_with_param_filter == 1);

			/* DISTINCT UNION pushes the BOUND_PARAM filter into both leaf scans. */
			auto uni_p = std::make_unique<LogicalSetOperation>(
				TableIndex{65}, SetOperationType::UNION, /*all=*/false);
			uni_p->output_names = {"id"};
			uni_p->output_types = {LogicalType::Integer()};
			uni_p->children.push_back(make_get(61, "unip_l", 1, 32, LogicalType::Integer()));
			uni_p->children.push_back(make_get(62, "unip_r", 1, 32, LogicalType::Integer()));

			auto flt_u = std::make_unique<LogicalFilter>();
			flt_u->expressions.push_back(MakeBoundComparison(
				">=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{65}, ProjectionIndex{0}},
					"u", "id", LogicalType::Integer()),
				std::make_unique<BoundParamExpression>(
					1u, 23u, -1, 0u, "$1", LogicalType::Integer())));
			flt_u->children.push_back(std::move(uni_p));

			auto norm_u = setop_planner.Normalize(std::move(flt_u));
			auto opt_u = lopt.Optimize(std::move(norm_u));
			assert(opt_u != nullptr);
			scans_with_param_filter = 0;
			walk_scans(walk_scans, opt_u.get());
			assert(scans_with_param_filter == 2);
		}
	}
}


