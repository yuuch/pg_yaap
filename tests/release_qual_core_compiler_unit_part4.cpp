#include "release_qual_core_compiler_unit_common.hpp"

void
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

void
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

void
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

void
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
	 *    (a) PushInnerJoinsBelowLeftJoins pushes selective INNER JOIN C below LEFT JOIN
	 *        even when LEFT JOIN ON contains checked division (matching DuckDB & default PG);
	 *    (b) CommonSubplanElimination must NOT hoist throwing join/agg subtrees out
	 *        from underneath conditionally executed cross-product branches;
	 *    (c) ValidatePhysicalPlanBindings rejects out-of-scope CTE_SCAN and unbound DELIM_SCAN. */
	{
		/* (a) Selective INNER JOIN C pushes below LEFT JOIN despite throwing LEFT JOIN ON */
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
			   yaap::JOIN_LEFT);
		assert(out->children[0] != nullptr &&
			   out->children[0]->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			   static_cast<const yaap::LogicalComparisonJoin *>(out->children[0].get())->join_type ==
				   yaap::JOIN_INNER);

		/* (b) CSE shares both non-throwing and throwing agg subtrees across uncorrelated
		 *     non-statically-empty CROSS_PRODUCT siblings (matching DuckDB and Invariant #8),
		 *     while refusing to hoist throwing subtrees out of statically empty (Filter(false))
		 *     siblings or correlated (CASE-gated) join RHS branches. */
		const auto cnt_fn = AggregateRegistry::Instance().Resolve(
			"count", {}, true, LogicalType::Bigint());
		auto build_gated_agg_branch = [&](size_t base_tid, bool throwing_group, bool statically_empty_sib) {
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

			auto cond_sibling = make_int_get(base_tid + 4, "cond_gate", 1, /*ncols=*/1);
			if (statically_empty_sib) {
				cond_sibling->filters.push_back(
					std::make_unique<yaap::BoundConstantExpression>(Value::Boolean(false)));
			}
			auto gated_cp = std::make_unique<yaap::LogicalCrossProduct>();
			gated_cp->estimated_cardinality = statically_empty_sib ? 0 : 100;
			gated_cp->children.push_back(std::move(agg));
			gated_cp->children.push_back(std::move(cond_sibling));
			auto gate_proj = std::make_unique<yaap::LogicalProjection>(
				yaap::TableIndex{base_tid + 3});
			gate_proj->output_names = {"c0"};
			gate_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{base_tid + 1}, yaap::ProjectionIndex{0}},
				"grp", "c0", LogicalType::Integer()));
			gate_proj->estimated_cardinality = statically_empty_sib ? 0 : 100;
			gate_proj->children.push_back(std::move(gated_cp));
			return gate_proj;
		};

		{
			auto u_safe = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{120}, yaap::SetOperationType::UNION, /*all=*/true);
			u_safe->output_names = {"c0"};
			u_safe->output_types = {LogicalType::Integer()};
			u_safe->children.push_back(build_gated_agg_branch(100, false, false));
			u_safe->children.push_back(build_gated_agg_branch(110, false, false));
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
			u_throw->children.push_back(build_gated_agg_branch(100, true, false));
			u_throw->children.push_back(build_gated_agg_branch(110, true, false));
			size_t cse_next_tid = 130;
			yaap::CommonSubplanElimination cse(&cse_next_tid);
			auto cse_out = cse.Optimize(std::move(u_throw));
			assert(cse_out != nullptr);
			assert(cse_out->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
		}
		{
			auto u_dead_throw = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{120}, yaap::SetOperationType::UNION, /*all=*/true);
			u_dead_throw->output_names = {"c0"};
			u_dead_throw->output_types = {LogicalType::Integer()};
			u_dead_throw->children.push_back(build_gated_agg_branch(100, true, true));
			u_dead_throw->children.push_back(build_gated_agg_branch(110, true, true));
			size_t cse_next_tid = 130;
			yaap::CommonSubplanElimination cse(&cse_next_tid);
			auto cse_dead = cse.Optimize(std::move(u_dead_throw));
			assert(cse_dead != nullptr);
			assert(cse_dead->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION);
		}
		{
			/* Correlated (CASE-gated) join RHS must NOT allow hoisting a throwing subplan. */
			auto build_corr_rhs_branch = [&](size_t base_tid) {
				auto outer_g = make_int_get(base_tid + 4, "outer_tbl", 10, /*ncols=*/1);
				auto g = make_int_get(base_tid, "big_tbl", 5000, /*ncols=*/1);
				g->relid = 9988u;
				auto agg = std::make_unique<yaap::LogicalAggregate>(
					yaap::TableIndex{base_tid + 1}, yaap::TableIndex{base_tid + 2});
				agg->group_names = {"c0"};
				auto div_bf = freg.MakeNativeBoundFunction(
					NativeKernelId::kDivI32Checked, "/",
					{LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer());
				auto div_e = std::make_unique<yaap::BoundFunctionExpression>(
					"/", std::move(div_bf), LogicalType::Integer());
				div_e->children.push_back(
					std::make_unique<yaap::BoundConstantExpression>(Value::Integer(100)));
				div_e->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{base_tid}, yaap::ProjectionIndex{0}},
					"big_tbl", "c0", LogicalType::Integer()));
				agg->groups.push_back(std::move(div_e));
				agg->aggregate_names = {"cnt"};
				agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
					"count", cnt_fn, false, LogicalType::Bigint()));
				agg->estimated_cardinality = 100;
				agg->children.push_back(std::move(g));

				auto corr_join = std::make_unique<yaap::LogicalComparisonJoin>(
					yaap::JOIN_SINGLE, yaap::CorrelationMode::DELIM);
				corr_join->estimated_cardinality = 10;
				corr_join->children.push_back(std::move(outer_g));
				corr_join->children.push_back(std::move(agg));
				auto proj = std::make_unique<yaap::LogicalProjection>(
					yaap::TableIndex{base_tid + 3});
				proj->output_names = {"c0"};
				proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{yaap::TableIndex{base_tid + 1}, yaap::ProjectionIndex{0}},
					"grp", "c0", LogicalType::Integer()));
				proj->estimated_cardinality = 10;
				proj->children.push_back(std::move(corr_join));
				return proj;
			};
			auto u_corr = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{120}, yaap::SetOperationType::UNION, /*all=*/true);
			u_corr->output_names = {"c0"};
			u_corr->output_types = {LogicalType::Integer()};
			u_corr->children.push_back(build_corr_rhs_branch(100));
			u_corr->children.push_back(build_corr_rhs_branch(110));
			size_t cse_next_tid = 130;
			yaap::CommonSubplanElimination cse(&cse_next_tid);
			auto cse_corr = cse.Optimize(std::move(u_corr));
			assert(cse_corr != nullptr);
			assert(cse_corr->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION);
		}
		{
			/* Parameterized LIMIT $1 blocks hoisting throwing subplans; positive constant LIMIT 10 allows it. */
			auto wrap_limit = [&](std::unique_ptr<yaap::LogicalOperator> ch,
								  std::unique_ptr<yaap::Expression> lim_expr) {
				auto lim = std::make_unique<yaap::LogicalLimit>();
				lim->limit_count = std::move(lim_expr);
				lim->estimated_cardinality = 10;
				lim->children.push_back(std::move(ch));
				return lim;
			};
			auto u_param_lim = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{120}, yaap::SetOperationType::UNION, /*all=*/true);
			u_param_lim->output_names = {"c0"};
			u_param_lim->output_types = {LogicalType::Integer()};
			u_param_lim->children.push_back(wrap_limit(
				build_gated_agg_branch(100, true, false),
				std::make_unique<yaap::BoundParamExpression>(1, 0, -1, 0, "$1", LogicalType::Bigint())));
			u_param_lim->children.push_back(wrap_limit(
				build_gated_agg_branch(110, true, false),
				std::make_unique<yaap::BoundParamExpression>(1, 0, -1, 0, "$1", LogicalType::Bigint())));
			size_t cse_next_tid = 130;
			yaap::CommonSubplanElimination cse(&cse_next_tid);
			auto cse_param_lim = cse.Optimize(std::move(u_param_lim));
			assert(cse_param_lim != nullptr);
			assert(cse_param_lim->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION);

			auto u_const_lim = std::make_unique<yaap::LogicalSetOperation>(
				yaap::TableIndex{120}, yaap::SetOperationType::UNION, /*all=*/true);
			u_const_lim->output_names = {"c0"};
			u_const_lim->output_types = {LogicalType::Integer()};
			u_const_lim->children.push_back(wrap_limit(
				build_gated_agg_branch(100, true, false),
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(10, "10"))));
			u_const_lim->children.push_back(wrap_limit(
				build_gated_agg_branch(110, true, false),
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(10, "10"))));
			cse_next_tid = 130;
			auto cse_const_lim = cse.Optimize(std::move(u_const_lim));
			assert(cse_const_lim != nullptr);
			assert(cse_const_lim->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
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

void
TestOptimizerAuditM3Invariants()
{
	using yaap::BoundAggregateExpression;
	using yaap::BoundColumnRefExpression;
	using yaap::BoundConstantExpression;
	using yaap::BoundFunctionExpression;
	using yaap::BoundLetExpression;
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
	using yaap::ProjectionIndex;
	using yaap::SubqueryKind;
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
	 *    winref != 0, BOUND_LET, and BOUND_AGGREGATE outside LogicalAggregate. */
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
			auto subq = std::make_unique<BoundSubqueryExpression>(SubqueryKind::SCALAR);
			subq->return_type = LogicalType::Integer();
			expect_invariant_throw([&]() {
				yaap::VerifyLogicalPlan(*make_proj(std::move(subq)), "M3::BoundSubquery");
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
			std::vector<std::unique_ptr<yaap::Expression>> let_binds;
			let_binds.push_back(std::make_unique<BoundConstantExpression>(Value::Integer(7, "7")));
			auto let_body = std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{99}, ProjectionIndex{0}}, "$let", "b0", LogicalType::Integer());
			auto let_e = std::make_unique<BoundLetExpression>(
				TableIndex{99}, std::move(let_binds), std::move(let_body), LogicalType::Integer());
			auto let_proj = make_proj(std::move(let_e));
			LogicalPlanVerifyOptions always_opts;
			always_opts.level = InvariantLevel::Always;
			yaap::VerifyLogicalPlan(*let_proj, "M3::BoundLetAllowedInAlways", always_opts);
			expect_invariant_throw([&]() {
				yaap::VerifyLogicalPlan(*let_proj, "M3::BoundLetRejectedInExecutable");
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
		BoundSubqueryExpression subq(SubqueryKind::SCALAR);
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

void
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

void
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

	// 5. Invariant #8 optimizer rule de-PGification checks (DuckDB-aligned):
	//    - ChildAncestorMayThrow ignores uncorrelated sibling throwing joins;
	//    - ConstantNullFolding folds all-NULL CASE conjuncts in truth context despite throwing siblings;
	//    - PredicatePropagation extracts exception-free OR envelopes past throwing conjuncts;
	//    - StripSemiAntiMarkRedundantLimit skips throwing RHS projections above LIMIT;
	//    - EagerAggregation pushes checked BIGINT SUM below INNER JOIN.
	{
		auto &freg = core::FunctionRegistry::Instance();
		const auto div_bf = freg.MakeNativeBoundFunction(
			core::NativeKernelId::kDivI32Checked, "/",
			{core::LogicalType::Integer(), core::LogicalType::Integer()},
			core::LogicalType::Integer());
		const auto eq_bf = freg.MakeNativeBoundFunction(
			core::NativeKernelId::kCmpI32, "=",
			{core::LogicalType::Integer(), core::LogicalType::Integer()},
			core::LogicalType::Boolean(), core::KernelBindData::Cmp(core::CmpKind::EQ));

		auto make_throwing_get = [&](size_t tid, const char *name, size_t card) {
			auto g = std::make_unique<LogicalGet>(TableIndex{tid}, static_cast<uint32_t>(8100 + tid), name);
			g->output_names = {"k", "d"};
			g->output_types = {ColumnTypeInfo{core::LogicalType::Integer()},
							   ColumnTypeInfo{core::LogicalType::Integer()}};
			g->estimated_cardinality = card;
			return g;
		};

		// (a) ChildAncestorMayThrow: uncorrelated CROSS_PRODUCT & JOIN_INNER do not propagate sibling may-throw.
		{
			auto g_throw = make_throwing_get(1, "gt", 10);
			auto div_e = std::make_unique<BoundFunctionExpression>("/", div_bf, core::LogicalType::Integer());
			div_e->children.push_back(std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
			div_e->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{1}}, "gt", "d", core::LogicalType::Integer()));
			auto gt_cmp = MakeBoundComparison(
				"=", std::move(div_e), std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
			gt_cmp->bound_fn = eq_bf;
			g_throw->filters.push_back(std::move(gt_cmp));

			auto cp = std::make_unique<LogicalCrossProduct>();
			cp->children.push_back(std::move(g_throw));
			cp->children.push_back(make_throwing_get(2, "gs", 10));
			assert(!ChildAncestorMayThrow(cp.get(), 1, /*base_anc_throwing=*/false));

			auto dep_j = std::make_unique<LogicalComparisonJoin>(JOIN_INNER, CorrelationMode::DEPENDENT);
			dep_j->children.push_back(std::move(cp->children[0]));
			dep_j->children.push_back(std::move(cp->children[1]));
			assert(ChildAncestorMayThrow(dep_j.get(), 1, /*base_anc_throwing=*/false));
		}

		// (b) ConstantNullFolding: WHERE (1/d = 1) AND (all-NULL CASE = 1) folds to FALSE.
		{
			auto g = make_throwing_get(1, "cf", 10);
			auto flt = std::make_unique<LogicalFilter>();
			auto div_e = std::make_unique<BoundFunctionExpression>("/", div_bf, core::LogicalType::Integer());
			div_e->children.push_back(std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
			div_e->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{1}, ProjectionIndex{1}}, "cf", "d", core::LogicalType::Integer()));
			auto c1 = MakeBoundComparison(
				"=", std::move(div_e), std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
			c1->bound_fn = eq_bf;

			auto all_null_case = std::make_unique<BoundCaseExpression>(core::LogicalType::Integer());
			auto wcmp = MakeBoundComparison(
				"=",
				std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "cf", "k", core::LogicalType::Integer()),
				std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
			wcmp->bound_fn = eq_bf;
			all_null_case->case_checks.push_back(CaseCheck{
				std::move(wcmp),
				std::make_unique<BoundConstantExpression>(core::Value::Null(core::LogicalType::Integer()))});
			all_null_case->else_expr =
				std::make_unique<BoundConstantExpression>(core::Value::Null(core::LogicalType::Integer()));
			auto c2 = MakeBoundComparison(
				"=", std::move(all_null_case), std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
			c2->bound_fn = eq_bf;

			flt->expressions.push_back(std::move(c1));
			flt->expressions.push_back(std::move(c2));
			flt->children.push_back(std::move(g));
			FoldConstantNullExpressionsInPlan(flt.get());
			assert(flt->expressions.size() == 1);
			assert(IsConstFalseOrNullFilterExpr(flt->expressions[0].get()));
		}

		// (c) PredicatePropagation: OR branch envelope extracted even after throwing first conjunct.
		{
			auto g1 = make_throwing_get(1, "p1", 100);
			auto g2 = make_throwing_get(2, "p2", 100);
			auto cp = std::make_unique<LogicalCrossProduct>();
			cp->children.push_back(std::move(g1));
			cp->children.push_back(std::move(g2));

			auto make_branch = [&](int target_k) {
				auto b_and = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
				b_and->return_type = core::LogicalType::Boolean();
				auto div_e = std::make_unique<BoundFunctionExpression>("/", div_bf, core::LogicalType::Integer());
				div_e->children.push_back(std::make_unique<BoundConstantExpression>(core::Value::Integer(10)));
				div_e->children.push_back(std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{2}, ProjectionIndex{1}}, "p2", "d", core::LogicalType::Integer()));
				auto throw_c = MakeBoundComparison(
					"=", std::move(div_e), std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
				throw_c->bound_fn = eq_bf;
				auto env_c = MakeBoundComparison(
					"=",
					std::make_unique<BoundColumnRefExpression>(
						ColumnBinding{TableIndex{1}, ProjectionIndex{0}}, "p1", "k", core::LogicalType::Integer()),
					std::make_unique<BoundConstantExpression>(core::Value::Integer(target_k)));
				env_c->bound_fn = eq_bf;
				b_and->children.push_back(std::move(throw_c));
				b_and->children.push_back(std::move(env_c));
				return b_and;
			};

			auto top_or = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
			top_or->return_type = core::LogicalType::Boolean();
			top_or->children.push_back(make_branch(10));
			top_or->children.push_back(make_branch(20));
			auto flt = std::make_unique<LogicalFilter>();
			flt->expressions.push_back(std::move(top_or));
			flt->children.push_back(std::move(cp));

			PredicatePropagation pp;
			auto out = pp.Optimize(std::move(flt));
			const auto *pushed_g1 = static_cast<const LogicalGet *>(out->children[0]->children[0].get());
			assert(!pushed_g1->filters.empty());
		}

		// (d) SimplifySemiAntiMarkJoinNode strips LIMIT NULL beneath throwing RHS projection.
		{
			auto lhs = make_throwing_get(1, "sl", 10);
			auto rhs = make_throwing_get(2, "sr", 10);
			auto lim = std::make_unique<LogicalLimit>();
			lim->limit_count = std::make_unique<BoundConstantExpression>(
				core::Value::Null(core::LogicalType::Bigint()));
			lim->children.push_back(std::move(rhs));
			auto rproj = std::make_unique<LogicalProjection>(TableIndex{3});
			auto div_e = std::make_unique<BoundFunctionExpression>("/", div_bf, core::LogicalType::Integer());
			div_e->children.push_back(std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
			div_e->children.push_back(std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{2}, ProjectionIndex{1}}, "sr", "d", core::LogicalType::Integer()));
			rproj->expressions.push_back(std::move(div_e));
			rproj->output_names = {"x"};
			rproj->children.push_back(std::move(lim));

			std::unique_ptr<LogicalOperator> semi = std::make_unique<LogicalComparisonJoin>(JOIN_SEMI);
			semi->children.push_back(std::move(lhs));
			semi->children.push_back(std::move(rproj));
			assert(SimplifySemiAntiMarkJoinNode(semi));
			assert(semi->children[1]->children[0]->type == LogicalOperatorType::LOGICAL_GET);
		}
	}
}

