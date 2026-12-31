#include "yaap_core_unit_common.hpp"

void
TestExprCompilerEndToEnd()
{
	/* Verify pure-core ExprCompiler end-to-end: InferExprType, CompileExpr,
	 * CompileFilterProgram (including kInConstSet, short-circuit CASE/COALESCE,
	 * and pure-core text constant parsing for FLOAT/DECIMAL/DATE). */
	auto make_col = [](size_t tbl, size_t col, LogicalType lt) {
		return std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tbl}, yaap::ProjectionIndex{col}},
			"t",
			"c",
			lt);
	};

	std::vector<ExprInputColumn> inputs;
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{0}},
		yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}},
		true,
		true,
		0,
		PhysicalType::INT32,
		LogicalType::Integer()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{1}},
		yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{1}},
		true,
		true,
		1,
		PhysicalType::INT32,
		LogicalType::Date()});
	inputs.push_back(ExprInputColumn{
		yaap::ColumnBinding{yaap::TableIndex{10}, yaap::ProjectionIndex{2}},
		yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{2}},
		true,
		true,
		2,
		PhysicalType::FLOAT64,
		LogicalType::Double()});

	/* 1. Synthesized arithmetic + transparent cast unwrap + InferExprType + CompileExpr */
	{
		auto col_i32 = make_col(10, 0, LogicalType::Integer());
		auto cast_wrap = std::make_unique<yaap::BoundCastExpression>(
			std::move(col_i32), LogicalType::Integer());
		assert(UnwrapTransparentCastColumn(cast_wrap.get()) != nullptr);

		auto c_add = std::make_unique<yaap::BoundConstantExpression>(
			Value::Integer(5, "5"));
		auto add_expr = yaap::MakeBoundBinaryArith("+", std::move(cast_wrap), std::move(c_add));

		LogicalType inferred = LogicalType::Invalid();
		assert(InferExprType(add_expr.get(), inputs, inferred));
		assert(inferred.id == LogicalTypeId::INTEGER);

		ExprProgram prog;
		uint16_t next_out = 3;
		ExprCompileResult res{};
		assert(CompileExpr(add_expr.get(), prog, next_out, inputs, nullptr, res));
		assert(res.slot == 3 && res.phys == PhysicalType::INT32);
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		int32_t *c0 = arena.EnsureInt32Slot(0);
		c0[0] = 10;
		c0[1] = -2;
		c0[2] = 0;
		c0[3] = 99;
		ExprExecutor::Execute(ctx, batch, prog);
		const int32_t *out3 = arena.TryInt32Slot(3);
		assert(out3 != nullptr);
		assert(out3[0] == 15 && out3[1] == 3 && out3[2] == 5 && out3[3] == 104);
	}

	/* 2. CompileFilterProgram: >=4 element AND(<> const) -> kInConstSet + ISO DATE text constant + NaN */
	{
		std::vector<std::unique_ptr<yaap::Expression>> owned;
		std::vector<yaap::Expression *> filters;

		for (int v : {10, 20, 30, 40})
		{
			owned.push_back(yaap::MakeBoundComparison(
				"<>",
				make_col(10, 0, LogicalType::Integer()),
				std::make_unique<yaap::BoundConstantExpression>(
					std::to_string(v), false, LogicalType::Integer())));
			filters.push_back(owned.back().get());
		}
		owned.push_back(yaap::MakeBoundComparison(
			">=",
			make_col(10, 1, LogicalType::Date()),
			std::make_unique<yaap::BoundConstantExpression>(
				"2000-01-02", false, LogicalType::Date())));
		filters.push_back(owned.back().get());

		owned.push_back(yaap::MakeBoundComparison(
			"<>",
			make_col(10, 2, LogicalType::Double()),
			std::make_unique<yaap::BoundConstantExpression>(
				"NaN", false, LogicalType::Double())));
		filters.push_back(owned.back().get());

		ExprProgram filter_prog;
		assert(CompileFilterProgram(filters, inputs, filter_prog));
		bool saw_in_const_set = false;
		for (const auto &fb : filter_prog.func_bindings)
		{
			if (fb.native_kernel_id == NativeKernelId::kInConstSet)
				saw_in_const_set = true;
		}
		assert(saw_in_const_set);
		filter_prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 4;
		EvalBatch batch{4, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		int32_t *c0 = arena.EnsureInt32Slot(0);
		int32_t *d1 = arena.EnsureInt32Slot(1);
		double *f2 = arena.EnsureDoubleSlot(2);
		/* row 0: 10 (filtered by NOT IN), 2000-01-05, 1.0 */
		c0[0] = 10; d1[0] = 4; f2[0] = 1.0;
		/* row 1: 15 (pass), 2000-01-01 (pg_date=0 < 1, fail), 2.0 */
		c0[1] = 15; d1[1] = 0; f2[1] = 2.0;
		/* row 2: 15 (pass), 2000-01-03 (pg_date=2 >= 1, pass), NaN (filtered by <> NaN) */
		c0[2] = 15; d1[2] = 2; f2[2] = std::numeric_limits<double>::quiet_NaN();
		/* row 3: 99 (pass), 2000-01-02 (pg_date=1 >= 1, pass), 3.5 (pass) */
		c0[3] = 99; d1[3] = 1; f2[3] = 3.5;

		uint16_t sel[4]{};
		const uint16_t matched = ExprExecutor::Select(ctx, batch, filter_prog, sel);
		assert(matched == 1 && sel[0] == 3);
	}
}

void
TestOptimizerExplicitStatsProvider()
{
	class MockStatsProvider final : public yaap::StatsProvider {
	public:
		mutable int populate_calls = 0;
		mutable int sel_calls = 0;

		bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out_stats) const override
		{
			++populate_calls;
			out_stats.cardinality = 4200;
			for (size_t i = 0; i < get.output_names.size(); ++i)
			{
				yaap::ColumnStats col{};
				col.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{i}};
				col.base_cardinality = 4200;
				col.base_table_index = get.table_index.index;
				col.SetHasCatalogStats();
				col.distinct.distinct_count = 100;
				col.base_distinct_count = 100;
				col.table_name = get.table_name;
				col.column_name = get.output_names[i];
				out_stats.column_stats[i] = col;
			}
			return true;
		}

		double EstimateComparisonSelectivity(
			const yaap::ColumnStats &,
			const yaap::BoundConstantExpression *,
			const std::string &) const override
		{
			++sel_calls;
			return 0.10;
		}

		double EstimateCombinedSelectivity(
			const yaap::ColumnStats &,
			const std::vector<yaap::ColumnFilterConstraint> &) const override
		{
			return -1.0;
		}
	};

	auto get = std::make_unique<yaap::LogicalGet>(yaap::TableIndex{1}, 1001, "t");
	get->SetBaseCardinality(10);
	get->output_names = {"k"};
	get->output_types = {yaap::ColumnTypeInfo{LogicalType::Integer()}};
	get->projected_columns = {yaap::ProjectionIndex{0}};

	auto col = std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{yaap::TableIndex{1}, yaap::ProjectionIndex{0}},
		"t", "k", LogicalType::Integer());
	auto rhs = std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Integer(5, "5"));
	auto cmp = yaap::MakeBoundComparison("=", std::move(col), std::move(rhs));

	auto filter = std::make_unique<yaap::LogicalFilter>();
	filter->expressions.push_back(std::move(cmp));
	filter->children.push_back(std::move(get));

	MockStatsProvider mock;
	yaap::LogicalOptimizer opt(&mock);
	auto optimized = opt.Optimize(std::move(filter));
	assert(optimized != nullptr);
	assert(mock.populate_calls > 0);
	assert(mock.sel_calls > 0);
	assert(optimized->estimated_cardinality == 420);
}

void
TestAggStateKernels()
{
	using yaap::core::agg_kernels::DecimalSumStateOps;
	using yaap::core::agg_kernels::Int64MinMaxOps;
	using yaap::core::agg_kernels::WelfordStddevStateOps;
	using yaap::core::agg_kernels::Wide128MinMaxOps;

	/* Int64MinMaxOps WithFlag */
	alignas(8) uint8_t i64_min[Int64MinMaxOps::kWithFlagStateSize];
	alignas(8) uint8_t i64_min2[Int64MinMaxOps::kWithFlagStateSize];
	Int64MinMaxOps::InitWithFlag(i64_min);
	Int64MinMaxOps::InitWithFlag(i64_min2);
	int64_t out64 = 0;
	assert(!Int64MinMaxOps::FinalizeWithFlag(i64_min, out64));
	Int64MinMaxOps::UpdateWithFlag(i64_min, 10, false);
	Int64MinMaxOps::UpdateWithFlag(i64_min, -5, false);
	Int64MinMaxOps::UpdateWithFlag(i64_min2, -20, false);
	Int64MinMaxOps::CombineWithFlag(i64_min, i64_min2, false);
	assert(Int64MinMaxOps::FinalizeWithFlag(i64_min, out64) && out64 == -20);

	/* Int64MinMaxOps Sentinel */
	alignas(8) uint8_t sent_max[Int64MinMaxOps::kSentinelStateSize];
	Int64MinMaxOps::InitSentinel(sent_max, true);
	assert(!Int64MinMaxOps::FinalizeSentinel(sent_max, true, out64));
	Int64MinMaxOps::UpdateSentinel(sent_max, -100, true);
	Int64MinMaxOps::UpdateSentinel(sent_max, 50, true);
	assert(Int64MinMaxOps::FinalizeSentinel(sent_max, true, out64) && out64 == 50);

	/* Wide128MinMaxOps */
	alignas(16) uint8_t w_state[Wide128MinMaxOps::kStateSize];
	Wide128MinMaxOps::Init(w_state);
	NumericWideInt w_out = 0;
	assert(!Wide128MinMaxOps::Finalize(w_state, w_out));
	Wide128MinMaxOps::Update(w_state, WideIntFromInt64(42), true);
	Wide128MinMaxOps::Update(w_state, kDecimalInfinity, true);
	assert(Wide128MinMaxOps::Finalize(w_state, w_out) && w_out == kDecimalInfinity);

	/* DecimalSumStateOps finite + special rules */
	alignas(16) uint8_t dec1[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t dec2[DecimalSumStateOps::kStateSize]{};
	bool has_val = false;
	bool is_special = false;
	NumericWideInt dec_out = 0;
	assert(DecimalSumStateOps::TryFinalizeSum(dec1, has_val, is_special, dec_out) && !has_val);
	DecimalSumStateOps::AddValue(dec1, WideIntFromInt64(100));
	DecimalSumStateOps::AddValue(dec1, WideIntFromInt64(200));
	assert(DecimalSumStateOps::TryFinalizeSum(dec1, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == WideIntFromInt64(300));
	assert(DecimalSumStateOps::TryFinalizeAvg(dec1, 10000, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == WideIntFromInt64(1500000));

	DecimalSumStateOps::AddValue(dec1, kDecimalInfinity);
	DecimalSumStateOps::AddValue(dec2, kDecimalNegInfinity);
	DecimalSumStateOps::Combine(dec1, dec2);
	assert(DecimalSumStateOps::TryFinalizeSum(dec1, has_val, is_special, dec_out));
	assert(has_val && is_special && dec_out == kDecimalNaN);

	/* DecimalSumStateOps 192-bit signed accumulator & 128-bit bank finalize check */
	const NumericWideInt huge_pos = (kDecimalInfinity / 3) * 2;
	alignas(8) uint8_t ov1[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(ov1, huge_pos);
	DecimalSumStateOps::AddFinite(ov1, huge_pos);
	assert(!DecimalSumStateOps::TryFinalizeSum(ov1, has_val, is_special, dec_out));
	/* AVG of 2 * huge_pos divided by 2 still fits 128-bit when factor = 1, overflows when factor = 10000 */
	assert(DecimalSumStateOps::TryFinalizeAvg(ov1, 1, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == huge_pos);
	assert(!DecimalSumStateOps::TryFinalizeAvg(ov1, 10000, has_val, is_special, dec_out));
	/* Even adding 4 copies must remain overflowed at finalize for SUM */
	DecimalSumStateOps::AddFinite(ov1, huge_pos);
	DecimalSumStateOps::AddFinite(ov1, huge_pos);
	assert(!DecimalSumStateOps::TryFinalizeSum(ov1, has_val, is_special, dec_out));
	/* Exact + / - cancellation regardless of order or parallel Combine */
	alignas(8) uint8_t can1[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(can1, huge_pos);
	DecimalSumStateOps::AddFinite(can1, huge_pos);
	DecimalSumStateOps::AddFinite(can1, -huge_pos);
	assert(DecimalSumStateOps::TryFinalizeSum(can1, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == huge_pos);
	alignas(8) uint8_t can_neg[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(can_neg, -huge_pos);
	DecimalSumStateOps::AddFinite(can_neg, -huge_pos);
	DecimalSumStateOps::AddFinite(can_neg, huge_pos);
	assert(DecimalSumStateOps::TryFinalizeSum(can_neg, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == -huge_pos);
	alignas(8) uint8_t can_c1[DecimalSumStateOps::kStateSize]{};
	alignas(8) uint8_t can_c2[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(can_c1, huge_pos);
	DecimalSumStateOps::AddFinite(can_c1, huge_pos);
	DecimalSumStateOps::AddFinite(can_c2, -huge_pos);
	DecimalSumStateOps::Combine(can_c1, can_c2);
	assert(DecimalSumStateOps::TryFinalizeSum(can_c1, has_val, is_special, dec_out));
	assert(has_val && !is_special && dec_out == huge_pos);
	/* Negative overflow via AddValue */
	alignas(8) uint8_t ov_neg[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddValue(ov_neg, -huge_pos);
	DecimalSumStateOps::AddValue(ov_neg, -huge_pos);
	assert(!DecimalSumStateOps::TryFinalizeSum(ov_neg, has_val, is_special, dec_out));
	/* Overflow during Combine */
	alignas(8) uint8_t ov_c1[DecimalSumStateOps::kStateSize]{};
	alignas(8) uint8_t ov_c2[DecimalSumStateOps::kStateSize]{};
	DecimalSumStateOps::AddFinite(ov_c1, huge_pos);
	DecimalSumStateOps::AddFinite(ov_c2, huge_pos);
	DecimalSumStateOps::Combine(ov_c1, ov_c2);
	assert(!DecimalSumStateOps::TryFinalizeSum(ov_c1, has_val, is_special, dec_out));
	/* Quotient-remainder 192-bit AVG avoids premature sum * factor overflow (Finding 4) */
	{
		NumericWideInt nine_e33 = WideIntFromInt64(9);
		for (int i = 0; i < 33; ++i)
			nine_e33 *= WideIntFromInt64(10);
		yaap::core::agg_kernels::DecimalAccum192 acc192{};
		acc192.AddWide(nine_e33);
		acc192.AddWide(nine_e33);
		NumericWideInt avg_out = WideIntFromInt64(0);
		assert(DecimalSumStateOps::TryAverage192(acc192, 2, 10000, true, avg_out));
		assert(avg_out == nine_e33 * WideIntFromInt64(10000));
		/* Half-away-from-zero tie check */
		assert(DecimalSumStateOps::TryAverage192(
			yaap::core::agg_kernels::DecimalAccum192::FromWide(WideIntFromInt64(1)),
			2, 1, true, avg_out) && avg_out == WideIntFromInt64(1));
		assert(DecimalSumStateOps::TryAverage192(
			yaap::core::agg_kernels::DecimalAccum192::FromWide(WideIntFromInt64(-1)),
			2, 1, true, avg_out) && avg_out == WideIntFromInt64(-1));
	}
	/* Special values still dominate over finite overflow */
	DecimalSumStateOps::AddValue(ov1, kDecimalInfinity);
	assert(DecimalSumStateOps::TryFinalizeSum(ov1, has_val, is_special, dec_out));
	assert(has_val && is_special && dec_out == kDecimalInfinity);
	DecimalSumStateOps::AddValue(ov1, kDecimalNaN);
	assert(DecimalSumStateOps::TryFinalizeSum(ov1, has_val, is_special, dec_out));
	assert(has_val && is_special && dec_out == kDecimalNaN);

	/* WelfordStddevStateOps */
	alignas(8) uint8_t sd1[WelfordStddevStateOps::kStateSize];
	alignas(8) uint8_t sd2[WelfordStddevStateOps::kStateSize];
	WelfordStddevStateOps::Init(sd1);
	WelfordStddevStateOps::Init(sd2);
	WelfordStddevStateOps::UpdateFinite(sd1, 10.0);
	WelfordStddevStateOps::UpdateFinite(sd1, 20.0);
	WelfordStddevStateOps::UpdateFinite(sd2, 30.0);
	WelfordStddevStateOps::Combine(sd1, sd2);
	WelfordStddevStateOps::FinalizeScaledSampleStddev(sd1, 1000, has_val, is_special, dec_out);
	assert(has_val && !is_special && dec_out == WideIntFromInt64(10000));
	WelfordStddevStateOps::MarkSpecial(sd1);
	WelfordStddevStateOps::FinalizeScaledSampleStddev(sd1, 1000, has_val, is_special, dec_out);
	assert(has_val && is_special && dec_out == kDecimalNaN);

	/* WelfordStddevStateOps exact integer/DECIMAL variance & stddev path
	 * (SQLsmith 52562551095 a9d81c3a60d4): avoids 53-bit double noise on
	 * DECIMAL(38, 16) outputs across single-state and split+Combine. */
	{
		const int64_t vals[5] = {-32768, 32767, 0, 1, 42};
		alignas(8) uint8_t ex_all[WelfordStddevStateOps::kStateSize];
		alignas(8) uint8_t ex_p1[WelfordStddevStateOps::kStateSize];
		alignas(8) uint8_t ex_p2[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(ex_all);
		WelfordStddevStateOps::Init(ex_p1);
		WelfordStddevStateOps::Init(ex_p2);
		for (int i = 0; i < 5; ++i)
		{
			WelfordStddevStateOps::UpdateDecimalFinite(ex_all, WideIntFromInt64(vals[i]));
			WelfordStddevStateOps::UpdateDecimalFinite((i < 2) ? ex_p1 : ex_p2, WideIntFromInt64(vals[i]));
		}
		WelfordStddevStateOps::Combine(ex_p1, ex_p2);

		/* Exact var_pop = 429483905.0400000000000000 (scale 16) */
		const NumericWideInt expected_vp =
			static_cast<NumericWideInt>(42948390504LL) * static_cast<NumericWideInt>(100000000000000LL);
		NumericWideInt vp_all = 0, vp_comb = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_all, 0, 16, true, false, has_val, is_special, vp_all));
		assert(has_val && !is_special && vp_all == expected_vp);
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_p1, 0, 16, true, false, has_val, is_special, vp_comb));
		assert(has_val && !is_special && vp_comb == expected_vp);

		/* Exact var_samp = 536854881.3000000000000000 (scale 16) */
		const NumericWideInt expected_vs =
			static_cast<NumericWideInt>(5368548813LL) * static_cast<NumericWideInt>(1000000000000000LL);
		NumericWideInt vs_all = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_all, 0, 16, true, true, has_val, is_special, vs_all));
		assert(has_val && !is_special && vs_all == expected_vs);

		/* Exact stddev_pop(scale 16) = 20723.9934626509665863 */
		const NumericWideInt expected_sp =
			static_cast<NumericWideInt>(2072399346LL) * static_cast<NumericWideInt>(100000000000LL) +
			static_cast<NumericWideInt>(26509665863LL);
		NumericWideInt sp_all = 0, sp_comb = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_all, 0, 16, false, false, has_val, is_special, sp_all));
		assert(has_val && !is_special && sp_all == expected_sp);
		assert(WelfordStddevStateOps::FinalizeDecimal(ex_p1, 0, 16, false, false, has_val, is_special, sp_comb));
		assert(has_val && !is_special && sp_comb == expected_sp);

		/* Exact half-up tie rounding for stddev_pop: values {0, 3} -> var_pop = 2.25,
		 * stddev_pop = 1.5 -> at out_scale=0 rounds half-up to 2. */
		alignas(8) uint8_t tie_st[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(tie_st);
		WelfordStddevStateOps::UpdateDecimalFinite(tie_st, WideIntFromInt64(0));
		WelfordStddevStateOps::UpdateDecimalFinite(tie_st, WideIntFromInt64(3));
		NumericWideInt tie_sd = 0, tie_vp = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(tie_st, 0, 0, false, false, has_val, is_special, tie_sd));
		assert(has_val && !is_special && tie_sd == WideIntFromInt64(2));
		assert(WelfordStddevStateOps::FinalizeDecimal(tie_st, 0, 1, true, false, has_val, is_special, tie_vp));
		assert(has_val && !is_special && tie_vp == WideIntFromInt64(23));  /* 2.25 -> 2.3 half-up */

		/* Negative exp10 (in_scale=4, out_scale=2 -> exp10 = -6 for variance, -2 for stddev) */
		alignas(8) uint8_t neg_exp[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(neg_exp);
		WelfordStddevStateOps::UpdateDecimalFinite(neg_exp, WideIntFromInt64(10000));   /* 1.0000 */
		WelfordStddevStateOps::UpdateDecimalFinite(neg_exp, WideIntFromInt64(30000));   /* 3.0000 */
		NumericWideInt ne_vp = 0, ne_sd = 0;
		assert(WelfordStddevStateOps::FinalizeDecimal(neg_exp, 4, 2, true, false, has_val, is_special, ne_vp));
		assert(has_val && !is_special && ne_vp == WideIntFromInt64(100));  /* 1.00 */
		assert(WelfordStddevStateOps::FinalizeDecimal(neg_exp, 4, 2, false, false, has_val, is_special, ne_sd));
		assert(has_val && !is_special && ne_sd == WideIntFromInt64(100));  /* 1.00 */

		/* Full-domain BIGINT VarNumeric variance/stddev finalizer (exact PG select_div_scale) */
		auto read_hdr = [](const uint8_t *buf) -> uint16_t {
			uint16_t h = 0;
			std::memcpy(&h, buf, sizeof(h));
			return h;
		};
		auto read_digit = [](const uint8_t *buf, int idx) -> int16_t {
			int16_t d = 0;
			std::memcpy(&d, buf + 2 + static_cast<size_t>(idx) * sizeof(int16_t), sizeof(d));
			return d;
		};
		auto decode_short_weight = [](uint16_t h) -> int {
			int w = static_cast<int>(h & 0x3Fu);
			if ((h & 0x40u) != 0)
				w |= ~0x3F;
			return w;
		};

		alignas(8) uint8_t extreme_st[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(extreme_st);
		WelfordStddevStateOps::UpdateDecimalFinite(extreme_st, WideIntFromInt64(INT64_MIN));
		WelfordStddevStateOps::UpdateDecimalFinite(extreme_st, WideIntFromInt64(0));
		WelfordStddevStateOps::UpdateDecimalFinite(extreme_st, WideIntFromInt64(INT64_MAX));
		uint8_t wire[64];
		uint32_t wire_len = 0;
		/* Non-zero in_scale must be rejected cleanly */
		assert(!WelfordStddevStateOps::FinalizeVarNumeric(extreme_st, 2, true, false, has_val, wire, wire_len));
		/* Extreme 3-row variance & stddev: dscale=0, exact PG integer-rounded sqrt */
		assert(WelfordStddevStateOps::FinalizeVarNumeric(extreme_st, 0, true, false, has_val, wire, wire_len));
		assert(has_val && wire_len >= 2);
		assert((read_hdr(wire) & 0x8000u) != 0 && ((read_hdr(wire) >> 7) & 0x3Fu) == 0);
		assert(WelfordStddevStateOps::FinalizeVarNumeric(extreme_st, 0, true, true, has_val, wire, wire_len));
		assert(has_val && wire_len >= 2);
		/* stddev_pop = 7530851732716320752 (dscale=0, weight=4) */
		assert(WelfordStddevStateOps::FinalizeVarNumeric(extreme_st, 0, false, false, has_val, wire, wire_len));
		assert(has_val && wire_len == 12);
		assert(((read_hdr(wire) >> 7) & 0x3Fu) == 0 && decode_short_weight(read_hdr(wire)) == 4);
		assert(read_digit(wire, 0) == 753 && read_digit(wire, 1) == 851 &&
			   read_digit(wire, 2) == 7327 && read_digit(wire, 3) == 1632 && read_digit(wire, 4) == 752);
		/* stddev_samp = 9223372036854775807 (dscale=0, weight=4) */
		assert(WelfordStddevStateOps::FinalizeVarNumeric(extreme_st, 0, false, true, has_val, wire, wire_len));
		assert(has_val && wire_len == 12);
		assert(((read_hdr(wire) >> 7) & 0x3Fu) == 0 && decode_short_weight(read_hdr(wire)) == 4);
		assert(read_digit(wire, 0) == 922 && read_digit(wire, 1) == 3372 &&
			   read_digit(wire, 2) == 368 && read_digit(wire, 3) == 5477 && read_digit(wire, 4) == 5807);

		/* Exact PG select_div_scale on (1, 2, 4): num=14, den=6 -> dscale=16, 2.3333333333333333 */
		alignas(8) uint8_t small_st[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(small_st);
		WelfordStddevStateOps::UpdateDecimalFinite(small_st, WideIntFromInt64(1));
		WelfordStddevStateOps::UpdateDecimalFinite(small_st, WideIntFromInt64(2));
		WelfordStddevStateOps::UpdateDecimalFinite(small_st, WideIntFromInt64(4));
		assert(WelfordStddevStateOps::FinalizeVarNumeric(small_st, 0, true, true, has_val, wire, wire_len));
		assert(has_val && wire_len == 12);
		assert(((read_hdr(wire) >> 7) & 0x3Fu) == 16 && decode_short_weight(read_hdr(wire)) == 0);
		assert(read_digit(wire, 0) == 2 && read_digit(wire, 1) == 3333 &&
			   read_digit(wire, 2) == 3333 && read_digit(wire, 3) == 3333 && read_digit(wire, 4) == 3333);

		/* 16-digit boundary (0, 0, 100000000): num=2e16 (w1=4,d1=2), den=6 (w2=0,d2=6)
		 * -> d1 <= d2 gives qweight=3 -> dscale=4: 3333333333333333.3333 (must not truncate to dscale=0) */
		alignas(8) uint8_t boundary_st[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(boundary_st);
		WelfordStddevStateOps::UpdateDecimalFinite(boundary_st, WideIntFromInt64(0));
		WelfordStddevStateOps::UpdateDecimalFinite(boundary_st, WideIntFromInt64(0));
		WelfordStddevStateOps::UpdateDecimalFinite(boundary_st, WideIntFromInt64(100000000));
		assert(WelfordStddevStateOps::FinalizeVarNumeric(boundary_st, 0, true, true, has_val, wire, wire_len));
		assert(has_val && wire_len == 12);
		assert(((read_hdr(wire) >> 7) & 0x3Fu) == 4 && decode_short_weight(read_hdr(wire)) == 3);
		for (int i = 0; i < 5; ++i)
			assert(read_digit(wire, i) == 3333);

		/* 18-digit variance (0, 1000000000): num=1e18 (w1=4,d1=100), den=2 (w2=0,d2=2)
		 * -> qweight=4 -> rscale=0; PG stddev_samp passes variance rscale=0 to sqrt_var -> 707106781 */
		alignas(8) uint8_t mid_st[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(mid_st);
		WelfordStddevStateOps::UpdateDecimalFinite(mid_st, WideIntFromInt64(0));
		WelfordStddevStateOps::UpdateDecimalFinite(mid_st, WideIntFromInt64(1000000000));
		assert(WelfordStddevStateOps::FinalizeVarNumeric(mid_st, 0, false, true, has_val, wire, wire_len));
		assert(has_val && wire_len == 8);
		assert(((read_hdr(wire) >> 7) & 0x3Fu) == 0 && decode_short_weight(read_hdr(wire)) == 2);
		assert(read_digit(wire, 0) == 7 && read_digit(wire, 1) == 710 && read_digit(wire, 2) == 6781);

		/* Fractional (0, 1): var_pop=0.25 (dscale=20, w=-1, d=[2500]), stddev_pop=0.5 (dscale=20, w=-1, d=[5000]) */
		alignas(8) uint8_t frac_st[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(frac_st);
		WelfordStddevStateOps::UpdateDecimalFinite(frac_st, WideIntFromInt64(0));
		WelfordStddevStateOps::UpdateDecimalFinite(frac_st, WideIntFromInt64(1));
		assert(WelfordStddevStateOps::FinalizeVarNumeric(frac_st, 0, true, false, has_val, wire, wire_len));
		assert(has_val && wire_len == 4);
		assert(((read_hdr(wire) >> 7) & 0x3Fu) == 20 && decode_short_weight(read_hdr(wire)) == -1 &&
			   read_digit(wire, 0) == 2500);
		assert(WelfordStddevStateOps::FinalizeVarNumeric(frac_st, 0, false, false, has_val, wire, wire_len));
		assert(has_val && wire_len == 4);
		assert(((read_hdr(wire) >> 7) & 0x3Fu) == 20 && decode_short_weight(read_hdr(wire)) == -1 &&
			   read_digit(wire, 0) == 5000);

		/* Zero variance/stddev & single-row NULL var_samp/stddev_samp */
		alignas(8) uint8_t single_st[WelfordStddevStateOps::kStateSize];
		WelfordStddevStateOps::Init(single_st);
		WelfordStddevStateOps::UpdateDecimalFinite(single_st, WideIntFromInt64(42));
		assert(WelfordStddevStateOps::FinalizeVarNumeric(single_st, 0, true, true, has_val, wire, wire_len));
		assert(!has_val && wire_len == 0);
		assert(WelfordStddevStateOps::FinalizeVarNumeric(single_st, 0, false, true, has_val, wire, wire_len));
		assert(!has_val && wire_len == 0);
		assert(WelfordStddevStateOps::FinalizeVarNumeric(single_st, 0, true, false, has_val, wire, wire_len));
		assert(has_val && wire_len == 2);
		assert(WelfordStddevStateOps::FinalizeVarNumeric(single_st, 0, false, false, has_val, wire, wire_len));
		assert(has_val && wire_len == 2);
	}
}

void
TestDecimalStringParsing()
{
	int8_t scale = -1;
	int64_t i64 = 0;
	NumericWideInt w = 0;
	bool is_wide = false;
	bool overflow = false;

	/* Scientific notation + underscores */
	assert(ParseDecimalStringScaled("1.5e2", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == 15000);

	assert(ParseDecimalStringScaled("-2.5e-1", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == -25);

	assert(ParseDecimalStringScaled("+1_000.2_5e1_0", 0, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 0 && !is_wide && i64 == 10002500000000LL);

	assert(ParseDecimalStringScaled(" .5e2 ", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == 5000);

	assert(ParseDecimalStringScaled("1.e2", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == 10000);

	/* Zero with large valid int32 exponent vs overflowing exponent */
	assert(ParseDecimalStringScaled("0e100000", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 2 && !is_wide && i64 == 0);

	assert(!ParseDecimalStringScaled("0e99999999999", 2, false, scale, i64, w, is_wide, &overflow));
	assert(overflow);

	assert(!ParseDecimalStringScaled("0e-99999999999", 2, false, scale, i64, w, is_wide, &overflow));
	assert(overflow);

	/* Syntax errors must NOT report overflow */
	assert(!ParseDecimalStringScaled("0e99999999999abc", 2, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow);

	/* Underflow / rounding */
	assert(ParseDecimalStringScaled("1e-300", 3, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 3 && !is_wide && i64 == 0);

	assert(ParseDecimalStringScaled("5e-4", 3, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 3 && !is_wide && i64 == 1);

	assert(ParseDecimalStringScaled("-4.99e-4", 3, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && scale == 3 && !is_wide && i64 == 0);

	/* Invalid underscore placements */
	for (const char *bad : {"_1", "1_", "1__0", "1_.5", "1._5", "1._", "._5",
							"1_e2", "1e_2", "1e2_", "1e+_", "1e2__3", "1e", ".e2", "-0_"})
	{
		assert(!ParseDecimalStringScaled(bad, 2, false, scale, i64, w, is_wide, &overflow));
		assert(!overflow);
	}

	/* Huge magnitude overflow */
	assert(!ParseDecimalStringScaled("1e40", 0, false, scale, i64, w, is_wide, &overflow));
	assert(overflow);
	assert(!ParseDecimalStringScaled("170141183460469231731687303715884105726", 0, false, scale, i64, w, is_wide, &overflow));
	assert(overflow);
	assert(ParseDecimalStringScaled("170141183460469231731687303715884105725", 0, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && is_wide && w == kDecimalInfinity - WideIntFromInt64(1));
	assert(ParseDecimalStringScaled("-170141183460469231731687303715884105727", 0, false, scale, i64, w, is_wide, &overflow));
	assert(!overflow && is_wide && w == -kDecimalNaN);
}

void
TestDecimalRoundOverflowAndScalePromotion()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const LogicalType dec38_25 = LogicalType::Decimal(38, 25);
	const LogicalType dec38_0 = LogicalType::Decimal(38, 0);
	const LogicalType dec38_38 = LogicalType::Decimal(38, 38);

	auto eval_round = [&](LogicalType in_t, LogicalType out_t, NumericWideInt val, int32_t digits) -> NumericWideInt {
		uint32_t special_flag = 1;
		decimal_special::Attach(&special_flag);
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		NumericWideInt *src = arena.EnsureInt128Slot(0);
		auto *sv = arena.EnsureValiditySlot(0);
		sv->set_all_valid();
		src[0] = val;
		src[1] = kDecimalInfinity;
		src[2] = kDecimalNaN;
		arena.SetDecimalMayHaveSpecial(0, true);

		ExprProgram p;
		const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kRoundDec, "round", {in_t}, out_t,
			KernelBindData::RoundDigits(digits)));
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.bind_data = KernelBindData::RoundDigits(digits);
		s.out = MakeStepOperand(1, out_t);
		std::vector<StepOperand> args{MakeStepOperand(0, in_t)};
		p.AppendStep(s, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		decimal_special::Detach();
		assert(arena.TryInt128Slot(1)[1] == kDecimalInfinity);
		assert(arena.TryInt128Slot(1)[2] == kDecimalNaN);
		return arena.TryInt128Slot(1)[0];
	};

	/* in_scale + (-target_digits) = 25 + 14 = 39 >= 39 -> 0 (no Pow10WideInt overflow), preserving Infinity/NaN */
	assert(eval_round(dec38_25, dec38_0, Pow10WideInt(36), -14) == WideIntFromInt64(0));
	assert(eval_round(dec38_25, dec38_0, -Pow10WideInt(36), -40) == WideIntFromInt64(0));
	/* Scale-38 near bank128 ceiling (abs_v + half would overflow without quotient/rem split): ~1.7014 -> 2 */
	assert(eval_round(dec38_38, dec38_0, kDecimalInfinity - WideIntFromInt64(2), 0) == WideIntFromInt64(2));
	assert(eval_round(dec38_38, dec38_0, -(kDecimalInfinity - WideIntFromInt64(2)), 0) == WideIntFromInt64(-2));
}

void
TestLikeTrailingEscape()
{
	auto expect_throws = [](const char *s, const char *pat, bool ci = false) {
		bool threw = false;
		try
		{
			(void) kernels::MatchSqlLikePattern(
				s, static_cast<uint32_t>(std::strlen(s)),
				pat, static_cast<uint32_t>(std::strlen(pat)), ci);
		}
		catch (const CoreEvalError &err)
		{
			threw = (err.code() == CoreErrorCode::INVALID_ESCAPE_SEQUENCE);
		}
		assert(threw);
	};
	auto expect_bool = [](const char *s, const char *pat, bool expected, bool ci = false) {
		assert(kernels::MatchSqlLikePattern(
			s, static_cast<uint32_t>(std::strlen(s)),
			pat, static_cast<uint32_t>(std::strlen(pat)), ci) == expected);
	};

	/* Error cases matching PostgreSQL */
	expect_throws("abc\\", "abc\\");
	expect_throws("a", "\\");
	expect_throws("ab", "a\\");
	expect_throws("a", "%_\\");
	expect_throws("ab", "a%\\");
	expect_throws("aa", "%a\\");
	expect_throws("ABC\\", "abc\\", true);

	/* Valid false cases matching PostgreSQL */
	expect_bool("", "\\", false);
	expect_bool("a", "b\\", false);
	expect_bool("a", "a\\", false);
	expect_bool("", "%\\", false);
	expect_bool("", "%_\\", false);
	expect_bool("a", "_\\", false);
	expect_bool("a", "%a\\", false);
	expect_bool("a", "a%\\", false);
	expect_bool("ab", "a_%", true);

	/* Escaped trailing backslash works normally */
	expect_bool("abc\\", "abc\\\\", true);
	expect_bool("x\\y\\", "%\\\\", true);

	/* NULL input with trailing backslash pattern must return NULL without throwing */
	{
		const FunctionRegistry &freg = FunctionRegistry::Instance();
		assert(freg.ResolveOverload("like", {LogicalType::Varchar(), LogicalType::Varchar()},
									LogicalType::Boolean(), KernelBindData::None()).properties.can_throw_on_active_row);

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		(void) arena.EnsureStringSlot(0);
		arena.EnsureValiditySlot(0)->set_null(0);
		arena.SetStringConstant(1, "\\", 1, false);

		ExprProgram p;
		const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLike, "like",
			{LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Boolean()));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(2, LogicalType::Boolean());
		std::vector<StepOperand> args{
			MakeStepOperand(0, LogicalType::Varchar()),
			MakeStepOperand(1, LogicalType::Varchar())};
		p.AppendStep(st, &args);
		p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p);
		assert(SlotIsNull(arena, 2, 0));
	}
}

void
TestBug28InfinityDateAddSub()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const int32_t kInf = std::numeric_limits<int32_t>::max();
	const int32_t kNegInf = std::numeric_limits<int32_t>::min();

	/* 1. Mixed +/-infinity + finite column batch: large offsets must preserve infinity sentinels */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		int32_t *d = arena.EnsureInt32Slot(0);
		int32_t *n_add = arena.EnsureInt32Slot(1);
		int32_t *n_sub = arena.EnsureInt32Slot(2);
		arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		arena.EnsureValiditySlot(2);

		d[0] = kInf;     n_add[0] = -10000000;   n_sub[0] = 10000000;
		d[1] = kNegInf;  n_add[1] = 2147483647;  n_sub[1] = -2147483647;
		d[2] = 100;      n_add[2] = 5;           n_sub[2] = 5;

		ExprProgram prog;
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateAddDays, "date_pli", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		const uint16_t f_sub = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateSubDays, "date_mii", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		SerializedExprStep s_add{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(3, LogicalType::Date()), 0, 0, 0};
		std::vector<StepOperand> a_add{MakeStepOperand(0, LogicalType::Date()), MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(s_add, &a_add);
		SerializedExprStep s_sub{StepKind::CALL_SCALAR, 0, f_sub, {}, 0, 0, MakeStepOperand(4, LogicalType::Date()), 0, 0, 0};
		std::vector<StepOperand> a_sub{MakeStepOperand(0, LogicalType::Date()), MakeStepOperand(2, LogicalType::Integer())};
		prog.AppendStep(s_sub, &a_sub);
		prog.exprs.push_back(BoundExprDesc{0, 1, 3, 0, 0});
		prog.exprs.push_back(BoundExprDesc{1, 1, 4, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);
		const int32_t *out_add = arena.TryInt32Slot(3);
		const int32_t *out_sub = arena.TryInt32Slot(4);
		assert(out_add[0] == kInf && out_sub[0] == kInf);
		assert(out_add[1] == kNegInf && out_sub[1] == kNegInf);
		assert(out_add[2] == 105 && out_sub[2] == 95);
	}

	/* 2. All-NULL batch must produce NULL cleanly without signed overflow UB */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 2;
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		(void) arena.EnsureInt32Slot(0);
		EvalValidityMask *dv = arena.EnsureValiditySlot(0);
		dv->set_null(0);
		dv->set_null(1);
		arena.SetInt32Constant(1, 10, false);

		ExprProgram prog;
		const uint16_t f_sub = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateSubDays, "date_mii", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		SerializedExprStep s_sub{StepKind::CALL_SCALAR, 0, f_sub, {}, 0, 0, MakeStepOperand(2, LogicalType::Date()), 0, 0, 0};
		std::vector<StepOperand> a_sub{MakeStepOperand(0, LogicalType::Date()), MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(s_sub, &a_sub);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		prog.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, prog);
		assert(SlotIsNull(arena, 2, 0) && SlotIsNull(arena, 2, 1));
	}

	/* 3. Finite date out-of-range overflow must still throw */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		arena.EnsureInt32Slot(0)[0] = 2145031940;
		arena.EnsureValiditySlot(0);
		arena.SetInt32Constant(1, 100, false);

		ExprProgram prog;
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kDateAddDays, "date_pli", {LogicalType::Date(), LogicalType::Integer()}, LogicalType::Date()));
		SerializedExprStep s_add{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(2, LogicalType::Date()), 0, 0, 0};
		std::vector<StepOperand> a_add{MakeStepOperand(0, LogicalType::Date()), MakeStepOperand(1, LogicalType::Integer())};
		prog.AppendStep(s_add, &a_add);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		prog.ResolveBindings();
		bool threw = false;
		try
		{
			ExprExecutor::Execute(ctx, batch, prog);
		}
		catch (const CoreEvalError &)
		{
			threw = true;
		}
		assert(threw);
	}
}

void
TestBug29ExtractInfiniteYearSpecial()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const LogicalType dec38_0 = LogicalType::Decimal(38, 0);
	const int32_t kInf = std::numeric_limits<int32_t>::max();
	const int32_t kNegInf = std::numeric_limits<int32_t>::min();

	/* 1. Dense flat batch: EXTRACT(YEAR FROM +/-infinity::date) + 1 */
	{
		uint32_t special_flag = 0;
		decimal_special::Attach(&special_flag);
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		int32_t *d = arena.EnsureInt32Slot(0);
		arena.EnsureValiditySlot(0);
		d[0] = kInf;
		d[1] = kNegInf;
		d[2] = 0; /* 2000-01-01 */
		arena.SetInt128Constant(2, WideIntFromInt64(1), false);

		ExprProgram prog;
		const uint16_t f_ext = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kExtractDateField, "extract_date",
			{LogicalType::Date()}, dec38_0,
			KernelBindData::Datetime(DatetimeField::YEAR)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec38_0, dec38_0}, dec38_0));
		SerializedExprStep s0{};
		s0.kind = StepKind::CALL_SCALAR;
		s0.func_binding_idx = f_ext;
		s0.bind_data = KernelBindData::Datetime(DatetimeField::YEAR);
		s0.out = MakeStepOperand(1, dec38_0);
		std::vector<StepOperand> a0{MakeStepOperand(0, LogicalType::Date())};
		prog.AppendStep(s0, &a0);
		SerializedExprStep s1{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(3, dec38_0), 0, 0, 0};
		std::vector<StepOperand> a1{MakeStepOperand(1, dec38_0), MakeStepOperand(2, dec38_0)};
		prog.AppendStep(s1, &a1);
		prog.exprs.push_back(BoundExprDesc{0, 2, 3, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);
		decimal_special::Detach();
		assert(special_flag == 1);
		assert(ctx.decimal_special_seen);
		assert(arena.DecimalMayHaveSpecial(1));
		const NumericWideInt *out = arena.TryInt128Slot(3);
		assert(out[0] == kDecimalInfinity);
		assert(out[1] == kDecimalNegInfinity);
		assert(out[2] == WideIntFromInt64(2001));
	}

	/* 2. Constant infinite date: EXTRACT(YEAR FROM 'infinity'::date) + 1 */
	{
		uint32_t special_flag = 0;
		decimal_special::Attach(&special_flag);
		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		arena.SetInt32Constant(0, kInf, false);
		arena.SetInt128Constant(2, WideIntFromInt64(1), false);

		ExprProgram prog;
		const uint16_t f_ext = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kExtractDateField, "extract_date",
			{LogicalType::Date()}, dec38_0,
			KernelBindData::Datetime(DatetimeField::YEAR)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec38_0, dec38_0}, dec38_0));
		SerializedExprStep s0{};
		s0.kind = StepKind::CALL_SCALAR;
		s0.func_binding_idx = f_ext;
		s0.bind_data = KernelBindData::Datetime(DatetimeField::YEAR);
		s0.out = MakeStepOperand(1, dec38_0);
		std::vector<StepOperand> a0{MakeStepOperand(0, LogicalType::Date())};
		prog.AppendStep(s0, &a0);
		SerializedExprStep s1{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(3, dec38_0), 0, 0, 0};
		std::vector<StepOperand> a1{MakeStepOperand(1, dec38_0), MakeStepOperand(2, dec38_0)};
		prog.AppendStep(s1, &a1);
		prog.exprs.push_back(BoundExprDesc{0, 2, 3, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);
		decimal_special::Detach();
		assert(special_flag == 1);
		assert(ctx.decimal_special_seen);
		assert(arena.DecimalMayHaveSpecial(1));
		assert(arena.IsConstant(3) && arena.ConstantInt128(3) == kDecimalInfinity);
	}
}

void
TestBug30BpcharMixedComparisons()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const LogicalType bp = LogicalType::Bpchar(0);
	const LogicalType vc = LogicalType::Varchar();

	auto make_eq_prog = [&](LogicalType l_t, LogicalType r_t) {
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpStrEqNe, "eq", {l_t, r_t}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::Cmp(CmpKind::EQ);
		st.out = MakeStepOperand(2, LogicalType::Boolean());
		std::vector<StepOperand> args{MakeStepOperand(0, l_t), MakeStepOperand(1, r_t)};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		prog.ResolveBindings();
		return prog;
	};

	auto check_pair = [&](LogicalType col_t, LogicalType cst_t,
						  const std::vector<const char *> &col_vals,
						  const char *cst_val,
						  const std::vector<bool> &expected,
						  bool col_on_left) {
		const uint16_t N = static_cast<uint16_t>(col_vals.size());
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		const uint8_t col_slot = col_on_left ? 0 : 1;
		const uint8_t cst_slot = col_on_left ? 1 : 0;
		EvalStringRef *col_refs = arena.EnsureStringSlot(col_slot);
		arena.EnsureValiditySlot(col_slot);
		for (uint16_t i = 0; i < N; ++i)
			col_refs[i] = arena.StoreStringBytes(col_vals[i], static_cast<uint32_t>(std::strlen(col_vals[i])));
		arena.SetStringConstant(cst_slot, cst_val, static_cast<uint32_t>(std::strlen(cst_val)), false);

		ExprProgram prog = col_on_left ? make_eq_prog(col_t, cst_t) : make_eq_prog(cst_t, col_t);
		ExprExecutor::Execute(ctx, batch, prog);
		const uint8_t *out = arena.TryUInt8Slot(2);
		for (uint16_t i = 0; i < N; ++i)
			assert((out[i] != 0) == expected[i]);

		uint16_t sel[16]{};
		const uint16_t got = ExprExecutor::Select(ctx, batch, prog, sel);
		size_t exp_cnt = 0;
		for (uint16_t i = 0; i < N; ++i)
		{
			if (expected[i])
			{
				assert(exp_cnt < got && sel[exp_cnt] == i);
				++exp_cnt;
			}
		}
		assert(got == exp_cnt);
	};

	/* 1. col(BPCHAR) vs const(VARCHAR) */
	const std::vector<const char *> bp_vals{"ab", "ab  ", "    ", "abcdefghij  ", "ab c  "};
	check_pair(bp, vc, bp_vals, "ab",         {true, true, false, false, false}, true);
	check_pair(bp, vc, bp_vals, "ab  ",       {false, false, false, false, false}, true);
	check_pair(bp, vc, bp_vals, "",           {false, false, true, false, false}, true);
	check_pair(bp, vc, bp_vals, "  ",         {false, false, false, false, false}, true);
	check_pair(bp, vc, bp_vals, "abcdefghij", {false, false, false, true, false}, true);
	check_pair(bp, vc, bp_vals, "abcdefghij ",{false, false, false, false, false}, true);

	/* 2. const(BPCHAR) vs col(VARCHAR) (col on right) */
	const std::vector<const char *> vc_vals{"ab", "ab  ", "", "  ", "abcdefghij", "abcdefghij  "};
	check_pair(vc, bp, vc_vals, "ab  ",         {true, false, false, false, false, false}, false);
	check_pair(vc, bp, vc_vals, "    ",         {false, false, true, false, false, false}, false);
	check_pair(vc, bp, vc_vals, "abcdefghij  ", {false, false, false, false, true, false}, false);

	/* 3. col(BPCHAR) vs col(VARCHAR) in both orders */
	for (bool bp_left : {true, false})
	{
		const std::vector<const char *> lhs{"ab  ", "ab  ", "  ", "  ", "abcdefghij  ", "abcdefghij  "};
		const std::vector<const char *> rhs{"ab",   "ab  ", "",   "  ", "abcdefghij",   "abcdefghij  "};
		const std::vector<bool> expected{true, false, true, false, true, false};
		const uint16_t N = static_cast<uint16_t>(lhs.size());
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		EvalStringRef *s0 = arena.EnsureStringSlot(0);
		EvalStringRef *s1 = arena.EnsureStringSlot(1);
		arena.EnsureValiditySlot(0);
		arena.EnsureValiditySlot(1);
		for (uint16_t i = 0; i < N; ++i)
		{
			const char *a = bp_left ? lhs[i] : rhs[i];
			const char *b = bp_left ? rhs[i] : lhs[i];
			s0[i] = arena.StoreStringBytes(a, static_cast<uint32_t>(std::strlen(a)));
			s1[i] = arena.StoreStringBytes(b, static_cast<uint32_t>(std::strlen(b)));
		}
		ExprProgram prog = bp_left ? make_eq_prog(bp, vc) : make_eq_prog(vc, bp);
		ExprExecutor::Execute(ctx, batch, prog);
		const uint8_t *out = arena.TryUInt8Slot(2);
		for (uint16_t i = 0; i < N; ++i)
			assert((out[i] != 0) == expected[i]);

		uint16_t sel[16]{};
		const uint16_t got = ExprExecutor::Select(ctx, batch, prog, sel);
		assert(got == 3 && sel[0] == 0 && sel[1] == 2 && sel[2] == 4);
	}
}

void
TestReviewFindingsCoreKernels()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* Finding 3A: DoubleToDecimalWide matches PG 18.3 FLT_DIG / DBL_DIG */
	{
		const LogicalType dec20_18 = LogicalType::Decimal(20, 18);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToDec, "cast", {LogicalType::Double()}, dec20_18));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(1, dec20_18);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Double())};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		arena.SetDoubleConstant(0, 0.1, false);
		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.IsConstant(1));
		NumericWideInt expect = WideIntFromInt64(1);
		for (int i = 0; i < 17; ++i)
			expect *= WideIntFromInt64(10);
		assert(arena.ConstantInt128(1) == expect);
	}
	{
		const LogicalType dec10_4 = LogicalType::Decimal(10, 4);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToDec, "cast", {LogicalType::Real()}, dec10_4));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.out = MakeStepOperand(1, dec10_4);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Real())};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		arena.SetFloat32Constant(0, 1.234549f, false);
		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.IsConstant(1) && arena.ConstantInt64(1) == 12346);
	}

	/* Finding 3B: Explicit NumericTypmod precision check on CastIntToDecFn */
	{
		const LogicalType dec18_0 = LogicalType::Decimal(18, 0);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToDec, "cast", {LogicalType::Bigint()}, dec18_0,
			KernelBindData::NumericTypmod(18, 0)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::NumericTypmod(18, 0);
		st.out = MakeStepOperand(1, dec18_0);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Bigint())};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog.ResolveBindings();

		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		arena.SetInt64Constant(0, 999999999999999999LL, false);
		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.ConstantInt64(1) == 999999999999999999LL);

		for (int64_t bad : {1000000000000000000LL, -1000000000000000000LL})
		{
			bool threw = false;
			arena.SetInt64Constant(0, bad, false);
			try
			{
				ExprExecutor::Execute(ctx, batch, prog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
	}

	/* Finding 6: 0x/0o/0b int literals, underscore rules, and target-type error messages */
	{
		auto eval_str_to_int = [&](const char *s, LogicalType dst_t, int64_t &out_v) {
			ExprProgram prog;
			const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCastStrToInt, "cast", {LogicalType::Varchar()}, dst_t));
			SerializedExprStep st{};
			st.kind = StepKind::CALL_SCALAR;
			st.func_binding_idx = fid;
			st.out = MakeStepOperand(1, dst_t);
			std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
			prog.AppendStep(st, &args);
			prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			prog.ResolveBindings();

			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetStringConstant(0, s, static_cast<uint32_t>(std::strlen(s)), false);
			ExprExecutor::Execute(ctx, batch, prog);
			out_v = (dst_t.id == LogicalTypeId::SMALLINT)
				? static_cast<int64_t>(arena.ConstantInt16(1))
				: ((dst_t.id == LogicalTypeId::INTEGER)
					   ? static_cast<int64_t>(arena.ConstantInt32(1))
					   : arena.ConstantInt64(1));
		};

		int64_t v = 0;
		eval_str_to_int("0x10", LogicalType::Integer(), v);
		assert(v == 16);
		eval_str_to_int("-0X_1a_F", LogicalType::Integer(), v);
		assert(v == -0x1af);
		eval_str_to_int("0o20", LogicalType::Integer(), v);
		assert(v == 16);
		eval_str_to_int("0o_7", LogicalType::Integer(), v);
		assert(v == 7);
		eval_str_to_int("0b1010", LogicalType::Integer(), v);
		assert(v == 10);
		eval_str_to_int("0b_101", LogicalType::Integer(), v);
		assert(v == 5);
		eval_str_to_int("-0x8000", LogicalType::Smallint(), v);
		assert(v == -32768);

		auto expect_err = [&](const char *s, LogicalType dst_t, CoreErrorCode code, const char *substr) {
			bool threw = false;
			int64_t dummy = 0;
			try
			{
				eval_str_to_int(s, dst_t, dummy);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == code && std::string(e.what()).find(substr) != std::string::npos);
			}
			assert(threw);
		};

		expect_err("0x8000", LogicalType::Smallint(), CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint");
		expect_err("abc", LogicalType::Smallint(), CoreErrorCode::INVALID_TEXT_REPRESENTATION, "smallint");
		expect_err("abc", LogicalType::Bigint(), CoreErrorCode::INVALID_TEXT_REPRESENTATION, "bigint");
		expect_err("abc", LogicalType::Integer(), CoreErrorCode::INVALID_TEXT_REPRESENTATION, "integer");
		for (const char *bad : {"0x", "0x_", "0x__1", "0x1_", "_123", "0o8", "0b2"})
			expect_err(bad, LogicalType::Integer(), CoreErrorCode::INVALID_TEXT_REPRESENTATION, "integer");
	}

	/* Round 2 R2-2 / R2-3: NumericTypmod overflow + Infinity rejection (NaN allowed) */
	{
		const LogicalType dec38_0 = LogicalType::Decimal(38, 0);
		ExprProgram prog;
		const uint16_t fid = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastDecToDec, "cast", {dec38_0}, dec38_0,
			KernelBindData::NumericTypmod(38, 0)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::NumericTypmod(38, 0);
		st.out = MakeStepOperand(1, dec38_0);
		std::vector<StepOperand> args{MakeStepOperand(0, dec38_0)};
		prog.AppendStep(st, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		prog.ResolveBindings();

		const NumericWideInt ok_9e37 = WideIntFromInt64(9) * Pow10WideInt(37);
		const NumericWideInt bad_14e37 = WideIntFromInt64(14) * Pow10WideInt(37);
		auto expect_dec_overflow = [&](NumericWideInt val) {
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetInt128Constant(0, val, false);
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, prog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		};

		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetInt128Constant(0, ok_9e37, false);
			ExprExecutor::Execute(ctx, batch, prog);
			assert(arena.ConstantInt128(1) == ok_9e37);
			arena.SetInt128Constant(0, kDecimalNaN, false);
			ExprExecutor::Execute(ctx, batch, prog);
			assert(arena.ConstantInt128(1) == kDecimalNaN);
		}
		expect_dec_overflow(bad_14e37);
		expect_dec_overflow(-bad_14e37);
		expect_dec_overflow(kDecimalInfinity);
		expect_dec_overflow(kDecimalNegInfinity);

		for (NumericWideInt bad_row : {bad_14e37, kDecimalInfinity})
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			NumericWideInt *src = arena.EnsureInt128Slot(0);
			arena.EnsureValiditySlot(0);
			src[0] = kDecimalNaN;
			src[1] = bad_row;
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, prog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
	}

	{
		const LogicalType dec10_2 = LogicalType::Decimal(10, 2);
		ExprProgram fprog;
		const uint16_t fid = fprog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastFloatToDec, "cast", {LogicalType::Double()}, dec10_2,
			KernelBindData::NumericTypmod(10, 2)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::NumericTypmod(10, 2);
		st.out = MakeStepOperand(1, dec10_2);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Double())};
		fprog.AppendStep(st, &args);
		fprog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		fprog.ResolveBindings();

		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetDoubleConstant(0, std::numeric_limits<double>::quiet_NaN(), false);
			ExprExecutor::Execute(ctx, batch, fprog);
			assert(arena.ConstantInt64(1) == kDecimal64NaN);
		}
		for (double inf_val : {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()})
		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetDoubleConstant(0, inf_val, false);
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, fprog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			double *src = arena.EnsureDoubleSlot(0);
			arena.EnsureValiditySlot(0);
			src[0] = 1.5;
			src[1] = std::numeric_limits<double>::infinity();
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, fprog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
	}

	{
		const LogicalType dec10_2 = LogicalType::Decimal(10, 2);
		ExprProgram sprog;
		const uint16_t fid = sprog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCastStrToDec, "cast", {LogicalType::Varchar()}, dec10_2,
			KernelBindData::NumericTypmod(10, 2)));
		SerializedExprStep st{};
		st.kind = StepKind::CALL_SCALAR;
		st.func_binding_idx = fid;
		st.bind_data = KernelBindData::NumericTypmod(10, 2);
		st.out = MakeStepOperand(1, dec10_2);
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
		sprog.AppendStep(st, &args);
		sprog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
		sprog.ResolveBindings();

		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetStringConstant(0, "NaN", 3, false);
			ExprExecutor::Execute(ctx, batch, sprog);
			assert(arena.ConstantInt64(1) == kDecimal64NaN);
		}
		for (const char *bad_inf : {"Infinity", "-Infinity", "-inf"})
		{
			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetStringConstant(0, bad_inf, static_cast<uint32_t>(std::strlen(bad_inf)), false);
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, sprog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			EvalStringRef *src = arena.EnsureStringSlot(0);
			arena.EnsureValiditySlot(0);
			src[0] = arena.StoreStringBytes("1.5", 3);
			src[1] = arena.StoreStringBytes("Infinity", 8);
			bool threw = false;
			try
			{
				ExprExecutor::Execute(ctx, batch, sprog);
			}
			catch (const CoreEvalError &e)
			{
				threw = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE &&
						 std::string(e.what()).find("numeric field overflow") != std::string::npos);
			}
			assert(threw);
		}
		{
			const LogicalType dec_uncon = LogicalType::Decimal(18, 3);
			ExprProgram uprog;
			const uint16_t ufid = uprog.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCastStrToDec, "cast", {LogicalType::Varchar()}, dec_uncon,
				KernelBindData::None()));
			SerializedExprStep ust{};
			ust.kind = StepKind::CALL_SCALAR;
			ust.func_binding_idx = ufid;
			ust.bind_data = KernelBindData::None();
			ust.out = MakeStepOperand(1, dec_uncon);
			std::vector<StepOperand> uargs{MakeStepOperand(0, LogicalType::Varchar())};
			uprog.AppendStep(ust, &uargs);
			uprog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			uprog.ResolveBindings();

			TestEvalBatchArena arena;
			arena.phys_count = 1;
			EvalBatch batch{1, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			arena.SetStringConstant(0, "-Infinity", 9, false);
			ExprExecutor::Execute(ctx, batch, uprog);
			assert(arena.ConstantInt64(1) == kDecimal64NegInfinity);
		}
	}
}

void
TestCrossTableOrEnvelopeAndUniqueKeyJoinStats()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const BoundFunction fn_like = freg.ResolveOverload(
		"like", {LogicalType::Varchar(), LogicalType::Varchar()},
		LogicalType::Boolean(), KernelBindData::None());
	assert(fn_like.IsValid());

	auto make_get = [](size_t tbl_idx, const char *name,
					   std::initializer_list<std::pair<const char *, LogicalType>> cols) {
		auto g = std::make_unique<yaap::LogicalGet>(
			yaap::TableIndex{tbl_idx},
			static_cast<unsigned int>(1000 + tbl_idx), name);
		size_t i = 0;
		for (const auto &kv : cols)
		{
			g->output_names.emplace_back(kv.first);
			g->output_types.push_back(yaap::ColumnTypeInfo{kv.second});
			g->projected_columns.push_back(yaap::ProjectionIndex{i++});
		}
		return g;
	};
	auto col_ref = [](size_t tbl, size_t col, const char *tname, const char *cname, LogicalType lt) {
		return std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{yaap::TableIndex{tbl}, yaap::ProjectionIndex{col}},
			tname, cname, lt);
	};
	auto make_like = [&](std::unique_ptr<yaap::Expression> col, const char *pat) {
		auto fn = std::make_unique<yaap::BoundFunctionExpression>(
			"like", fn_like, LogicalType::Boolean());
		fn->children.push_back(std::move(col));
		fn->children.push_back(std::make_unique<yaap::BoundConstantExpression>(
			yaap::core::Value::Varchar(pat)));
		return fn;
	};

	/* 1. Cross-table OR single-column + multi-column envelope extraction & trailing-escape guard */
	auto build_cross_or_plan = [&](const char *pat2) {
		auto g1 = make_get(1, "t1", {{"a", LogicalType::Integer()}, {"b", LogicalType::Integer()}});
		auto g2 = make_get(2, "t2", {{"k", LogicalType::Integer()}, {"s", LogicalType::Varchar()}});
		auto join = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		join->conditions.push_back(yaap::MakeBoundComparison(
			"=", col_ref(1, 0, "t1", "a", LogicalType::Integer()),
			col_ref(2, 0, "t2", "k", LogicalType::Integer())));
		join->children.push_back(std::move(g1));
		join->children.push_back(std::move(g2));

		auto b1 = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
		b1->children.push_back(yaap::MakeBoundComparison(
			"=", col_ref(1, 0, "t1", "a", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(1, "1"))));
		b1->children.push_back(yaap::MakeBoundComparison(
			">=", col_ref(1, 1, "t1", "b", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(10, "10"))));
		b1->children.push_back(make_like(col_ref(2, 1, "t2", "s", LogicalType::Varchar()), "%x"));

		auto b2 = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
		b2->children.push_back(yaap::MakeBoundComparison(
			"=", col_ref(1, 0, "t1", "a", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(2, "2"))));
		b2->children.push_back(yaap::MakeBoundComparison(
			">=", col_ref(1, 1, "t1", "b", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(20, "20"))));
		b2->children.push_back(make_like(col_ref(2, 1, "t2", "s", LogicalType::Varchar()), pat2));

		auto disj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
		disj->children.push_back(std::move(b1));
		disj->children.push_back(std::move(b2));

		auto filt = std::make_unique<yaap::LogicalFilter>();
		filt->expressions.push_back(std::move(disj));
		filt->children.push_back(std::move(join));
		return filt;
	};

	auto find_get = [](const auto &self, const yaap::LogicalOperator *op, size_t tbl_idx)
		-> const yaap::LogicalGet * {
		if (!op)
			return nullptr;
		if (op->type == yaap::LogicalOperatorType::LOGICAL_GET)
		{
			const auto *g = static_cast<const yaap::LogicalGet *>(op);
			if (g->table_index.index == tbl_idx)
				return g;
		}
		for (const auto &ch : op->children)
		{
			if (const auto *found = self(self, ch.get(), tbl_idx))
				return found;
		}
		return nullptr;
	};

	{
		yaap::PredicatePropagation prop;
		yaap::ScanFilterFolding fold;
		std::unique_ptr<yaap::LogicalOperator> plan = build_cross_or_plan("%y");
		plan = prop.Optimize(std::move(plan));
		plan = fold.Optimize(std::move(plan));

		const auto *g1 = find_get(find_get, plan.get(), 1);
		const auto *g2 = find_get(find_get, plan.get(), 2);
		assert(g1 != nullptr && g2 != nullptr);
		/* t1 gets single-column ORs on both columns (a, b) plus the correlated multi-column OR envelope */
		assert(g1->filters.size() == 3);
		/* t2 gets single-column LIKE OR envelope */
		assert(g2->filters.size() == 1);
	}
	{
		/* Dangling trailing escape in LIKE on t2 must NOT be extracted onto t2 before the join,
		 * while t1's exception-free envelopes remain safe to push down to t1. */
		yaap::PredicatePropagation prop;
		yaap::ScanFilterFolding fold;
		std::unique_ptr<yaap::LogicalOperator> bad_plan = build_cross_or_plan("bad\\");
		bad_plan = prop.Optimize(std::move(bad_plan));
		bad_plan = fold.Optimize(std::move(bad_plan));

		const auto *g1 = find_get(find_get, bad_plan.get(), 1);
		const auto *g2 = find_get(find_get, bad_plan.get(), 2);
		assert(g1 != nullptr && g2 != nullptr);
		assert(g1->filters.size() == 3 && g2->filters.empty());
	}

	/* 2. UniqueKeyInfo propagation, one-sided expr(L)=col_R cardinality & fresh LogicalProjection stats */
	class UniqueKeyStatsProvider final : public yaap::StatsProvider {
	public:
		bool PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out) const override
		{
			auto add_col = [&](size_t idx, const std::string &nm, size_t base_card, size_t ndv) {
				yaap::ColumnStats c{};
				c.binding = yaap::ColumnBinding{get.table_index, yaap::ProjectionIndex{idx}};
				c.base_cardinality = base_card;
				c.base_table_index = get.table_index.index;
				c.SetHasCatalogStats();
				c.distinct.distinct_count = ndv;
				c.base_distinct_count = ndv;
				c.filtered_distinct_count = ndv;
				c.table_name = get.table_name;
				c.column_name = nm;
				out.column_stats[idx] = c;
			};

			if (get.table_index.index == 1) /* su: 10,000 rows, PK(su_suppkey) */
			{
				out.cardinality = 10000;
				add_col(0, "su_suppkey", 10000, 10000);
				add_col(1, "su_nationkey", 10000, 5);
				yaap::CatalogUniqueKey uk;
				uk.columns.push_back(yaap::ProjectionIndex{0});
				uk.domain_cardinality = 10000;
				out.unique_keys.push_back(std::move(uk));
			}
			else if (get.table_index.index == 2) /* st: 10,000,000 rows, composite PK(s_w_id, s_i_id) */
			{
				out.cardinality = 10000000;
				add_col(0, "s_w_id", 10000000, 100);
				add_col(1, "s_i_id", 10000000, 100000);
				yaap::CatalogUniqueKey uk;
				uk.columns.push_back(yaap::ProjectionIndex{0});
				uk.columns.push_back(yaap::ProjectionIndex{1});
				uk.domain_cardinality = 10000000;
				out.unique_keys.push_back(std::move(uk));
			}
			else /* ol / l2: 30,000,000 rows */
			{
				out.cardinality = 30000000;
				add_col(0, "ol_w_id", 30000000, 100);
				add_col(1, "ol_i_id", 30000000, 100000);
			}
			return true;
		}

		double EstimateComparisonSelectivity(
			const yaap::ColumnStats &,
			const yaap::BoundConstantExpression *,
			const std::string &) const override
		{
			return 0.20; /* filters su from 10,000 -> 2,000 */
		}

		double EstimateCombinedSelectivity(
			const yaap::ColumnStats &,
			const std::vector<yaap::ColumnFilterConstraint> &) const override
		{
			return -1.0;
		}
	};

	{
		auto g_su = make_get(1, "su", {{"su_suppkey", LogicalType::Integer()},
									   {"su_nationkey", LogicalType::Integer()}});
		g_su->filters.push_back(yaap::MakeBoundComparison(
			"=", col_ref(1, 1, "su", "su_nationkey", LogicalType::Integer()),
			std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Integer(1, "1"))));
		auto g_st = make_get(2, "st", {{"s_w_id", LogicalType::Integer()},
									   {"s_i_id", LogicalType::Integer()}});
		auto g_ol = make_get(3, "ol", {{"ol_w_id", LogicalType::Integer()},
									   {"ol_i_id", LogicalType::Integer()}});

		/* Initial bad join order: (ol JOIN st) JOIN su, wrapped in LogicalProjection with stale 99B rows */
		auto j1 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		j1->conditions.push_back(yaap::MakeBoundComparison(
			"=", col_ref(3, 0, "ol", "ol_w_id", LogicalType::Integer()),
			col_ref(2, 0, "st", "s_w_id", LogicalType::Integer())));
		j1->conditions.push_back(yaap::MakeBoundComparison(
			"=", col_ref(3, 1, "ol", "ol_i_id", LogicalType::Integer()),
			col_ref(2, 1, "st", "s_i_id", LogicalType::Integer())));
		j1->children.push_back(std::move(g_ol));
		j1->children.push_back(std::move(g_st));

		auto j2 = std::make_unique<yaap::LogicalComparisonJoin>(yaap::JOIN_INNER);
		auto expr_lhs = yaap::MakeBoundBinaryArith(
			"+", col_ref(2, 0, "st", "s_w_id", LogicalType::Integer()),
			col_ref(2, 1, "st", "s_i_id", LogicalType::Integer()));
		j2->conditions.push_back(yaap::MakeBoundComparison(
			"=", std::move(expr_lhs),
			col_ref(1, 0, "su", "su_suppkey", LogicalType::Integer())));
		j2->children.push_back(std::move(j1));
		j2->children.push_back(std::move(g_su));

		auto proj = std::make_unique<yaap::LogicalProjection>(yaap::TableIndex{10});
		proj->estimated_cardinality = 99999999999ULL; /* stale pre-rewrite estimate */
		proj->output_names = {"ol_w_id"};
		proj->expressions.push_back(col_ref(3, 0, "ol", "ol_w_id", LogicalType::Integer()));
		proj->children.push_back(std::move(j2));

		UniqueKeyStatsProvider stats;
		yaap::LogicalOptimizer opt(&stats);
		auto optimized = opt.Optimize(std::move(proj));
		assert(optimized != nullptr);
		/* su(2,000 / 10,000) x st(10M) -> 2,000,000; x ol(30M) on preserved composite PK(10M) -> 6,000,000 */
		assert(optimized->estimated_cardinality >= 5500000 &&
			   optimized->estimated_cardinality <= 6500000);
	}
}

