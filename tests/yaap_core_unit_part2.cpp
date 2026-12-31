#include "yaap_core_unit_common.hpp"

void
TestPhase1B2ValidityMaskKernels()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. In-place IS_NULL and IS_NOT_NULL (out.slot == in.slot) across word boundaries in 2048-row batch. */
	const uint16_t boundaries[] = {0, 1, 63, 64, 65, 127, 128, 2047};
	auto is_boundary = [&](uint16_t r) {
		for (uint16_t b : boundaries)
			if (r == b) return true;
		return false;
	};
	for (bool check_is_null : {true, false})
	{
		TestEvalBatchArena arena;
		arena.phys_count = kTestChunkCap;
		EvalBatch batch{};
		batch.physical_count = kTestChunkCap;
		batch.arena = &arena;
		EvalCtx ctx{};

		int32_t *col = arena.EnsureInt32Slot(0);
		EvalValidityMask *vm = arena.EnsureValiditySlot(0);
		for (uint16_t r = 0; r < kTestChunkCap; ++r)
			col[r] = static_cast<int32_t>(r * 7);
		for (uint16_t b : boundaries)
			vm->set_null(b);

		ExprProgram prog;
		const NativeKernelId kid = check_is_null ? NativeKernelId::kIsNull : NativeKernelId::kIsNotNull;
		const char *kname = check_is_null ? "isnull" : "isnotnull";
		const uint16_t fn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			kid, kname, {LogicalType::Integer()}, LogicalType::Boolean()));
		StepOperand op_in_out = MakeStepOperand(0, LogicalType::Integer());
		StepOperand op_out_bool = MakeStepOperand(0, LogicalType::Boolean());
		std::vector<StepOperand> args{op_in_out};
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = fn;
		step.out = op_out_bool;
		prog.AppendStep(step, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 0, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);

		const uint8_t *out_vals = arena.TryUInt8Slot(0);
		const EvalValidityMask *out_vm = arena.TryValiditySlot(0);
		assert(out_vm == nullptr || out_vm->all_valid);
		for (uint16_t r = 0; r < kTestChunkCap; ++r)
		{
			assert(!SlotIsNull(arena, 0, r));
			const uint8_t expected = check_is_null
				? (is_boundary(r) ? 1 : 0)
				: (is_boundary(r) ? 0 : 1);
			assert(out_vals[r] == expected);
		}
	}

	/* 2. Dense and sparse 3-valued SQL BOOL_AND and BOOL_OR (all 9 combinations across word boundaries). */
	{
		TestEvalBatchArena arena;
		arena.phys_count = kTestChunkCap;
		EvalCtx ctx{};
		uint8_t *a = arena.EnsureUInt8Slot(0);
		uint8_t *b = arena.EnsureUInt8Slot(1);
		EvalValidityMask *av = arena.EnsureValiditySlot(0);
		EvalValidityMask *bv = arena.EnsureValiditySlot(1);
		for (uint16_t i = 0; i < kTestChunkCap; ++i)
		{
			const uint16_t la = static_cast<uint16_t>(i % 3);
			const uint16_t lb = static_cast<uint16_t>((i / 3) % 3);
			if (la == 2) av->set_null(i);
			else a[i] = (la == 1) ? 1 : 0;
			if (lb == 2) bv->set_null(i);
			else b[i] = (lb == 1) ? 1 : 0;
		}

		ExprProgram prog;
		const uint16_t f_and = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolAnd, "and", {LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean()));
		const uint16_t f_or = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolOr, "or", {LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean()));
		StepOperand oa = MakeStepOperand(0, LogicalType::Boolean());
		StepOperand ob = MakeStepOperand(1, LogicalType::Boolean());
		StepOperand oand = MakeStepOperand(2, LogicalType::Boolean());
		StepOperand oor = MakeStepOperand(3, LogicalType::Boolean());
		std::vector<StepOperand> args{oa, ob};
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_and, {}, 0, 0, oand, 0, 0, 0}, &args);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_or, {}, 0, 0, oor, 0, 0, 0}, &args);
		prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		prog.exprs.push_back(BoundExprDesc{1, 1, 3, 0, 0});
		prog.ResolveBindings();

		auto verify_row = [&](uint16_t i, uint8_t and_slot, uint8_t or_slot) {
			const bool ln = av->row_is_null(i), rn = bv->row_is_null(i);
			const bool lv = a[i] != 0, rv = b[i] != 0;
			if ((!ln && !lv) || (!rn && !rv))
				assert(!SlotIsNull(arena, and_slot, i) && arena.TryUInt8Slot(and_slot)[i] == 0);
			else if (ln || rn)
				assert(SlotIsNull(arena, and_slot, i));
			else
				assert(!SlotIsNull(arena, and_slot, i) && arena.TryUInt8Slot(and_slot)[i] == 1);

			if ((!ln && lv) || (!rn && rv))
				assert(!SlotIsNull(arena, or_slot, i) && arena.TryUInt8Slot(or_slot)[i] == 1);
			else if (ln || rn)
				assert(SlotIsNull(arena, or_slot, i));
			else
				assert(!SlotIsNull(arena, or_slot, i) && arena.TryUInt8Slot(or_slot)[i] == 0);
		};

		/* Dense 2048 rows */
		EvalBatch dense_batch{kTestChunkCap, false, nullptr, 0, &arena};
		ExprExecutor::Execute(ctx, dense_batch, prog);
		for (uint16_t i = 0; i < kTestChunkCap; ++i)
			verify_row(i, 2, 3);

		/* Sparse selection (< 25%) hitting all 9 combinations across word boundaries */
		uint16_t sel[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 63, 64, 65, 66, 127, 128, 2045, 2046, 2047};
		const uint16_t sel_n = static_cast<uint16_t>(sizeof(sel) / sizeof(sel[0]));
		EvalBatch sparse_batch{kTestChunkCap, true, sel, sel_n, &arena};
		ExprExecutor::Execute(ctx, sparse_batch, prog);
		for (uint16_t k = 0; k < sel_n; ++k)
			verify_row(sel[k], 2, 3);
	}

	/* 3. CASE WHEN multi-branch preserving validity across distinct active-row subsets and word boundaries. */
	{
		constexpr uint16_t N = 135; /* spans words 0, 1, 2 */
		TestEvalBatchArena arena;
		arena.phys_count = N;
		EvalBatch batch{N, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		int32_t *c = arena.EnsureInt32Slot(0);
		int32_t *a = arena.EnsureInt32Slot(1);
		EvalValidityMask *av = arena.EnsureValiditySlot(1);
		int32_t *b = arena.EnsureInt32Slot(2); /* slot 2 has NO validity slot allocated (always valid) */
		for (uint16_t i = 0; i < N; ++i)
		{
			c[i] = static_cast<int32_t>(i % 4);
			a[i] = static_cast<int32_t>(i * 100);
			if (i % 8 == 0) av->set_null(i);
			b[i] = static_cast<int32_t>(i + 50);
		}
		c[127] = 2; /* ensure boundary 127 tests CONST_NULL branch */

		ExprProgram prog;
		const uint16_t f_eq = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "eq", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "add", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Integer()));

		StepOperand op_c = MakeStepOperand(0, LogicalType::Integer());
		StepOperand op_a = MakeStepOperand(1, LogicalType::Integer());
		StepOperand op_b = MakeStepOperand(2, LogicalType::Integer());
		StepOperand op_k0 = MakeStepOperand(3, LogicalType::Integer());
		StepOperand op_cond0 = MakeStepOperand(4, LogicalType::Boolean());
		StepOperand op_k1 = MakeStepOperand(5, LogicalType::Integer());
		StepOperand op_cond1 = MakeStepOperand(6, LogicalType::Boolean());
		StepOperand op_k10 = MakeStepOperand(7, LogicalType::Integer());
		StepOperand op_b10 = MakeStepOperand(8, LogicalType::Integer());
		StepOperand op_k2 = MakeStepOperand(9, LogicalType::Integer());
		StepOperand op_cond2 = MakeStepOperand(10, LogicalType::Boolean());
		StepOperand op_nullv = MakeStepOperand(11, LogicalType::Integer());
		StepOperand op_k1000 = MakeStepOperand(12, LogicalType::Integer());
		StepOperand op_b1000 = MakeStepOperand(13, LogicalType::Integer());
		StepOperand op_out = MakeStepOperand(14, LogicalType::Integer());

		auto add_const_i32 = [&](const StepOperand &dst, int32_t v) {
			SerializedExprStep s{};
			s.kind = StepKind::CONST_INT32;
			s.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(v));
			s.out = dst;
			prog.AppendStep(s);
		};
		auto add_eq = [&](const StepOperand &rhs, const StepOperand &dst) {
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = f_eq;
			s.bind_data = KernelBindData::Cmp(CmpKind::EQ);
			s.out = dst;
			std::vector<StepOperand> args{op_c, rhs};
			prog.AppendStep(s, &args);
		};

		/* Step 0 */
		prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_BEGIN, 0, 0, {}, 0, 0, op_out, 0, 0, 0});
		/* Step 1-4: WHEN c = 0 THEN a (mixed NULLs) */
		add_const_i32(op_k0, 0);
		add_eq(op_k0, op_cond0);
		{
			std::vector<StepOperand> ta{op_cond0};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_THEN, 0, 0, {}, 0, 0, op_out, 0, 0, 1}, &ta);
			std::vector<StepOperand> ca{op_a};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_COMMIT_BRANCH, 0, 0, {}, 0, 0, op_out, 0, 0, 14}, &ca);
		}
		/* Step 5-10: WHEN c = 1 THEN b + 10 (all-valid subset; must not clobber branch 0 NULLs) */
		add_const_i32(op_k1, 1);
		add_eq(op_k1, op_cond1);
		{
			std::vector<StepOperand> ta{op_cond1};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_THEN, 0, 0, {}, 0, 0, op_out, 0, 0, 3}, &ta);
			add_const_i32(op_k10, 10);
			std::vector<StepOperand> ba{op_b, op_k10};
			prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, op_b10, 0, 0, 0}, &ba);
			std::vector<StepOperand> ca{op_b10};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_COMMIT_BRANCH, 0, 0, {}, 0, 0, op_out, 0, 0, 8}, &ca);
		}
		/* Step 11-15: WHEN c = 2 THEN NULL (CONST_NULL subset; must not wipe non-null bits) */
		add_const_i32(op_k2, 2);
		add_eq(op_k2, op_cond2);
		{
			std::vector<StepOperand> ta{op_cond2};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_THEN, 0, 0, {}, 0, 0, op_out, 0, 0, 2}, &ta);
			prog.AppendStep(SerializedExprStep{StepKind::CONST_NULL, 0, 0, {}, 0, 0, op_nullv, 0, 0, 0});
			std::vector<StepOperand> ca{op_nullv};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_COMMIT_BRANCH, 0, 0, {}, 0, 0, op_out, 0, 0, 3}, &ca);
		}
		/* Step 16-18: ELSE b + 1000 */
		add_const_i32(op_k1000, 1000);
		{
			std::vector<StepOperand> ea{op_b, op_k1000};
			prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, op_b1000, 0, 0, 0}, &ea);
			std::vector<StepOperand> ca{op_b1000};
			prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_COMMIT_BRANCH, 0, 0, {}, 0, 0, op_out, 0, 0, 0}, &ca);
		}
		/* Step 19 */
		prog.AppendStep(SerializedExprStep{StepKind::MASK_CASE_END, 0, 0, {}, 0, 0, op_out, 0, 0, 0});

		prog.exprs.push_back(BoundExprDesc{0, static_cast<uint16_t>(prog.steps.size()), op_out.slot, 0, 0});
		prog.ResolveBindings();

		ExprExecutor::Execute(ctx, batch, prog);

		const int32_t *out = arena.TryInt32Slot(op_out.slot);
		for (uint16_t i = 0; i < N; ++i)
		{
			if (c[i] == 0)
			{
				if (i % 8 == 0)
					assert(SlotIsNull(arena, op_out.slot, i));
				else
					assert(!SlotIsNull(arena, op_out.slot, i) && out[i] == static_cast<int32_t>(i * 100));
			}
			else if (c[i] == 1)
			{
				assert(!SlotIsNull(arena, op_out.slot, i) && out[i] == static_cast<int32_t>(i + 60));
			}
			else if (c[i] == 2)
			{
				assert(SlotIsNull(arena, op_out.slot, i));
			}
			else
			{
				assert(!SlotIsNull(arena, op_out.slot, i) && out[i] == static_cast<int32_t>(i + 1050));
			}
		}
	}
}

void
TestPhase1B3NativeBanksAndInt128()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. INT16 arithmetic + checked overflow/div0 + comparison */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		int16_t *a = arena.EnsureInt16Slot(0);
		int16_t *b = arena.EnsureInt16Slot(1);
		a[0] = 300; b[0] = -50;
		a[1] = -20; b[1] = 7;
		a[2] = 30000; b[2] = 2000;

		ExprProgram ok_prog;
		const uint16_t f_add = ok_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI16Checked, "add", {LogicalType::Smallint(), LogicalType::Smallint()}, LogicalType::Smallint()));
		const uint16_t f_lt = ok_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI16, "lt", {LogicalType::Smallint(), LogicalType::Smallint()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::LT)));
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Smallint()), MakeStepOperand(1, LogicalType::Smallint())};
		ok_prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(2, LogicalType::Smallint()), 0, 0, 0}, &args);
		ok_prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_lt, {}, 0, 0, MakeStepOperand(3, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::LT)}, &args);
		ok_prog.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		ok_prog.exprs.push_back(BoundExprDesc{1, 1, 3, 0, 0});
		ok_prog.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, ok_prog);
		assert(arena.TryInt16Slot(2)[0] == 250 && arena.TryInt16Slot(2)[1] == -13 && arena.TryInt16Slot(2)[2] == 32000);
		assert(arena.TryUInt8Slot(3)[0] == 0 && arena.TryUInt8Slot(3)[1] == 1 && arena.TryUInt8Slot(3)[2] == 0);

		a[2] = std::numeric_limits<int16_t>::max();
		b[2] = 1;
		bool caught_ov = false;
		try { ExprExecutor::Execute(ctx, batch, ok_prog); }
		catch (const CoreEvalError &e) { caught_ov = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); }
		assert(caught_ov);
	}

	/* 2. UINT8 unsigned kCmpU8 (0 < 255) & UINT32 kCmpU32 (3e9 > 2e9 > 10) */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 2;
		EvalBatch batch{2, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		uint8_t *u8a = arena.EnsureUInt8Slot(0);
		uint8_t *u8b = arena.EnsureUInt8Slot(1);
		u8a[0] = 0;   u8b[0] = 255;
		u8a[1] = 200; u8b[1] = 100;

		uint32_t *u32a = arena.EnsureUInt32Slot(2);
		uint32_t *u32b = arena.EnsureUInt32Slot(3);
		u32a[0] = 3000000000u; u32b[0] = 10u;
		u32a[1] = 2000000000u; u32b[1] = 3000000000u;

		ExprProgram prog;
		const uint16_t f_u8 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpU8, "lt", {LogicalType::SingleByteChar(), LogicalType::SingleByteChar()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::LT)));
		const uint16_t f_u32 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpU32, "gt", {LogicalType::UInteger(), LogicalType::UInteger()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));
		std::vector<StepOperand> a8{MakeStepOperand(0, LogicalType::SingleByteChar()), MakeStepOperand(1, LogicalType::SingleByteChar())};
		std::vector<StepOperand> a32{MakeStepOperand(2, LogicalType::UInteger()), MakeStepOperand(3, LogicalType::UInteger())};
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_u8, {}, 0, 0, MakeStepOperand(4, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::LT)}, &a8);
		prog.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_u32, {}, 0, 0, MakeStepOperand(5, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::GT)}, &a32);
		prog.exprs.push_back(BoundExprDesc{0, 1, 4, 0, 0});
		prog.exprs.push_back(BoundExprDesc{1, 1, 5, 0, 0});
		prog.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, prog);
		assert(arena.TryUInt8Slot(4)[0] == 1 && arena.TryUInt8Slot(4)[1] == 0);
		assert(arena.TryUInt8Slot(5)[0] == 1 && arena.TryUInt8Slot(5)[1] == 0);
	}

	/* 3. FLOAT32 native arithmetic, overflow, underflow, div0 & PG NaN comparison */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 3;
		EvalBatch batch{3, false, nullptr, 0, &arena};
		EvalCtx ctx{};

		uint32_t qnan32_bits = 0x7FC00000u;
		float qnan32 = 0.0f;
		std::memcpy(&qnan32, &qnan32_bits, sizeof(float));

		float *fa = arena.EnsureFloat32Slot(0);
		float *fb = arena.EnsureFloat32Slot(1);
		fa[0] = qnan32; fa[1] = -0.0f; fa[2] = 6.0f;
		fb[0] = std::numeric_limits<float>::infinity(); fb[1] = 0.0f; fb[2] = 2.0f;

		ExprProgram cmp_p;
		const uint16_t f_eq = cmp_p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpF32, "eq", {LogicalType::Real(), LogicalType::Real()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t f_gt = cmp_p.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpF32, "gt", {LogicalType::Real(), LogicalType::Real()}, LogicalType::Boolean(),
			KernelBindData::Cmp(CmpKind::GT)));
		std::vector<StepOperand> fargs{MakeStepOperand(0, LogicalType::Real()), MakeStepOperand(1, LogicalType::Real())};
		cmp_p.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_eq, {}, 0, 0, MakeStepOperand(2, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::EQ)}, &fargs);
		cmp_p.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_gt, {}, 0, 0, MakeStepOperand(3, LogicalType::Boolean()), 0, 0, 0, KernelBindData::Cmp(CmpKind::GT)}, &fargs);
		cmp_p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
		cmp_p.exprs.push_back(BoundExprDesc{1, 1, 3, 0, 0});
		cmp_p.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, cmp_p);
		assert(arena.TryUInt8Slot(2)[0] == 0 && arena.TryUInt8Slot(2)[1] == 1 && arena.TryUInt8Slot(2)[2] == 0);
		assert(arena.TryUInt8Slot(3)[0] == 1 && arena.TryUInt8Slot(3)[1] == 0 && arena.TryUInt8Slot(3)[2] == 1);

		/* Overflow, underflow, div0 */
		auto run_f32_throw = [&](NativeKernelId kid, float lv, float rv, CoreErrorCode exp_code) {
			TestEvalBatchArena a2;
			a2.phys_count = 1;
			EvalBatch b2{1, false, nullptr, 0, &a2};
			a2.EnsureFloat32Slot(0)[0] = lv;
			a2.EnsureFloat32Slot(1)[0] = rv;
			ExprProgram p2;
			const uint16_t fk = p2.AddFuncBinding(freg.MakeNativeBoundFunction(
				kid, "f32", {LogicalType::Real(), LogicalType::Real()}, LogicalType::Real()));
			std::vector<StepOperand> args2{MakeStepOperand(0, LogicalType::Real()), MakeStepOperand(1, LogicalType::Real())};
			p2.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, fk, {}, 0, 0, MakeStepOperand(2, LogicalType::Real()), 0, 0, 0}, &args2);
			p2.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
			p2.ResolveBindings();
			bool caught = false;
			try { ExprExecutor::Execute(ctx, b2, p2); }
			catch (const CoreEvalError &e) { caught = (e.code() == exp_code); }
			assert(caught);
		};
		run_f32_throw(NativeKernelId::kAddF32, 3.0e38f, 3.0e38f, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		run_f32_throw(NativeKernelId::kMulF32, 1.0e-25f, 1.0e-25f, CoreErrorCode::NUMERIC_OUT_OF_RANGE);
		run_f32_throw(NativeKernelId::kDivF32, 5.0f, 0.0f, CoreErrorCode::DIVISION_BY_ZERO);
	}

	/* 4. DECIMAL(18,2) overflow check vs DECIMAL(38,2) INT128 success */
	{
		TestEvalBatchArena arena;
		arena.phys_count = 1;
		EvalBatch batch{1, false, nullptr, 0, &arena};
		EvalCtx ctx{};
		const LogicalType dec18 = LogicalType::Decimal(18, 2);
		arena.EnsureInt64Slot(0)[0] = 6000000000000000000LL;
		arena.EnsureInt64Slot(1)[0] = 6000000000000000000LL;

		ExprProgram p18;
		const uint16_t f_add = p18.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec18, dec18}, dec18));
		std::vector<StepOperand> args18{MakeStepOperand(0, dec18), MakeStepOperand(1, dec18)};
		p18.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add, {}, 0, 0, MakeStepOperand(2, dec18), 0, 0, 0}, &args18);
		p18.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		p18.ResolveBindings();
		bool caught_dec18 = false;
		try { ExprExecutor::Execute(ctx, batch, p18); }
		catch (const CoreEvalError &e) { caught_dec18 = (e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE); }
		assert(caught_dec18);

		const LogicalType dec38 = LogicalType::Decimal(38, 2);
		arena.EnsureInt128Slot(0)[0] = WideIntFromInt64(6000000000000000000LL);
		arena.EnsureInt128Slot(1)[0] = WideIntFromInt64(6000000000000000000LL);
		ExprProgram p38;
		const uint16_t f_add38 = p38.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddDec, "add", {dec38, dec38}, dec38));
		std::vector<StepOperand> args38{MakeStepOperand(0, dec38), MakeStepOperand(1, dec38)};
		p38.AppendStep(SerializedExprStep{StepKind::CALL_SCALAR, 0, f_add38, {}, 0, 0, MakeStepOperand(2, dec38), 0, 0, 0}, &args38);
		p38.exprs.push_back(BoundExprDesc{0, 1, 2, 2, 0});
		p38.ResolveBindings();
		ExprExecutor::Execute(ctx, batch, p38);
		assert(arena.TryInt128Slot(2)[0] == WideIntFromInt64(6000000000000000000LL) * 2);
	}
}

void
TestPhase1C_T4_F5_F1()
{
	/* T4: Timetz, Interval, UnconstrainedDecimal, and nested TypeRegistry dedup */
	{
		static_assert(sizeof(LogicalType) == 16);
		static_assert(sizeof(KernelBindData) == 16);

		LogicalType tz = LogicalType::Timetz();
		assert(tz.id == LogicalTypeId::TIMETZ);
		assert(tz.physical_type == PhysicalType::FIXED_BYTES);
		assert(tz.fixed_byte_len == 12);
		assert(tz.IsDateOrTimestamp());

		LogicalType iv = LogicalType::Interval();
		assert(iv.id == LogicalTypeId::INTERVAL);
		assert(iv.physical_type == PhysicalType::FIXED_BYTES);
		assert(iv.fixed_byte_len == 16);

		LogicalType udec = LogicalType::Decimal(18, 3);
		assert(!udec.IsUnconstrainedDecimal());
		udec.flags |= kFlagUnconstrainedDecimal;
		assert(udec.IsUnconstrainedDecimal());

		TypeRegistry reg;
		LogicalType l1 = reg.RegisterList(LogicalType::Integer());
		LogicalType l2 = reg.RegisterList(LogicalType::Integer());
		assert(l1.IsNested() && l1.id == LogicalTypeId::LIST);
		assert(l1.ext_handle >= kFirstNestedTypeHandle);
		assert(l1.ext_handle == l2.ext_handle);
		assert(reg.Find(l1.ext_handle) == nullptr);
		const NestedTypeDescriptor *nd = reg.FindNested(l1.ext_handle);
		assert(nd != nullptr && nd->kind == LogicalTypeId::LIST &&
			   nd->children.size() == 1 && nd->children[0].type == LogicalType::Integer());

		LogicalType a1 = reg.RegisterArray(LogicalType::Double());
		LogicalType a2 = reg.RegisterArray(LogicalType::Double());
		LogicalType a3 = reg.RegisterArray(LogicalType::Bigint());
		assert(a1.IsNested() && a1.id == LogicalTypeId::ARRAY);
		assert(a1.ext_handle == a2.ext_handle && a1.ext_handle != a3.ext_handle);
		const NestedTypeDescriptor *ad = reg.FindNested(a1.ext_handle);
		assert(ad != nullptr && ad->kind == LogicalTypeId::ARRAY &&
			   ad->children.size() == 1 && ad->children[0].type == LogicalType::Double());

		LogicalType s1 = reg.RegisterStruct({{"k", LogicalType::Integer()}, {"v", l1}});
		LogicalType s2 = reg.RegisterStruct({{"k", LogicalType::Integer()}, {"v", l1}});
		assert(s1.IsNested() && s1.id == LogicalTypeId::STRUCT);
		assert(s1.ext_handle == s2.ext_handle);
		const NestedTypeDescriptor *sd = reg.FindNested(s1.ext_handle);
		assert(sd != nullptr && sd->children.size() == 2 && sd->children[1].name == "v");
		assert(reg.NestedSize() == 4);
	}

	/* F5 + F1: leakproof, KernelBindData, full LogicalType signatures, ResolveOverload & ResolveByHash */
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	{
		assert(freg.OverloadCount() > 0);
		bool found = false;
		const LogicalType dec15_2 = LogicalType::Decimal(15, 2);
		BoundFunction bf = freg.ResolveOverload("+", {dec15_2, dec15_2}, dec15_2, KernelBindData::None(), &found);
		assert(found && bf.IsNative() && bf.native_kernel_id == NativeKernelId::kAddDec);
		assert(bf.kernel_hash != 0 && bf.canonical_name == "arith.add_dec");
		assert(bf.kernel_hash == Fnv1a64(bf.canonical_name));
		assert(bf.signature.arg_types.size() == 2 && bf.signature.arg_types[0] == dec15_2);
		assert(bf.signature.return_type == dec15_2);
		assert(!bf.properties.leakproof); /* checked arithmetic throws on overflow */

		bool found_cmp = false;
		BoundFunction cbf = freg.ResolveOverload(
			"=", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Boolean(),
			KernelBindData::None(), &found_cmp);
		assert(found_cmp && cbf.properties.leakproof);
		assert(cbf.bind_data == KernelBindData::Cmp(CmpKind::EQ));
		assert(cbf.bind_data.Hash() != KernelBindData::Cmp(CmpKind::NE).Hash());

		assert(freg.ResolveByHash(cbf.kernel_hash, cbf.canonical_name) != nullptr);
		assert(freg.ResolveByHash(cbf.kernel_hash, "wrong.name") == nullptr);
		assert(freg.ResolveByHash(cbf.kernel_hash ^ 1ULL, cbf.canonical_name) == nullptr);

		/* Verify SerializedFunctionBinding preserves hash + full Decimal LogicalType + fail-loud mismatch */
		ExprProgram prog;
		(void) prog.AddFuncBinding(bf);
		assert(prog.func_bindings.size() == 1);
		assert(prog.func_bindings[0].kernel_hash == bf.kernel_hash);
		assert(prog.func_bindings[0].sig_return_type == dec15_2);
		assert(prog.func_bindings[0].sig_arg_types[0] == dec15_2);
		prog.ResolveBindings();

		prog.func_bindings[0].kernel_hash ^= 0x1234ULL;
		bool caught_mismatch = false;
		try { prog.ResolveBindings(); }
		catch (const CoreEvalError &) { caught_mismatch = true; }
		assert(caught_mismatch);
	}
}

void
TestPhase1C_E2()
{
	using yaap::core::Value;

	/* 1. core::Value factories, equality, and hashing */
	{
		Value vi = Value::Integer(42, "42");
		Value vi2 = Value::Integer(42, "42");
		Value vb = Value::Bigint(42, "42");
		Value vnull = Value::Null(LogicalType::Integer());
		assert(!vi.IsNull() && vi.HasInt64() && vi.GetInt64() == 42 && vi.Text() == "42");
		assert(vi.Equals(vi2) && vi.Hash() == vi2.Hash());
		assert(!vi.Equals(vb));
		assert(vnull.IsNull() && !vnull.Equals(vi));
		assert(Value::Null(LogicalType::Integer()).Equals(vnull));

		Value vdec1 = Value::Decimal(12345, 10, 2, "123.45");
		Value vdec2 = Value::Decimal(12345, 10, 2, "123.45");
		Value vdec3 = Value::Decimal(12345, 12, 2, "123.45");
		assert(vdec1.Equals(vdec2) && vdec1.Hash() == vdec2.Hash());
		assert(!vdec1.Equals(vdec3));

		const NumericWideInt huge = (static_cast<NumericWideInt>(1) << 70) + 7;
		Value vhuge = Value::DecimalWide(huge, 38, 2, "huge");
		assert(vhuge.HasInt128() && vhuge.GetInt128() == huge);
		assert(vhuge.Equals(Value::DecimalWide(huge, 38, 2, "huge")));

		Value vstr = Value::Varchar("hello");
		Value vfrom = Value::FromText(LogicalType::Varchar(), "hello", false);
		Value vraw = Value::FixedBytes(std::string("\x01\x02\x03\x04", 4), LogicalType::Interval());
		assert(vstr.HasRawBytes() && vstr.GetRawBytes() == "hello" && vstr.Text() == "hello");
		assert(!vfrom.HasRawBytes() && vfrom.Text() == "hello");
		assert(vraw.HasRawBytes() && vraw.GetRawBytes().size() == 4);
		assert(vraw.Equals(Value::FixedBytes(std::string("\x01\x02\x03\x04", 4), LogicalType::Interval())));
	}

	/* 2. BoundCaseExpression & BoundCastExpression AST Copy / Equals / Hash */
	{
		const FunctionRegistry &freg = FunctionRegistry::Instance();
		bool found_add = false;
		BoundFunction add_fn = freg.ResolveOverload(
			"+", {LogicalType::Bigint(), LogicalType::Bigint()}, LogicalType::Bigint(),
			KernelBindData::None(), &found_add);
		assert(found_add);
		bool found_eq = false;
		BoundFunction eq_fn = freg.ResolveOverload(
			"=", {LogicalType::Bigint(), LogicalType::Bigint()}, LogicalType::Boolean(),
			KernelBindData::None(), &found_eq);
		assert(found_eq);
		BoundFunction cast_fn = freg.MakeNativeBoundFunction(
			NativeKernelId::kCastIntToInt, "cast", {LogicalType::Integer()}, LogicalType::Bigint());
		assert(cast_fn.IsValid());

		auto make_case = [&]() {
			auto cs = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Bigint());
			yaap::CaseCheck chk;
			auto col = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}},
				"t", "x", LogicalType::Bigint());
			auto zero = std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(0, "0"));
			auto eq = std::make_unique<yaap::BoundFunctionExpression>(
				"=", eq_fn, LogicalType::Boolean());
			eq->children.push_back(std::move(col));
			eq->children.push_back(std::move(zero));
			chk.when_expr = std::move(eq);

			auto cast = std::make_unique<yaap::BoundCastExpression>(
				std::make_unique<yaap::BoundConstantExpression>(Value::Integer(10, "10")),
				LogicalType::Bigint(),
				cast_fn,
				false);
			chk.then_expr = std::move(cast);
			cs->case_checks.push_back(std::move(chk));

			auto else_fn = std::make_unique<yaap::BoundFunctionExpression>(
				"+", add_fn, LogicalType::Bigint());
			else_fn->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{yaap::TableIndex{0}, yaap::ProjectionIndex{1}},
				"t", "y", LogicalType::Bigint()));
			else_fn->children.push_back(
				std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(1, "1")));
			cs->else_expr = std::move(else_fn);
			return cs;
		};

		auto c1 = make_case();
		auto c2 = make_case();
		std::unique_ptr<yaap::Expression> c1_copy = c1->Copy();
		assert(c1->Equals(*c2) && c1->Hash() == c2->Hash());
		assert(c1->Equals(*c1_copy) && c1->Hash() == c1_copy->Hash());

		static_cast<yaap::BoundCaseExpression *>(c1_copy.get())->else_expr =
			std::make_unique<yaap::BoundConstantExpression>(Value::Bigint(99, "99"));
		assert(!c1->Equals(*c1_copy));

		auto cast1 = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")),
			LogicalType::Bigint(),
			cast_fn,
			false);
		auto cast2 = std::make_unique<yaap::BoundCastExpression>(
			std::make_unique<yaap::BoundConstantExpression>(Value::Integer(7, "7")),
			LogicalType::Bigint(),
			cast_fn,
			true);
		assert(cast1->Equals(*cast1->Copy()));
		assert(cast1->Hash() == cast1->Copy()->Hash());
		assert(!cast1->Equals(*cast2));
		assert(yaap::ExpressionIsUnwrappedConstant(cast1.get()));
	}
}

void
TestPhase1C_F3()
{
	using yaap::core::AggregateFunction;
	using yaap::core::AggregateRegistry;
	using yaap::core::BoundAggregateFunction;
	using yaap::core::Fnv1a64;

	const AggregateRegistry &areg = AggregateRegistry::Instance();
	assert(areg.EntryCount() >= 18);

	/* 1. Built-ins resolution & hash lookup */
	{
		bool found = false;
		BoundAggregateFunction cs = areg.Resolve("count", {}, true, LogicalType::Bigint(), &found);
		assert(found && cs.IsCountStar() && !cs.is_generic_callback);
		assert(cs.agg_hash == Fnv1a64("agg.count_star"));
		assert(areg.ResolveByHash(cs.agg_hash) != nullptr);

		BoundAggregateFunction ba_every = areg.Resolve(
			"EVERY", {LogicalType::Boolean()}, false, LogicalType::Boolean(), &found);
		assert(found && ba_every.is_generic_callback && ba_every.state_size == 8);
		assert(ba_every.canonical_name == "agg.bool_and");

		BoundAggregateFunction ba_bad = areg.Resolve(
			"bit_and", {LogicalType::Double()}, false, LogicalType::Double(), &found);
		assert(!found && !ba_bad.IsValid());
	}

	/* 2. bool_and & bool_or callbacks (empty, NULLs, mixed, multi-partition combine) */
	{
		bool found = false;
		BoundAggregateFunction band_b = areg.Resolve(
			"bool_and", {LogicalType::Boolean()}, false, LogicalType::Boolean(), &found);
		assert(found);
		const AggregateFunction *band = areg.ResolveByHash(band_b.agg_hash);
		assert(band != nullptr);

		alignas(16) uint8_t s1[16]{}, s2[16]{};
		band->init_state(s1);
		band->init_state(s2);
		uint8_t out_b = 0;
		assert(!band->finalize(s1, &out_b));  /* empty -> SQL NULL */

		band->update(s1, nullptr, true);
		assert(!band->finalize(s1, &out_b));  /* only NULLs -> SQL NULL */

		const uint8_t t = 1, f = 0;
		band->update(s1, &t, false);
		band->update(s1, nullptr, true);
		assert(band->finalize(s1, &out_b) && out_b == 1);

		band->update(s2, &t, false);
		band->combine(s1, s2);
		assert(band->finalize(s1, &out_b) && out_b == 1);

		alignas(16) uint8_t s3[16]{};
		band->init_state(s3);
		band->update(s3, &f, false);
		band->combine(s1, s3);
		assert(band->finalize(s1, &out_b) && out_b == 0);

		BoundAggregateFunction bor_b = areg.Resolve(
			"bool_or", {LogicalType::Boolean()}, false, LogicalType::Boolean(), &found);
		assert(found);
		const AggregateFunction *bor = areg.ResolveByHash(bor_b.agg_hash);
		assert(bor != nullptr);
		bor->init_state(s1);
		bor->init_state(s2);
		bor->update(s1, &f, false);
		bor->update(s2, nullptr, true);
		bor->combine(s1, s2);
		assert(bor->finalize(s1, &out_b) && out_b == 0);
		bor->update(s2, &t, false);
		bor->combine(s1, s2);
		assert(bor->finalize(s1, &out_b) && out_b == 1);
	}

	/* 3. bit_and / bit_or / bit_xor for INT16 / INT32 / INT64 (including negative values) */
	{
		auto check_bit_i32 = [&](const char *fname, const std::vector<int32_t> &vals, int32_t expected) {
			bool found = false;
			BoundAggregateFunction bf = areg.Resolve(
				fname, {LogicalType::Integer()}, false, LogicalType::Integer(), &found);
			assert(found && bf.is_generic_callback && bf.state_size == 16);
			const AggregateFunction *fn = areg.ResolveByHash(bf.agg_hash);
			assert(fn != nullptr);

			alignas(16) uint8_t st1[16]{}, st2[16]{}, st_empty[16]{};
			fn->init_state(st1);
			fn->init_state(st2);
			fn->init_state(st_empty);
			int32_t out = 0;
			assert(!fn->finalize(st_empty, &out));

			for (size_t i = 0; i < vals.size(); ++i)
			{
				uint8_t *dst = (i % 2 == 0) ? st1 : st2;
				fn->update(dst, &vals[i], false);
				fn->update(dst, nullptr, true);
			}
			fn->combine(st1, st_empty);
			fn->combine(st1, st2);
			assert(fn->finalize(st1, &out) && out == expected);
		};

		check_bit_i32("bit_and", {-1, -4, 7}, 4);
		check_bit_i32("bit_or", {0x10, 0x05, -2147483648}, static_cast<int32_t>(0x80000015u));
		check_bit_i32("bit_xor", {-1, -1, 42}, 42);

		bool found = false;
		BoundAggregateFunction b16 = areg.Resolve(
			"bit_and", {LogicalType::Smallint()}, false, LogicalType::Smallint(), &found);
		assert(found);
		const AggregateFunction *fn16 = areg.ResolveByHash(b16.agg_hash);
		alignas(16) uint8_t s16[16]{};
		fn16->init_state(s16);
		int16_t a16 = -2, b16v = -3, out16 = 0;
		fn16->update(s16, &a16, false);
		fn16->update(s16, &b16v, false);
		assert(fn16->finalize(s16, &out16) && out16 == -4);

		BoundAggregateFunction b64 = areg.Resolve(
			"bit_xor", {LogicalType::Bigint()}, false, LogicalType::Bigint(), &found);
		assert(found);
		const AggregateFunction *fn64 = areg.ResolveByHash(b64.agg_hash);
		alignas(16) uint8_t s64[16]{};
		fn64->init_state(s64);
		int64_t a64 = (1LL << 60), b64v = -1LL, out64 = 0;
		fn64->update(s64, &a64, false);
		fn64->update(s64, &b64v, false);
		assert(fn64->finalize(s64, &out64) && out64 == (~a64));
	}
}

void
TestPhase1C_E1()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	auto make_call = [&](ExprProgram &prog, uint16_t fid, std::vector<StepOperand> args,
						 StepOperand out, KernelBindData bd = KernelBindData::None()) {
		SerializedExprStep s{};
		s.kind = StepKind::CALL_SCALAR;
		s.func_binding_idx = fid;
		s.out = out;
		s.bind_data = bd;
		prog.AppendStep(s, &args);
	};

	auto make_const_step = [&](ExprProgram &prog, StepKind kind, StepOperand out, uint64_t imm) {
		SerializedExprStep s{};
		s.kind = kind;
		s.out = out;
		s.imm_u64 = imm;
		prog.AppendStep(s);
	};

	auto run_sel = [](EvalCtx &ctx, EvalBatch &batch, ExprProgram &prog, uint16_t *out_sel) -> uint16_t {
		prog.ResolveBindings();
		return ExprExecutor::Select(ctx, batch, prog, out_sel);
	};

	/* 1. SelectFn fast paths: numeric, UINT32, DECIMAL64, DECIMAL128, FLOAT32/FLOAT64 (NaN), STRING */
	{
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.physical_count = 6;
		batch.arena = &arena;

		/* Slot 0: Boolean (INT8) [F, T, F, NULL, T, F] */
		auto *s0 = arena.EnsureUInt8Slot(0);
		auto *s0v = arena.EnsureValiditySlot(0);
		s0[0] = 0; s0[1] = 1; s0[2] = 0; s0[4] = 1; s0[5] = 0;
		s0v->set_all_valid(); s0v->set_null(3);

		/* Slot 1: Smallint (INT16) [-10, INT16_MIN, 0, 5, INT16_MAX, NULL] */
		auto *s1 = arena.EnsureInt16Slot(1);
		auto *s1v = arena.EnsureValiditySlot(1);
		s1[0] = -10; s1[1] = INT16_MIN; s1[2] = 0; s1[3] = 5; s1[4] = INT16_MAX;
		s1v->set_all_valid(); s1v->set_null(5);

		/* Slot 2: UInteger (UINT32) [10u, 3000000000u, 100u, 4000000000u, NULL, 200u] */
		auto *s2 = arena.EnsureUInt32Slot(2);
		auto *s2v = arena.EnsureValiditySlot(2);
		s2[0] = 10u; s2[1] = 3000000000u; s2[2] = 100u; s2[3] = 4000000000u; s2[5] = 200u;
		s2v->set_all_valid(); s2v->set_null(4);

		/* Slot 3: Decimal(10, 2) INT64 [100, 250, -50, 500, 250, NULL] */
		auto *s3 = arena.EnsureInt64Slot(3);
		auto *s3v = arena.EnsureValiditySlot(3);
		s3[0] = 100; s3[1] = 250; s3[2] = -50; s3[3] = 500; s3[4] = 250;
		s3v->set_all_valid(); s3v->set_null(5);

		/* Slot 4: Decimal(28, 2) INT128 [10^20, -10^20, 2*10^20, NULL, 0, 10^20] */
		const NumericWideInt big1 = WideIntFromInt64(10000000000LL) * 10000000000LL;
		auto *s4 = arena.EnsureInt128Slot(4);
		auto *s4v = arena.EnsureValiditySlot(4);
		s4[0] = big1; s4[1] = -big1; s4[2] = big1 + big1; s4[4] = 0; s4[5] = big1;
		s4v->set_all_valid(); s4v->set_null(3);

		/* Slot 5: Double [-0.0, NaN, 1.5, NaN, -1e10, NULL] */
		const double qnan = std::numeric_limits<double>::quiet_NaN();
		auto *s5 = arena.EnsureDoubleSlot(5);
		auto *s5v = arena.EnsureValiditySlot(5);
		s5[0] = -0.0; s5[1] = qnan; s5[2] = 1.5; s5[3] = qnan; s5[4] = -1e10;
		s5v->set_all_valid(); s5v->set_null(5);

		/* Slot 6: Varchar ["alpha", "Alpha", "beta_long_payload", "gamma_long_payload", NULL, ""] */
		auto *s6 = arena.EnsureStringSlot(6);
		auto *s6v = arena.EnsureValiditySlot(6);
		const char *sv[6] = {"alpha", "Alpha", "beta_long_payload", "gamma_long_payload", "", ""};
		for (int i = 0; i < 6; ++i)
			s6[i] = arena.StoreStringBytes(sv[i], static_cast<uint32_t>(std::strlen(sv[i])));
		s6v->set_all_valid(); s6v->set_null(4);

		/* Slot 7: Real (FLOAT32) [1.5f, NaN, -2.5f, 10.0f, NULL, 1.5f] */
		auto *s7 = arena.EnsureFloat32Slot(7);
		auto *s7v = arena.EnsureValiditySlot(7);
		s7[0] = 1.5f; s7[1] = std::numeric_limits<float>::quiet_NaN();
		s7[2] = -2.5f; s7[3] = 10.0f; s7[5] = 1.5f;
		s7v->set_all_valid(); s7v->set_null(4);

		uint16_t out[8]{};
		uint16_t n = 0;

		/* Bool = TRUE */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpU8, "eq", {LogicalType::Boolean(), LogicalType::Boolean()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
			make_const_step(p, StepKind::CONST_UINT8, MakeStepOperand(16, LogicalType::Boolean()), 1);
			make_call(p, fk, {MakeStepOperand(0, LogicalType::Boolean()), MakeStepOperand(16, LogicalType::Boolean())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::EQ));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 4);
		}
		/* Smallint <= 0 */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI16, "le", {LogicalType::Smallint(), LogicalType::Smallint()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::LE)));
			make_const_step(p, StepKind::CONST_INT16, MakeStepOperand(16, LogicalType::Smallint()), 0);
			make_call(p, fk, {MakeStepOperand(1, LogicalType::Smallint()), MakeStepOperand(16, LogicalType::Smallint())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::LE));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 3 && out[0] == 0 && out[1] == 1 && out[2] == 2);
		}
		/* UInteger > 2500000000u (unsigned ordering!) */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpU32, "gt", {LogicalType::UInteger(), LogicalType::UInteger()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
			make_const_step(p, StepKind::CONST_UINT32, MakeStepOperand(16, LogicalType::UInteger()), 2500000000u);
			make_call(p, fk, {MakeStepOperand(2, LogicalType::UInteger()), MakeStepOperand(16, LogicalType::UInteger())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 3);
		}
		/* Decimal(10, 2) >= 250 */
		{
			ExprProgram p;
			const LogicalType d10 = LogicalType::Decimal(10, 2);
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpDec, "ge", {d10, d10}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::GE)));
			make_const_step(p, StepKind::CONST_INT64, MakeStepOperand(16, d10), 250);
			make_call(p, fk, {MakeStepOperand(3, d10), MakeStepOperand(16, d10)},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GE));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 3 && out[0] == 1 && out[1] == 3 && out[2] == 4);
		}
		/* Decimal(28, 2) INT128 IS_DISTINCT FROM big1 -> rows {1(-big1), 2(2*big1), 3(NULL), 4(0)} */
		{
			ExprProgram p;
			const LogicalType d28 = LogicalType::Decimal(28, 2);
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpDec, "is_distinct", {d28, d28}, LogicalType::Boolean(),
				KernelBindData::Cmp(CmpKind::IS_DISTINCT)));
			arena.SetInt128Constant(16, big1, false);
			make_call(p, fk, {MakeStepOperand(4, d28), MakeStepOperand(16, d28)},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::IS_DISTINCT));
			p.exprs.push_back(BoundExprDesc{0, 1, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 4 && out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 4);
		}
		/* Double PG NaN semantics: NaN == NaN, NaN > 1.5, -0.0 == +0.0 */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, "eq", {LogicalType::Double(), LogicalType::Double()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
			uint64_t qnan_bits = 0;
			std::memcpy(&qnan_bits, &qnan, sizeof(double));
			make_const_step(p, StepKind::CONST_FLOAT64, MakeStepOperand(16, LogicalType::Double()), qnan_bits);
			make_call(p, fk, {MakeStepOperand(5, LogicalType::Double()), MakeStepOperand(16, LogicalType::Double())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::EQ));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 3);
		}
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF64, "eq", {LogicalType::Double(), LogicalType::Double()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
			double pos_zero = 0.0;
			uint64_t pz_bits = 0;
			std::memcpy(&pz_bits, &pos_zero, sizeof(double));
			make_const_step(p, StepKind::CONST_FLOAT64, MakeStepOperand(16, LogicalType::Double()), pz_bits);
			make_call(p, fk, {MakeStepOperand(5, LogicalType::Double()), MakeStepOperand(16, LogicalType::Double())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::EQ));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 1 && out[0] == 0);
		}
		/* Float32 > 5.0f (NaN > 5.0f and 10.0f > 5.0f in PG!) */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpF32, "gt", {LogicalType::Real(), LogicalType::Real()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
			float f5 = 5.0f;
			uint32_t f5_bits = 0;
			std::memcpy(&f5_bits, &f5, sizeof(float));
			make_const_step(p, StepKind::CONST_FLOAT32, MakeStepOperand(16, LogicalType::Real()), f5_bits);
			make_call(p, fk, {MakeStepOperand(7, LogicalType::Real()), MakeStepOperand(16, LogicalType::Real())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 3);
		}
		/* String EQ/NE/ORDER + LIKE / ILIKE / NOT LIKE / NOT ILIKE / PREFIX_LIKE + IS NULL / IS NOT NULL */
		{
			ExprProgram p;
			const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpStrOrder, "lt", {LogicalType::Varchar(), LogicalType::Varchar()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::LT)));
			SerializedExprStep c{};
			c.kind = StepKind::CONST_BYTES;
			c.out = MakeStepOperand(16, LogicalType::Varchar());
			c.const_len = 4;
			c.const_offset = p.AppendConstBytes("beta", 4);
			p.AppendStep(c);
			make_call(p, fk, {MakeStepOperand(6, LogicalType::Varchar()), MakeStepOperand(16, LogicalType::Varchar())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::LT));
			p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			n = run_sel(ctx, batch, p, out);
			/* 'A' < 'a' < 'b', and '' < 'b', row 4 is NULL -> {0, 1, 5} */
			assert(n == 3 && out[0] == 0 && out[1] == 1 && out[2] == 5);
		}
		{
			ExprProgram p_ilike, p_not_ilike, p_not_like, p_isnull, p_isnotnull;
			auto run_str_pat = [&](ExprProgram &p, NativeKernelId kid, const char *name, const char *pat) {
				const uint16_t fk = p.AddFuncBinding(freg.MakeNativeBoundFunction(
					kid, name, {LogicalType::Varchar(), LogicalType::Varchar()}, LogicalType::Boolean()));
				SerializedExprStep c{};
				c.kind = StepKind::CONST_BYTES;
				c.out = MakeStepOperand(16, LogicalType::Varchar());
				c.const_len = static_cast<uint32_t>(std::strlen(pat));
				c.const_offset = p.AppendConstBytes(pat, c.const_len);
				p.AppendStep(c);
				make_call(p, fk, {MakeStepOperand(6, LogicalType::Varchar()), MakeStepOperand(16, LogicalType::Varchar())},
						  MakeStepOperand(17, LogicalType::Boolean()));
				p.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
				return run_sel(ctx, batch, p, out);
			};
			n = run_str_pat(p_ilike, NativeKernelId::kStrILike, "ilike", "alph%");
			assert(n == 2 && out[0] == 0 && out[1] == 1);
			n = run_str_pat(p_not_ilike, NativeKernelId::kStrNotILike, "not_ilike", "alph%");
			assert(n == 3 && out[0] == 2 && out[1] == 3 && out[2] == 5); /* row 4 is NULL -> excluded */
			n = run_str_pat(p_not_like, NativeKernelId::kStrNotLike, "not_like", "alpha");
			assert(n == 4 && out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 5);

			const uint16_t fn_isn = p_isnull.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kIsNull, "is_null", {LogicalType::Varchar()}, LogicalType::Boolean()));
			make_call(p_isnull, fn_isn, {MakeStepOperand(6, LogicalType::Varchar())},
					  MakeStepOperand(17, LogicalType::Boolean()));
			p_isnull.exprs.push_back(BoundExprDesc{0, 1, 17, 0, 0});
			assert(run_sel(ctx, batch, p_isnull, out) == 1 && out[0] == 4);

			const uint16_t fn_isnn = p_isnotnull.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::Varchar()}, LogicalType::Boolean()));
			make_call(p_isnotnull, fn_isnn, {MakeStepOperand(6, LogicalType::Varchar())},
					  MakeStepOperand(17, LogicalType::Boolean()));
			p_isnotnull.exprs.push_back(BoundExprDesc{0, 1, 17, 0, 0});
			n = run_sel(ctx, batch, p_isnotnull, out);
			assert(n == 5 && out[0] == 0 && out[1] == 1 && out[2] == 2 && out[3] == 3 && out[4] == 5);
		}
	}

	/* 2. Multi-conjunct ping-pong + out_sel==batch.sel_rows aliasing + partial_selection guard + OR/CASE fallback */
	{
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.physical_count = 10;
		batch.has_selection = true;
		batch.sel_count = 10;
		uint16_t sel_buf[10];
		for (uint16_t r = 0; r < 10; ++r)
			sel_buf[r] = r;
		batch.sel_rows = sel_buf;
		batch.arena = &arena;

		/* Slot 0: i32 [-1, 5, 2, 8, -3, 12, 1, 7, 9, 4]  -> (> 0) picks {1,2,3,5,6,7,8,9}
		 * Slot 1: i32 [99, 15, 10, 15, 99, 15, 0, 15, 15, 15] -> (+10 == 25) picks {1,3,5,7,8,9}
		 * Slot 2: str -> NOT LIKE 'skip%' rejects row 5 ("skip_me") -> {1,3,7,8,9}
		 * Slot 3: i32 [0, NULL, 50, 200, 0, 300, 0, 90, 150, NULL] -> (IS NULL OR > 100) picks {1,3,8,9} */
		auto *c0 = arena.EnsureInt32Slot(0);
		auto *c1 = arena.EnsureInt32Slot(1);
		auto *c2 = arena.EnsureStringSlot(2);
		auto *c3 = arena.EnsureInt32Slot(3);
		auto *c3v = arena.EnsureValiditySlot(3);
		const int32_t v0[10] = {-1, 5, 2, 8, -3, 12, 1, 7, 9, 4};
		const int32_t v1[10] = {99, 15, 10, 15, 99, 15, 0, 15, 15, 15};
		const char *v2[10] = {"x", "ok1", "ok2", "ok3", "x", "skip_me", "ok4", "ok5", "ok6", "ok7"};
		const int32_t v3[10] = {0, 0, 50, 200, 0, 300, 0, 90, 150, 0};
		for (int i = 0; i < 10; ++i)
		{
			c0[i] = v0[i]; c1[i] = v1[i];
			c2[i] = arena.StoreStringBytes(v2[i], static_cast<uint32_t>(std::strlen(v2[i])));
			c3[i] = v3[i];
		}
		c3v->set_all_valid(); c3v->set_null(1); c3v->set_null(9);

		ExprProgram prog;
		const uint16_t f_gt = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "gt", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
		const uint16_t f_eq = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "eq", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t f_add = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kAddI32Checked, "+", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Integer()));
		const uint16_t f_like = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kStrLike, "like", {LogicalType::Varchar(), LogicalType::Varchar()},
			LogicalType::Boolean()));
		const uint16_t f_not = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()}, LogicalType::Boolean()));
		const uint16_t f_isn = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kIsNull, "is_null", {LogicalType::Integer()}, LogicalType::Boolean()));
		const uint16_t f_or = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolOr, "or", {LogicalType::Boolean(), LogicalType::Boolean()},
			LogicalType::Boolean()));

		/* Pre-seed slot 16 as a constant to verify partial_selection CONST_INT32 clears stale constant flag */
		arena.SetInt32Constant(16, 777, false);

		/* C0: slot0 > 0 */
		make_const_step(prog, StepKind::CONST_INT32, MakeStepOperand(10, LogicalType::Integer()), 0);
		make_call(prog, f_gt, {MakeStepOperand(0, LogicalType::Integer()), MakeStepOperand(10, LogicalType::Integer())},
				  MakeStepOperand(11, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
		prog.exprs.push_back(BoundExprDesc{0, 2, 11, 0, 0});

		/* C1: (slot1 + 10) == 25 */
		{
			const uint16_t first = static_cast<uint16_t>(prog.steps.size());
			make_const_step(prog, StepKind::CONST_INT32, MakeStepOperand(16, LogicalType::Integer()), 10);
			make_call(prog, f_add, {MakeStepOperand(1, LogicalType::Integer()), MakeStepOperand(16, LogicalType::Integer())},
					  MakeStepOperand(17, LogicalType::Integer()));
			make_const_step(prog, StepKind::CONST_INT32, MakeStepOperand(18, LogicalType::Integer()), 25);
			make_call(prog, f_eq, {MakeStepOperand(17, LogicalType::Integer()), MakeStepOperand(18, LogicalType::Integer())},
					  MakeStepOperand(19, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::EQ));
			prog.exprs.push_back(BoundExprDesc{first, 4, 19, 0, 0});
		}

		/* C2: NOT (slot2 LIKE 'skip%') -> non-SelectFn fallback on last step */
		{
			const uint16_t first = static_cast<uint16_t>(prog.steps.size());
			SerializedExprStep cpat{};
			cpat.kind = StepKind::CONST_BYTES;
			cpat.out = MakeStepOperand(20, LogicalType::Varchar());
			cpat.const_len = 5;
			cpat.const_offset = prog.AppendConstBytes("skip%", 5);
			prog.AppendStep(cpat);
			make_call(prog, f_like, {MakeStepOperand(2, LogicalType::Varchar()), MakeStepOperand(20, LogicalType::Varchar())},
					  MakeStepOperand(21, LogicalType::Boolean()));
			make_call(prog, f_not, {MakeStepOperand(21, LogicalType::Boolean())},
					  MakeStepOperand(22, LogicalType::Boolean()));
			prog.exprs.push_back(BoundExprDesc{first, 3, 22, 0, 0});
		}

		/* C3: (slot3 IS NULL) OR (slot3 > 100) */
		{
			const uint16_t first = static_cast<uint16_t>(prog.steps.size());
			make_call(prog, f_isn, {MakeStepOperand(3, LogicalType::Integer())},
					  MakeStepOperand(23, LogicalType::Boolean()));
			make_const_step(prog, StepKind::CONST_INT32, MakeStepOperand(24, LogicalType::Integer()), 100);
			make_call(prog, f_gt, {MakeStepOperand(3, LogicalType::Integer()), MakeStepOperand(24, LogicalType::Integer())},
					  MakeStepOperand(25, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
			make_call(prog, f_or, {MakeStepOperand(23, LogicalType::Boolean()), MakeStepOperand(25, LogicalType::Boolean())},
					  MakeStepOperand(26, LogicalType::Boolean()));
			prog.exprs.push_back(BoundExprDesc{first, 4, 26, 0, 0});
		}

		/* Alias out_sel == batch.sel_rows directly! */
		const uint16_t n = run_sel(ctx, batch, prog, sel_buf);
		assert(n == 4 && sel_buf[0] == 1 && sel_buf[1] == 3 &&
			   sel_buf[2] == 8 && sel_buf[3] == 9);
		/* Ensure partial_selection cleared stale constant flag on slot 16 */
		assert(!arena.IsConstant(16));
		assert(ctx.active_rows_override == nullptr && !ctx.partial_selection);
	}

	/* 3. Bare boolean column (n_steps==0, incl. dictionary), fallback INT32 bool slot, const true/false/null */
	{
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.physical_count = 4;
		batch.arena = &arena;
		uint16_t out[4]{};

		/* Dict-encoded bare bool at slot 1 slicing dict base slot 0 [F, T, NULL] -> {T, F, T, NULL} */
		auto *base_b = arena.EnsureUInt8Slot(0);
		base_b[0] = 0; base_b[1] = 1; base_b[2] = 1;
		auto *base_v = arena.EnsureValiditySlot(0);
		base_v->set_all_valid(); base_v->set_null(2);
		const uint16_t didx[4] = {1, 0, 1, 2};
		arena.SetDictionary(1, PhysicalType::INT8, 0, didx, 4, 3);
		{
			ExprProgram p;
			p.exprs.push_back(BoundExprDesc{0, 0, 1, 0, 0});
			const uint16_t n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 0 && out[1] == 2);
		}

		/* INT32 fallback slot via COPY_SLOT: [0, -7, 0, 1] -> rows {1, 3} */
		auto *i32 = arena.EnsureInt32Slot(2);
		i32[0] = 0; i32[1] = -7; i32[2] = 0; i32[3] = 1;
		{
			ExprProgram p;
			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = MakeStepOperand(16, LogicalType::Integer());
			std::vector<StepOperand> cargs{MakeStepOperand(2, LogicalType::Integer())};
			p.AppendStep(cp, &cargs);
			p.exprs.push_back(BoundExprDesc{0, 1, 16, 0, 0});
			const uint16_t n = run_sel(ctx, batch, p, out);
			assert(n == 2 && out[0] == 1 && out[1] == 3);
		}

		/* Const true / const false / const NULL standalone & chained */
		{
			ExprProgram p_true;
			make_const_step(p_true, StepKind::CONST_UINT8, MakeStepOperand(16, LogicalType::Boolean()), 1);
			p_true.exprs.push_back(BoundExprDesc{0, 1, 16, 0, 0});
			const uint16_t n = run_sel(ctx, batch, p_true, out);
			assert(n == 4 && out[0] == 0 && out[1] == 1 && out[2] == 2 && out[3] == 3);
		}
		{
			ExprProgram p_false;
			make_const_step(p_false, StepKind::CONST_UINT8, MakeStepOperand(16, LogicalType::Boolean()), 0);
			p_false.exprs.push_back(BoundExprDesc{0, 1, 16, 0, 0});
			assert(run_sel(ctx, batch, p_false, out) == 0);
		}
		{
			ExprProgram p_null;
			SerializedExprStep cn{};
			cn.kind = StepKind::CONST_NULL;
			cn.out = MakeStepOperand(16, LogicalType::Boolean());
			p_null.AppendStep(cn);
			p_null.exprs.push_back(BoundExprDesc{0, 1, 16, 0, 0});
			assert(run_sel(ctx, batch, p_null, out) == 0);
		}
		{
			/* Selective C0 followed by const NULL under partial_selection */
			ExprProgram p_chain_null;
			const uint16_t fn_gt = p_chain_null.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "gt", {LogicalType::Integer(), LogicalType::Integer()},
				LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
			make_const_step(p_chain_null, StepKind::CONST_INT32, MakeStepOperand(16, LogicalType::Integer()), 0);
			make_call(p_chain_null, fn_gt, {MakeStepOperand(2, LogicalType::Integer()), MakeStepOperand(16, LogicalType::Integer())},
					  MakeStepOperand(17, LogicalType::Boolean()), KernelBindData::Cmp(CmpKind::GT));
			p_chain_null.exprs.push_back(BoundExprDesc{0, 2, 17, 0, 0});
			SerializedExprStep cn{};
			cn.kind = StepKind::CONST_NULL;
			cn.out = MakeStepOperand(18, LogicalType::Boolean());
			p_chain_null.AppendStep(cn);
			p_chain_null.exprs.push_back(BoundExprDesc{2, 1, 18, 0, 0});
			assert(run_sel(ctx, batch, p_chain_null, out) == 0);
		}
	}
}

void
TestPhase1D_SimdSelectAndDispatch()
{
	/* Verify compile-time runtime-multiversion feature macro matches target platform */
#if defined(__linux__) && defined(__x86_64__) && \
    defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9 && \
    !defined(__AVX2__)
	assert(kHasRuntimeSimdMultiversion);
#else
	assert(!kHasRuntimeSimdMultiversion);
#endif

	/* 1. ExtractMask64ToSel across limits and mask edge cases */
	{
		uint32_t rng = 0x9E3779B9u;
		auto next_u64 = [&]() -> uint64_t {
			rng = rng * 1664525u + 1013904223u;
			const uint64_t hi = rng;
			rng = rng * 1664525u + 1013904223u;
			return (hi << 32) | rng;
		};
		const uint64_t masks[5] = {
			0ULL,
			~0ULL,
			0xAAAAAAAAAAAAAAAAULL,
			0x8000000000000001ULL,
			next_u64(),
		};
		for (uint16_t lim : {uint16_t(0), uint16_t(1), uint16_t(7), uint16_t(15), uint16_t(63), uint16_t(64)})
		{
			for (uint64_t mask : masks)
			{
				uint16_t sel[128]{};
				uint16_t out_n = 3;
				const uint16_t base = 128;
				bitmask_util::ExtractMask64ToSel(mask, base, lim, sel, out_n);
				uint16_t exp_n = 3;
				for (uint16_t j = 0; j < lim; ++j)
				{
					if ((mask >> j) & uint64_t{1})
					{
						assert(sel[exp_n] == static_cast<uint16_t>(base + j));
						++exp_n;
					}
				}
				assert(out_n == exp_n);
			}
		}
	}

	/* 2. Exhaustive 64-row bitmask SelectCmpOpViews parity across lengths, CmpKinds, const orders, NULLs, and all 7 types */
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	const uint16_t lens[] = {0, 1, 7, 63, 64, 65, 127, 128, 2047, 2048};
	const CmpKind cmp_kinds[6] = {CmpKind::EQ, CmpKind::NE, CmpKind::LT, CmpKind::LE, CmpKind::GT, CmpKind::GE};

	auto eval_cmp_fn = [](auto l, auto r, CmpKind k) -> bool {
		switch (k)
		{
			case CmpKind::EQ: return l == r;
			case CmpKind::NE: return l != r;
			case CmpKind::LT: return l < r;
			case CmpKind::LE: return l <= r;
			case CmpKind::GT: return l > r;
			case CmpKind::GE: return l >= r;
			default:          return false;
		}
	};

	auto test_typed_select = [&](auto type_tag,
								 NativeKernelId kid,
								 const LogicalType &lt,
								 auto gen_l,
								 auto gen_r,
								 auto set_const_fn,
								 auto ensure_slot_fn) {
		using T = decltype(type_tag);
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.arena = &arena;
		uint16_t out_sel[kTestChunkCap]{};

		for (uint16_t n : lens)
		{
			batch.physical_count = n;
			arena.phys_count = n;
			T *lp = ensure_slot_fn(arena, 0);
			T *rp = ensure_slot_fn(arena, 1);
			EvalValidityMask *lv = arena.EnsureValiditySlot(0);
			EvalValidityMask *rv = arena.EnsureValiditySlot(1);

			for (uint16_t r = 0; r < n; ++r)
			{
				lp[r] = gen_l(r);
				rp[r] = gen_r(r);
			}

			for (int null_mode = 0; null_mode < 4; ++null_mode)
			{
				lv->set_all_valid();
				rv->set_all_valid();
				for (uint16_t r = 0; r < n; ++r)
				{
					if ((null_mode == 1 || null_mode == 3) && (r % 13 == 0 || r % 64 == 63))
						lv->set_null(r);
					if ((null_mode == 2 || null_mode == 3) && (r % 17 == 0 || r % 64 == 0))
						rv->set_null(r);
				}

				for (int match_mode = 0; match_mode < 3; ++match_mode)
				{
					/* 0: ~50% threshold; 1: 0% impossible constant; 2: 100% match or column vs column */
					const T cval = (match_mode == 0) ? gen_r(3) : ((match_mode == 1) ? gen_r(2001) : gen_r(0));
					set_const_fn(arena, 2, cval);

					for (CmpKind k : cmp_kinds)
					{
						/* Mode 0: col <op> const, Mode 1: const <op> col, Mode 2: col <op> col */
						for (int arg_mode = 0; arg_mode < 3; ++arg_mode)
						{
							if (arg_mode == 2 && match_mode != 0)
								continue; /* col <op> col only needs one sweep per (n, null_mode, k) */
							const uint8_t s_l = (arg_mode == 1) ? 2 : 0;
							const uint8_t s_r = (arg_mode == 0) ? 2 : 1;

							ExprProgram prog;
							const uint16_t fk = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
								kid, "cmp", {lt, lt}, LogicalType::Boolean(), KernelBindData::Cmp(k)));
							std::vector<StepOperand> args{MakeStepOperand(s_l, lt), MakeStepOperand(s_r, lt)};
							SerializedExprStep st{};
							st.kind = StepKind::CALL_SCALAR;
							st.func_binding_idx = fk;
							st.out = MakeStepOperand(3, LogicalType::Boolean());
							st.bind_data = KernelBindData::Cmp(k);
							prog.AppendStep(st, &args);
							prog.exprs.push_back(BoundExprDesc{0, 1, 3, 0, 0});
							prog.ResolveBindings();

							const uint16_t got = ExprExecutor::Select(ctx, batch, prog, out_sel);
							uint16_t exp_n = 0;
							for (uint16_t r = 0; r < n; ++r)
							{
								const bool ln = (arg_mode != 1) && lv->row_is_null(r);
								const bool rn = (arg_mode != 0) && rv->row_is_null(r);
								if (ln || rn)
									continue;
								const T a = (arg_mode == 1) ? cval : lp[r];
								const T b = (arg_mode == 0) ? cval : rp[r];
								if (eval_cmp_fn(a, b, k))
								{
									assert(exp_n < got && out_sel[exp_n] == r);
									++exp_n;
								}
							}
							assert(got == exp_n);
						}
					}
				}
			}
		}
	};

	test_typed_select(uint8_t{}, NativeKernelId::kCmpU8, LogicalType::Boolean(),
		[](uint16_t r) -> uint8_t { return static_cast<uint8_t>(r % 4); },
		[](uint16_t r) -> uint8_t { return static_cast<uint8_t>(r == 2001 ? 250 : (r % 3)); },
		[](TestEvalBatchArena &a, uint8_t slot, uint8_t v) { a.SetUInt8Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureUInt8Slot(slot); });

	test_typed_select(int16_t{}, NativeKernelId::kCmpI16, LogicalType::Smallint(),
		[](uint16_t r) -> int16_t { return static_cast<int16_t>(static_cast<int>(r % 40) - 20); },
		[](uint16_t r) -> int16_t { return static_cast<int16_t>(r == 2001 ? 30000 : (static_cast<int>(r % 19) - 9)); },
		[](TestEvalBatchArena &a, uint8_t slot, int16_t v) { a.SetInt16Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureInt16Slot(slot); });

	test_typed_select(int32_t{}, NativeKernelId::kCmpI32, LogicalType::Integer(),
		[](uint16_t r) -> int32_t { return static_cast<int32_t>(r) - 1024; },
		[](uint16_t r) -> int32_t { return r == 2001 ? 1000000 : static_cast<int32_t>((r * 3) % 500) - 250; },
		[](TestEvalBatchArena &a, uint8_t slot, int32_t v) { a.SetInt32Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureInt32Slot(slot); });

	test_typed_select(uint32_t{}, NativeKernelId::kCmpU32, LogicalType::UInteger(),
		[](uint16_t r) -> uint32_t { return 2147483000u + static_cast<uint32_t>(r) * 10u; },
		[](uint16_t r) -> uint32_t { return r == 2001 ? 4294967000u : (2147483640u + static_cast<uint32_t>(r % 20) * 50u); },
		[](TestEvalBatchArena &a, uint8_t slot, uint32_t v) { a.SetUInt32Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureUInt32Slot(slot); });

	test_typed_select(int64_t{}, NativeKernelId::kCmpI64, LogicalType::Bigint(),
		[](uint16_t r) -> int64_t { return (static_cast<int64_t>(r) - 1024) * 1000000LL; },
		[](uint16_t r) -> int64_t { return r == 2001 ? 9000000000000LL : ((static_cast<int64_t>(r % 100) - 50) * 1000000LL); },
		[](TestEvalBatchArena &a, uint8_t slot, int64_t v) { a.SetInt64Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureInt64Slot(slot); });

	test_typed_select(float{}, NativeKernelId::kCmpF32, LogicalType::Real(),
		[](uint16_t r) -> float { return static_cast<float>(r) * 0.5f - 256.0f; },
		[](uint16_t r) -> float { return r == 2001 ? 100000.0f : (static_cast<float>(r % 40) * 1.25f - 20.0f); },
		[](TestEvalBatchArena &a, uint8_t slot, float v) { a.SetFloat32Constant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureFloat32Slot(slot); });

	test_typed_select(double{}, NativeKernelId::kCmpF64, LogicalType::Double(),
		[](uint16_t r) -> double { return static_cast<double>(r) * 0.25 - 128.0; },
		[](uint16_t r) -> double { return r == 2001 ? 1e9 : (static_cast<double>(r % 60) * 0.75 - 22.0); },
		[](TestEvalBatchArena &a, uint8_t slot, double v) { a.SetDoubleConstant(slot, v, false); },
		[](TestEvalBatchArena &a, uint8_t slot) { return a.EnsureDoubleSlot(slot); });

	/* 3. IsNull / IsNotNull word-based selection across edge lengths and null densities */
	for (uint16_t n : {uint16_t(1), uint16_t(63), uint16_t(64), uint16_t(65), uint16_t(2047), uint16_t(2048)})
	{
		TestEvalBatchArena arena;
		EvalCtx ctx{};
		EvalBatch batch{};
		batch.physical_count = n;
		arena.phys_count = n;
		batch.arena = &arena;
		arena.EnsureInt32Slot(0);
		EvalValidityMask *v = arena.EnsureValiditySlot(0);
		uint16_t out_sel[kTestChunkCap]{};

		for (int pct : {0, 10, 50, 100})
		{
			v->set_all_valid();
			for (uint16_t r = 0; r < n; ++r)
			{
				const bool is_n = (pct == 100) || (pct == 50 && (r & 1u) != 0) || (pct == 10 && (r % 10 == 0));
				if (is_n)
					v->set_null(r);
			}
			for (bool want_not_null : {false, true})
			{
				ExprProgram prog;
				const NativeKernelId kid = want_not_null ? NativeKernelId::kIsNotNull : NativeKernelId::kIsNull;
				const uint16_t fk = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
					kid, want_not_null ? "is_not_null" : "is_null",
					{LogicalType::Integer()}, LogicalType::Boolean()));
				std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Integer())};
				SerializedExprStep st{};
				st.kind = StepKind::CALL_SCALAR;
				st.func_binding_idx = fk;
				st.out = MakeStepOperand(1, LogicalType::Boolean());
				prog.AppendStep(st, &args);
				prog.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
				prog.ResolveBindings();

				const uint16_t got = ExprExecutor::Select(ctx, batch, prog, out_sel);
				uint16_t exp_n = 0;
				for (uint16_t r = 0; r < n; ++r)
				{
					if (v->row_is_null(r) != want_not_null)
					{
						assert(exp_n < got && out_sel[exp_n] == r);
						++exp_n;
					}
				}
				assert(got == exp_n);
			}
		}
	}
}

void
TestArchitectureReviewFixes()
{
	const FunctionRegistry &freg = FunctionRegistry::Instance();

	/* 1. 64-bit DECIMAL bank finite bounds (exclude INT64_MIN / INT64_MAX) */
	{
		const int64_t i64_min = std::numeric_limits<int64_t>::min();
		const int64_t i64_max = std::numeric_limits<int64_t>::max();
		assert(!Decimal64IsFinite(i64_min));
		assert(!Decimal64IsFinite(i64_max));
		assert(!Decimal64IsFinite(kDecimal64NegInfinity));
		assert(!Decimal64IsFinite(kDecimal64Infinity));
		assert(!Decimal64IsFinite(kDecimal64NaN));
		assert(Decimal64IsFinite(kDecimal64NegInfinity + 1));
		assert(Decimal64IsFinite(kDecimal64Infinity - 1));

		assert(!DecimalFitsBank64(WideIntFromInt64(i64_min)));
		assert(!DecimalFitsBank64(WideIntFromInt64(i64_max)));
		assert(!DecimalFitsBank64(WideIntFromInt64(kDecimal64NegInfinity)));
		assert(!DecimalFitsBank64(WideIntFromInt64(kDecimal64Infinity)));
		assert(DecimalFitsBank64(WideIntFromInt64(kDecimal64NegInfinity + 1)));
		assert(DecimalFitsBank64(WideIntFromInt64(kDecimal64Infinity - 1)));

		/* 128-bit bank keeps INT64_MIN / INT64_MAX finite and special codes exact */
		assert(DecimalClassify<int64_t>(i64_min) == DecimalSpecial::kNone);
		assert(DecimalClassify<int64_t>(i64_max) == DecimalSpecial::kNone);
		assert(DecimalFitsBank128(WideIntFromInt64(i64_min)));
		assert(DecimalFitsBank128(WideIntFromInt64(i64_max)));
	}

	/* 2. DOUBLE / REAL overflow, underflow, and NaN / 0 semantics */
	{
		auto expect_throw = [&](NativeKernelId kid, const char *name, LogicalType t,
								auto fill_fn, CoreErrorCode code) {
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			fill_fn(arena);
			ExprProgram p;
			const uint16_t fid = p.AddFuncBinding(
				freg.MakeNativeBoundFunction(kid, name, {t, t}, t));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.out = MakeStepOperand(2, t);
			std::vector<StepOperand> args{MakeStepOperand(0, t), MakeStepOperand(1, t)};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
			p.ResolveBindings();
			bool caught = false;
			try {
				ExprExecutor::Execute(ctx, batch, p);
			} catch (const CoreEvalError &e) {
				assert(e.code() == code);
				caught = true;
			}
			assert(caught);
		};

		/* 1e308 + 1e308 -> NUMERIC_OUT_OF_RANGE */
		expect_throw(NativeKernelId::kAddF64, "add", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 double *b = arena.EnsureDoubleSlot(1);
						 a[0] = 1.0; b[0] = 2.0;
						 a[1] = 1e308; b[1] = 1e308;
					 },
					 CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		/* 1e-300 * 1e-300 -> underflow -> NUMERIC_OUT_OF_RANGE */
		expect_throw(NativeKernelId::kMulF64, "mul", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 double *b = arena.EnsureDoubleSlot(1);
						 a[0] = 1.0; b[0] = 2.0;
						 a[1] = 1e-300; b[1] = 1e-300;
					 },
					 CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		/* 1e-300 / 1e300 (vector RHS) -> underflow -> NUMERIC_OUT_OF_RANGE */
		expect_throw(NativeKernelId::kDivF64, "div", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 double *b = arena.EnsureDoubleSlot(1);
						 a[0] = 1.0; b[0] = 2.0;
						 a[1] = 1e-300; b[1] = 1e300;
					 },
					 CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		/* 1e-300 / 1e300 (constant non-zero RHS) -> underflow -> NUMERIC_OUT_OF_RANGE */
		expect_throw(NativeKernelId::kDivF64, "div", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 a[0] = 1.0;
						 a[1] = 1e-300;
						 arena.SetDoubleConstant(1, 1e300, false);
					 },
					 CoreErrorCode::NUMERIC_OUT_OF_RANGE);

		/* Infinity / 0.0 -> DIVISION_BY_ZERO */
		expect_throw(NativeKernelId::kDivF64, "div", LogicalType::Double(),
					 [](TestEvalBatchArena &arena) {
						 double *a = arena.EnsureDoubleSlot(0);
						 double *b = arena.EnsureDoubleSlot(1);
						 a[0] = 1.0; b[0] = 2.0;
						 a[1] = std::numeric_limits<double>::infinity(); b[1] = 0.0;
					 },
					 CoreErrorCode::DIVISION_BY_ZERO);

		/* NaN / 0.0 -> NaN without throwing for both float and double */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 2;
			EvalBatch batch{2, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			double *da = arena.EnsureDoubleSlot(0);
			double *db = arena.EnsureDoubleSlot(1);
			da[0] = std::numeric_limits<double>::quiet_NaN(); db[0] = 0.0;
			da[1] = 6.0; db[1] = 2.0;

			float *fa = arena.EnsureFloat32Slot(3);
			float *fb = arena.EnsureFloat32Slot(4);
			fa[0] = std::numeric_limits<float>::quiet_NaN(); fb[0] = 0.0f;
			fa[1] = 6.0f; fb[1] = 2.0f;

			ExprProgram p;
			const uint16_t fd64 = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kDivF64, "div", {LogicalType::Double(), LogicalType::Double()}, LogicalType::Double()));
			const uint16_t fd32 = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kDivF32, "div", {LogicalType::Real(), LogicalType::Real()}, LogicalType::Real()));
			SerializedExprStep s0{};
			s0.kind = StepKind::CALL_SCALAR;
			s0.func_binding_idx = fd64;
			s0.out = MakeStepOperand(2, LogicalType::Double());
			std::vector<StepOperand> a0{MakeStepOperand(0, LogicalType::Double()), MakeStepOperand(1, LogicalType::Double())};
			p.AppendStep(s0, &a0);

			SerializedExprStep s1{};
			s1.kind = StepKind::CALL_SCALAR;
			s1.func_binding_idx = fd32;
			s1.out = MakeStepOperand(5, LogicalType::Real());
			std::vector<StepOperand> a1{MakeStepOperand(3, LogicalType::Real()), MakeStepOperand(4, LogicalType::Real())};
			p.AppendStep(s1, &a1);

			p.exprs.push_back(BoundExprDesc{0, 1, 2, 0, 0});
			p.exprs.push_back(BoundExprDesc{1, 1, 5, 0, 0});
			p.ResolveBindings();
			ExprExecutor::Execute(ctx, batch, p);
			assert(!SlotIsNull(arena, 2, 0) && std::isnan(arena.TryDoubleSlot(2)[0]));
			assert(!SlotIsNull(arena, 2, 1) && arena.TryDoubleSlot(2)[1] == 3.0);
			assert(!SlotIsNull(arena, 5, 0) && std::isnan(arena.TryFloat32Slot(5)[0]));
			assert(!SlotIsNull(arena, 5, 1) && arena.TryFloat32Slot(5)[1] == 3.0f);
		}
	}

	/* 3. 3VL AND / OR short-circuit (MASK_BOOL_BEGIN / MASK_BOOL_STEP / MASK_CASE_END) & MaskFramePool */
	{
		MaskFramePool pool;
		EvalCtx ctx{};
		ctx.mask_frame_pool = &pool;

		/* 3a. Truth table over all 9 combinations of {F, T, NULL} x {F, T, NULL} */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 9;
			EvalBatch batch{9, false, nullptr, 0, &arena};
			uint8_t *lhs = arena.EnsureUInt8Slot(0);
			auto *lv = arena.EnsureValiditySlot(0);
			uint8_t *rhs = arena.EnsureUInt8Slot(1);
			auto *rv = arena.EnsureValiditySlot(1);
			lv->set_all_valid();
			rv->set_all_valid();
			const int states[3] = {0, 1, -1}; /* F, T, NULL */
			uint16_t row = 0;
			for (int ls : states)
			{
				for (int rs : states)
				{
					if (ls < 0) lv->set_null(row); else lhs[row] = static_cast<uint8_t>(ls);
					if (rs < 0) rv->set_null(row); else rhs[row] = static_cast<uint8_t>(rs);
					++row;
				}
			}

			auto build_bool_prog = [&](bool is_or, uint8_t out_slot) {
				ExprProgram p;
				StepOperand out_op = MakeStepOperand(out_slot, LogicalType::Boolean());
				SerializedExprStep b{};
				b.kind = StepKind::MASK_BOOL_BEGIN;
				b.out = out_op;
				b.imm_u64 = is_or ? 1 : 0;
				p.AppendStep(b);

				SerializedExprStep s0{};
				s0.kind = StepKind::MASK_BOOL_STEP;
				s0.out = out_op;
				s0.out.flags = is_or ? 1 : 0;
				s0.imm_u64 = 1; /* jump over s1 straight to end */
				std::vector<StepOperand> args0{MakeStepOperand(0, LogicalType::Boolean())};
				p.AppendStep(s0, &args0);

				SerializedExprStep s1{};
				s1.kind = StepKind::MASK_BOOL_STEP;
				s1.out = out_op;
				s1.out.flags = is_or ? 1 : 0;
				s1.imm_u64 = 0;
				std::vector<StepOperand> args1{MakeStepOperand(1, LogicalType::Boolean())};
				p.AppendStep(s1, &args1);

				SerializedExprStep e{};
				e.kind = StepKind::MASK_CASE_END;
				e.out = out_op;
				p.AppendStep(e);

				p.exprs.push_back(BoundExprDesc{0, 4, out_slot, 0, 0});
				p.ResolveBindings();
				return p;
			};

			ExprProgram pand = build_bool_prog(false, 2);
			ExprProgram por = build_bool_prog(true, 3);
			ExprExecutor::Execute(ctx, batch, pand);
			assert(pool.depth == 0);
			ExprExecutor::Execute(ctx, batch, por);
			assert(pool.depth == 0);
			assert(pool.frames.size() <= 1);

			for (uint16_t i = 0; i < 9; ++i)
			{
				const bool ln = lv->row_is_null(i), rn = rv->row_is_null(i);
				const bool lval = !ln && (lhs[i] != 0), rval = !rn && (rhs[i] != 0);
				if ((!ln && !lval) || (!rn && !rval))
					assert(!SlotIsNull(arena, 2, i) && arena.TryUInt8Slot(2)[i] == 0);
				else if (ln || rn)
					assert(SlotIsNull(arena, 2, i));
				else
					assert(!SlotIsNull(arena, 2, i) && arena.TryUInt8Slot(2)[i] == 1);

				if ((!ln && lval) || (!rn && rval))
					assert(!SlotIsNull(arena, 3, i) && arena.TryUInt8Slot(3)[i] == 1);
				else if (ln || rn)
					assert(SlotIsNull(arena, 3, i));
				else
					assert(!SlotIsNull(arena, 3, i) && arena.TryUInt8Slot(3)[i] == 0);
			}
		}

		/* 3b. Short-circuit guards division-by-zero and MaskFramePool stays clean on throw */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 4;
			EvalBatch batch{4, false, nullptr, 0, &arena};

			/* Row 0: F AND (100/0 > 0) -> F (no throw)
			 * Row 1: T AND (100/2 > 0) -> T
			 * Row 2: NULL AND (100/500 > 0) -> NULL (0 > 0 is F! No: 100/500 is 0 -> F!) */
			uint8_t *flag = arena.EnsureUInt8Slot(0);
			auto *fv = arena.EnsureValiditySlot(0);
			fv->set_all_valid();
			int32_t *denom = arena.EnsureInt32Slot(1);
			auto *dv = arena.EnsureValiditySlot(1);
			dv->set_all_valid();
			uint8_t *trail = arena.EnsureUInt8Slot(2);
			auto *tv = arena.EnsureValiditySlot(2);
			tv->set_all_valid();

			/* Row 0: FALSE AND (100/0 > 0) AND TRUE -> FALSE */
			flag[0] = 0; denom[0] = 0; trail[0] = 1;
			/* Row 1: TRUE AND (100/2 > 0) AND TRUE -> TRUE */
			flag[1] = 1; denom[1] = 2; trail[1] = 1;
			/* Row 2: NULL AND (100/2 > 0) AND FALSE -> FALSE */
			fv->set_null(2); denom[2] = 2; trail[2] = 0;
			/* Row 3: NULL AND (100/200 > 0) AND TRUE -> FALSE (since 100/200 == 0) */
			fv->set_null(3); denom[3] = 200; trail[3] = 1;

			auto make_guard_prog = [&](bool is_or, uint8_t out_slot) {
				ExprProgram p;
				const uint16_t f_div = p.AddFuncBinding(freg.MakeNativeBoundFunction(
					NativeKernelId::kDivI32Checked, "div", {LogicalType::Integer(), LogicalType::Integer()}, LogicalType::Integer()));
				const uint16_t f_gt = p.AddFuncBinding(freg.MakeNativeBoundFunction(
					NativeKernelId::kCmpI32, "gt", {LogicalType::Integer(), LogicalType::Integer()},
					LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
				StepOperand out_op = MakeStepOperand(out_slot, LogicalType::Boolean());

				SerializedExprStep b{};
				b.kind = StepKind::MASK_BOOL_BEGIN;
				b.out = out_op;
				b.imm_u64 = is_or ? 1 : 0;
				p.AppendStep(b);

				SerializedExprStep s0{};
				s0.kind = StepKind::MASK_BOOL_STEP;
				s0.out = out_op;
				s0.out.flags = is_or ? 1 : 0;
				s0.imm_u64 = 6; /* jump over c100, c0, div, cmp, step1, step2 -> end (step 8) */
				std::vector<StepOperand> a0{MakeStepOperand(0, LogicalType::Boolean())};
				p.AppendStep(s0, &a0);

				SerializedExprStep c100{};
				c100.kind = StepKind::CONST_INT32;
				c100.out = MakeStepOperand(16, LogicalType::Integer());
				c100.imm_u64 = 100;
				p.AppendStep(c100);

				SerializedExprStep c0{};
				c0.kind = StepKind::CONST_INT32;
				c0.out = MakeStepOperand(17, LogicalType::Integer());
				c0.imm_u64 = 0;
				p.AppendStep(c0);

				SerializedExprStep dv_step{};
				dv_step.kind = StepKind::CALL_SCALAR;
				dv_step.func_binding_idx = f_div;
				dv_step.out = MakeStepOperand(18, LogicalType::Integer());
				std::vector<StepOperand> dv_args{MakeStepOperand(16, LogicalType::Integer()), MakeStepOperand(1, LogicalType::Integer())};
				p.AppendStep(dv_step, &dv_args);

				SerializedExprStep gt_step{};
				gt_step.kind = StepKind::CALL_SCALAR;
				gt_step.func_binding_idx = f_gt;
				gt_step.bind_data = KernelBindData::Cmp(CmpKind::GT);
				gt_step.out = MakeStepOperand(19, LogicalType::Boolean());
				std::vector<StepOperand> gt_args{MakeStepOperand(18, LogicalType::Integer()), MakeStepOperand(17, LogicalType::Integer())};
				p.AppendStep(gt_step, &gt_args);

				SerializedExprStep s1{};
				s1.kind = StepKind::MASK_BOOL_STEP;
				s1.out = out_op;
				s1.out.flags = is_or ? 1 : 0;
				s1.imm_u64 = 1; /* jump over step2 -> end (step 7) */
				std::vector<StepOperand> a1{MakeStepOperand(19, LogicalType::Boolean())};
				p.AppendStep(s1, &a1);

				SerializedExprStep s2{};
				s2.kind = StepKind::MASK_BOOL_STEP;
				s2.out = out_op;
				s2.out.flags = is_or ? 1 : 0;
				s2.imm_u64 = 0;
				std::vector<StepOperand> a2{MakeStepOperand(2, LogicalType::Boolean())};
				p.AppendStep(s2, &a2);

				SerializedExprStep e{};
				e.kind = StepKind::MASK_CASE_END;
				e.out = out_op;
				p.AppendStep(e);

				p.exprs.push_back(BoundExprDesc{0, 9, out_slot, 0, 0});
				p.ResolveBindings();
				return p;
			};

			ExprProgram p_and = make_guard_prog(false, 3);
			ExprExecutor::Execute(ctx, batch, p_and);
			assert(pool.depth == 0);
			assert(!SlotIsNull(arena, 3, 0) && arena.TryUInt8Slot(3)[0] == 0);
			assert(!SlotIsNull(arena, 3, 1) && arena.TryUInt8Slot(3)[1] == 1);
			assert(!SlotIsNull(arena, 3, 2) && arena.TryUInt8Slot(3)[2] == 0);
			assert(!SlotIsNull(arena, 3, 3) && arena.TryUInt8Slot(3)[3] == 0);

			/* Now OR with row 0 = TRUE, denom[0] = 0 -> must short-circuit TRUE and not throw */
			flag[0] = 1;
			flag[1] = 0;
			ExprProgram p_or = make_guard_prog(true, 4);
			ExprExecutor::Execute(ctx, batch, p_or);
			assert(pool.depth == 0);
			assert(!SlotIsNull(arena, 4, 0) && arena.TryUInt8Slot(4)[0] == 1);
			assert(!SlotIsNull(arena, 4, 1) && arena.TryUInt8Slot(4)[1] == 1);
			assert(!SlotIsNull(arena, 4, 2) && arena.TryUInt8Slot(4)[2] == 1);

			/* NULL AND (100/0 > 0) MUST throw DIVISION_BY_ZERO and reset pool.depth == 0 */
			fv->set_null(0);
			denom[0] = 0;
			bool caught = false;
			try {
				ExprExecutor::Execute(ctx, batch, p_and);
			} catch (const CoreEvalError &e) {
				assert(e.code() == CoreErrorCode::DIVISION_BY_ZERO);
				caught = true;
			}
			assert(caught);
			assert(pool.depth == 0);
			assert(pool.frames.size() <= 2);
		}
	}

	/* 4. Expression Equals / Hash distinguish LogicalType collation/capabilities while operator== stays intact */
	{
		LogicalType t1 = LogicalType::Varchar();
		t1.collation_tag = 100;
		t1.capabilities = kCapPassThroughSafe | kCapByteHashEq | kCapByteOrderable;

		LogicalType t2 = LogicalType::Varchar();
		t2.collation_tag = 200;
		t2.capabilities = kCapPassThroughSafe;

		assert(t1 == t2);
		assert(!t1.ExactEquals(t2));

		yaap::ColumnBinding cb{yaap::TableIndex{1}, yaap::ProjectionIndex{0}};
		yaap::BoundColumnRefExpression c1(cb, "t", "s", t1);
		yaap::BoundColumnRefExpression c2(cb, "t", "s", t2);
		assert(!c1.Equals(c2));
		assert(c1.Hash() != c2.Hash());

		yaap::BoundConstantExpression k1("abc", false, t1);
		yaap::BoundConstantExpression k2("abc", false, t2);
		assert(!k1.Equals(k2));
		assert(k1.Hash() != k2.Hash());
	}

	/* 5. NativeKernelId::kInConstSet (Execute + Select) across INT64, INT128 decimal, and BYTES (BPCHAR) */
	{
		auto pack_in_set = [](ExprProgram &prog,
							  kernels::InConstSetElemKind kind,
							  bool is_not_in,
							  bool has_null,
							  bool rtrim_spaces,
							  const std::vector<int64_t> &i64s,
							  const std::vector<NumericWideInt> &i128s,
							  const std::vector<std::string> &strs,
							  uint32_t &out_off,
							  uint32_t &out_len) {
			using namespace yaap::core::kernels;
			size_t raw_n = (kind == InConstSetElemKind::INT64) ? i64s.size()
						   : (kind == InConstSetElemKind::INT128) ? i128s.size() : strs.size();
			uint32_t cap = 8u;
			while (static_cast<size_t>(cap) < raw_n * 2u)
				cap <<= 1;
			const uint32_t mask = cap - 1u;
			std::vector<uint8_t> occ(cap, 0);
			std::vector<int64_t> t64(kind == InConstSetElemKind::INT64 ? cap : 0, 0);
			std::vector<NumericWideInt> t128(kind == InConstSetElemKind::INT128 ? cap : 0);
			std::vector<InConstSetBytesSlot> tstr(kind == InConstSetElemKind::BYTES ? cap : 0);
			std::string blob;
			uint32_t cnt = 0;
			if (kind == InConstSetElemKind::INT64)
			{
				for (int64_t v : i64s)
				{
					uint32_t s = static_cast<uint32_t>(InConstHash64(static_cast<uint64_t>(v))) & mask;
					while (occ[s] && t64[s] != v) s = (s + 1u) & mask;
					if (!occ[s]) { occ[s] = 1; t64[s] = v; ++cnt; }
				}
			}
			else if (kind == InConstSetElemKind::INT128)
			{
				for (NumericWideInt v : i128s)
				{
					uint32_t s = static_cast<uint32_t>(InConstHashWide128(v)) & mask;
					while (occ[s] && t128[s] != v) s = (s + 1u) & mask;
					if (!occ[s]) { occ[s] = 1; t128[s] = v; ++cnt; }
				}
			}
			else
			{
				for (const std::string &sv : strs)
				{
					const uint32_t len = static_cast<uint32_t>(sv.size());
					const uint32_t h = InConstHashBytes(sv.data(), len);
					uint32_t s = h & mask;
					while (occ[s])
					{
						if (tstr[s].hash == h && tstr[s].byte_len == len &&
							(len == 0 || std::memcmp(blob.data() + tstr[s].byte_off, sv.data(), len) == 0))
							break;
						s = (s + 1u) & mask;
					}
					if (!occ[s])
					{
						occ[s] = 1;
						const uint32_t boff = static_cast<uint32_t>(blob.size());
						if (len > 0) blob.append(sv.data(), len);
						tstr[s] = InConstSetBytesSlot{h, boff, len};
						++cnt;
					}
				}
			}
			InConstSetHeader hdr{};
			hdr.table_mask = mask;
			hdr.table_cap = cap;
			hdr.elem_count = cnt;
			hdr.elem_kind = static_cast<uint8_t>(kind);
			hdr.is_not_in = is_not_in ? 1 : 0;
			hdr.has_null = has_null ? 1 : 0;
			hdr.rtrim_spaces = rtrim_spaces ? 1 : 0;

			out_off = prog.AppendConstBytes(&hdr, sizeof(hdr));
			prog.AppendConstBytes(occ.data(), cap);
			if (kind == InConstSetElemKind::INT64)
				prog.AppendConstBytes(t64.data(), static_cast<uint32_t>(cap * sizeof(int64_t)));
			else if (kind == InConstSetElemKind::INT128)
				prog.AppendConstBytes(t128.data(), static_cast<uint32_t>(cap * sizeof(NumericWideInt)));
			else
			{
				prog.AppendConstBytes(tstr.data(), static_cast<uint32_t>(cap * sizeof(InConstSetBytesSlot)));
				if (!blob.empty())
					prog.AppendConstBytes(blob.data(), static_cast<uint32_t>(blob.size()));
			}
			out_len = static_cast<uint32_t>(prog.const_bytes.size()) - out_off;
		};

		/* 5a. INT64 IN / NOT IN with and without has_null + NULL input rows (Execute & Select) */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 4;
			EvalBatch batch{4, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			int64_t *lhs = arena.EnsureInt64Slot(0);
			auto *lv = arena.EnsureValiditySlot(0);
			lv->set_all_valid();
			lhs[0] = 10; lhs[1] = 20; lhs[2] = 99; lv->set_null(3);

			auto run_case = [&](bool is_not_in, bool has_null, uint8_t out_slot, uint16_t *sel_out) -> uint16_t {
				ExprProgram p;
				uint32_t off = 0, len = 0;
				pack_in_set(p, kernels::InConstSetElemKind::INT64, is_not_in, has_null, false,
							{10, 20, 30, 40}, {}, {}, off, len);
				const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
					NativeKernelId::kInConstSet, "in_set", {LogicalType::Bigint()}, LogicalType::Boolean()));
				SerializedExprStep s{};
				s.kind = StepKind::CALL_SCALAR;
				s.func_binding_idx = fid;
				s.out = MakeStepOperand(out_slot, LogicalType::Boolean());
				s.const_offset = off;
				s.const_len = len;
				std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Bigint())};
				p.AppendStep(s, &args);
				p.exprs.push_back(BoundExprDesc{0, 1, out_slot, 0, 0});
				p.ResolveBindings();
				ExprExecutor::Execute(ctx, batch, p);
				return ExprExecutor::Select(ctx, batch, p, sel_out);
			};

			uint16_t sel[4]{};
			assert(run_case(false, false, 1, sel) == 2 && sel[0] == 0 && sel[1] == 1);
			assert(!SlotIsNull(arena, 1, 2) && arena.TryUInt8Slot(1)[2] == 0);
			assert(SlotIsNull(arena, 1, 3));

			assert(run_case(false, true, 2, sel) == 2 && sel[0] == 0 && sel[1] == 1);
			assert(SlotIsNull(arena, 2, 2));
			assert(SlotIsNull(arena, 2, 3));

			assert(run_case(true, false, 3, sel) == 1 && sel[0] == 2);
			assert(!SlotIsNull(arena, 3, 0) && arena.TryUInt8Slot(3)[0] == 0);
			assert(SlotIsNull(arena, 3, 3));

			assert(run_case(true, true, 4, sel) == 0);
			assert(!SlotIsNull(arena, 4, 0) && arena.TryUInt8Slot(4)[0] == 0);
			assert(SlotIsNull(arena, 4, 2));
			assert(SlotIsNull(arena, 4, 3));
		}

		/* 5b. INT128 decimal IN against 64-bit DECIMAL input via DecimalWiden + special codes */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 4;
			EvalBatch batch{4, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			int64_t *dec64 = arena.EnsureInt64Slot(0);
			dec64[0] = 250; /* 2.50 */
			dec64[1] = kDecimal64Infinity;
			dec64[2] = kDecimal64NaN;
			dec64[3] = 999;

			LogicalType dec_lt = LogicalType::Decimal(10, 2);
			ExprProgram p;
			uint32_t off = 0, len = 0;
			pack_in_set(p, kernels::InConstSetElemKind::INT128, false, false, false,
						{}, {WideIntFromInt64(250), kDecimalInfinity, kDecimalNaN}, {}, off, len);
			const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kInConstSet, "in_set", {dec_lt}, LogicalType::Boolean()));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.out = MakeStepOperand(1, LogicalType::Boolean());
			s.const_offset = off;
			s.const_len = len;
			std::vector<StepOperand> args{MakeStepOperand(0, dec_lt)};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			p.ResolveBindings();
			uint16_t sel[4]{};
			assert(ExprExecutor::Select(ctx, batch, p, sel) == 3 && sel[0] == 0 && sel[1] == 1 && sel[2] == 2);
		}

		/* 5c. BYTES with rtrim_spaces = 1 (BPCHAR trailing spaces match) */
		{
			TestEvalBatchArena arena;
			arena.phys_count = 3;
			EvalBatch batch{3, false, nullptr, 0, &arena};
			EvalCtx ctx{};
			EvalStringRef *sref = arena.EnsureStringSlot(0);
			sref[0] = arena.StoreStringBytes("abc   ", 6);
			sref[1] = arena.StoreStringBytes("  abc", 5);
			sref[2] = arena.StoreStringBytes("xyz ", 4);

			ExprProgram p;
			uint32_t off = 0, len = 0;
			pack_in_set(p, kernels::InConstSetElemKind::BYTES, false, false, true,
						{}, {}, {"abc", "def"}, off, len);
			const uint16_t fid = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kInConstSet, "in_set", {LogicalType::Varchar()}, LogicalType::Boolean()));
			SerializedExprStep s{};
			s.kind = StepKind::CALL_SCALAR;
			s.func_binding_idx = fid;
			s.out = MakeStepOperand(1, LogicalType::Boolean());
			s.const_offset = off;
			s.const_len = len;
			std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
			p.AppendStep(s, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, 1, 0, 0});
			p.ResolveBindings();
			uint16_t sel[3]{};
			assert(ExprExecutor::Select(ctx, batch, p, sel) == 1 && sel[0] == 0);
		}
	}
}

