#include "expression/expr_executor.hpp"
#include "functions/function_registry.hpp"

#include <algorithm>
#include <cstring>

namespace yaap::core {

uint16_t
ExprProgram::AddFuncBinding(const BoundFunction &fn)
{
	SerializedFunctionBinding b{};
	b.provider = fn.provider;
	b.native_kernel_id = fn.native_kernel_id;
	b.op_param = fn.op_param;
	b.properties = fn.properties;
	b.sig_return_type = fn.signature.return_type;
	b.sig_n_args = static_cast<uint8_t>(
		std::min<size_t>(fn.signature.arg_types.size(), kSigMaxInlineArgs));
	for (uint8_t i = 0; i < b.sig_n_args; ++i)
		b.sig_arg_types[i] = fn.signature.arg_types[i];

	if (!fn.signature.name.empty())
	{
		b.sig_name_offset = AppendConstBytes(
			fn.signature.name.data(), static_cast<uint32_t>(fn.signature.name.size()));
		b.sig_name_len = static_cast<uint32_t>(fn.signature.name.size());
	}
	if (!fn.host_payload.empty())
	{
		b.host_payload_offset = static_cast<uint32_t>(host_func_blob.size());
		b.host_payload_len = static_cast<uint32_t>(fn.host_payload.size());
		host_func_blob.insert(host_func_blob.end(),
							  fn.host_payload.begin(),
							  fn.host_payload.end());
	}

	const uint16_t idx = static_cast<uint16_t>(func_bindings.size());
	func_bindings.push_back(b);
	return idx;
}

uint32_t
ExprProgram::AppendConstBytes(const void *data, uint32_t len)
{
	const uint32_t off = static_cast<uint32_t>(const_bytes.size());
	if (len > 0 && data != nullptr)
	{
		const char *bytes = static_cast<const char *>(data);
		const_bytes.insert(const_bytes.end(), bytes, bytes + len);
	}
	return off;
}

void
ExprProgram::AppendStep(SerializedExprStep step, const std::vector<StepOperand> *all_args)
{
	if (all_args != nullptr)
	{
		step.n_args = static_cast<uint8_t>(all_args->size());
		const uint8_t n_inline = std::min<uint8_t>(step.n_args, kExprStepInlineArgs);
		for (uint8_t i = 0; i < n_inline; ++i)
			step.inline_args[i] = (*all_args)[i];
		if (step.n_args > kExprStepInlineArgs)
		{
			step.extra_args_offset = static_cast<uint16_t>(extra_args.size());
			for (size_t i = kExprStepInlineArgs; i < all_args->size(); ++i)
				extra_args.push_back((*all_args)[i]);
		}
	}
	steps.push_back(step);
}

void
ExprProgram::ClearResolvedBindings() noexcept
{
	resolved_funcs.clear();
	owned_host_funcs.clear();
}

void
ExprProgram::ResolveBindings(const HostRuntimeBridge *bridge, void *bind_mcxt)
{
	ClearResolvedBindings();
	resolved_funcs.resize(func_bindings.size(), ResolvedFuncTarget{});
	const FunctionRegistry &reg = FunctionRegistry::Instance();

	for (size_t i = 0; i < func_bindings.size(); ++i)
	{
		const SerializedFunctionBinding &b = func_bindings[i];
		if (b.provider == FunctionProviderKind::NATIVE)
		{
			const NativeKernelMeta *meta = reg.ResolveKernel(b.native_kernel_id);
			if (meta == nullptr || meta->fn == nullptr)
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"missing native kernel id " +
										std::to_string(static_cast<unsigned>(b.native_kernel_id)));
			resolved_funcs[i].native_fn = meta->fn;
		}
		else
		{
			if (bridge == nullptr)
				bridge = GetHostRuntimeBridge();
			if (bridge == nullptr)
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"host scalar function encountered without registered HostRuntimeBridge");
			FunctionSignature sig;
			if (b.sig_name_len > 0 &&
				static_cast<size_t>(b.sig_name_offset) + b.sig_name_len <= const_bytes.size())
			{
				sig.name.assign(const_bytes.data() + b.sig_name_offset, b.sig_name_len);
			}
			sig.return_type = b.sig_return_type;
			sig.arg_types.assign(b.sig_arg_types, b.sig_arg_types + b.sig_n_args);
			const uint8_t *payload_ptr =
				(b.host_payload_len > 0 &&
				 static_cast<size_t>(b.host_payload_offset) + b.host_payload_len <= host_func_blob.size())
					? (host_func_blob.data() + b.host_payload_offset)
					: nullptr;
			auto host_fn = bridge->RebindScalarFunction(
				payload_ptr, b.host_payload_len, sig, b.properties, bind_mcxt);
			if (!host_fn)
				throw CoreEvalError(CoreErrorCode::INTERNAL,
									"HostRuntimeBridge failed to rebind host function " + sig.name);
			resolved_funcs[i].host_fn = host_fn.get();
			owned_host_funcs.push_back(std::move(host_fn));
		}
	}
}

namespace {

static constexpr uint16_t kMaxChunkRows = 2048;

struct MaskFrame {
	uint16_t remaining[kMaxChunkRows];
	uint16_t taken[kMaxChunkRows];
	uint16_t remaining_count = 0;
	uint16_t taken_count = 0;
	const uint16_t *parent_override = nullptr;
	uint16_t parent_count = 0;
	bool parent_partial = false;
	uint8_t out_slot = 0;
};

static void
EmitNullConstant(EvalBatchArena &arena, const StepOperand &out)
{
	switch (out.bank)
	{
		case BatchVectorBank::INT32:
			arena.SetInt32Constant(out.slot, 0, true);
			break;
		case BatchVectorBank::INT64:
			arena.SetInt64Constant(out.slot, 0, true);
			break;
		case BatchVectorBank::DOUBLE:
			arena.SetDoubleConstant(out.slot, 0.0, true);
			break;
		case BatchVectorBank::STRING:
			arena.SetStringConstant(out.slot, "", 0, true);
			break;
	}
}

static void
CopySlotActiveRows(const EvalCtx &ctx,
				   const EvalBatch &batch,
				   const StepOperand &src,
				   const StepOperand &dst)
{
	EvalBatchArena *arena = batch.arena;
	if (src.slot == dst.slot && src.bank == dst.bank)
	{
		if (ctx.active_rows_override == nullptr)
			return;
		if (arena->IsConstant(src.slot))
			arena->MaterializeConstant(src.slot);
		return;
	}

	if (ctx.active_rows_override == nullptr && arena->IsConstant(src.slot))
	{
		if (src.bank == dst.bank)
		{
			arena->CopyConstantSlot(dst.slot, src.slot);
			return;
		}
		if (arena->ConstantIsNull(src.slot))
		{
			EmitNullConstant(*arena, dst);
			return;
		}
		if (src.bank == BatchVectorBank::INT32 && dst.bank == BatchVectorBank::INT64)
		{
			arena->SetInt64Constant(dst.slot, static_cast<int64_t>(arena->ConstantInt32(src.slot)), false);
			return;
		}
		if (src.bank == BatchVectorBank::INT64 && dst.bank == BatchVectorBank::INT32)
		{
			arena->SetInt32Constant(dst.slot, static_cast<int32_t>(arena->ConstantInt64(src.slot)), false);
			return;
		}
	}

	arena->ClearConstant(dst.slot);
	if (ctx.active_rows_override == nullptr)
		arena->ClearWide128(dst.slot);
	uint8_t *dst_nulls = arena->EnsureNullsSlot(dst.slot);

	if (arena->IsConstant(src.slot))
	{
		const bool is_null = arena->ConstantIsNull(src.slot);
		if (is_null)
		{
			if (dst.bank == BatchVectorBank::INT64 && arena->HasWide128(dst.slot))
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) { dst_nulls[row] = 1; });
			}
			else
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) { dst_nulls[row] = 1; });
			}
			return;
		}
		switch (dst.bank)
		{
			case BatchVectorBank::INT32:
			{
				const int32_t v = (src.bank == BatchVectorBank::INT32)
					? arena->ConstantInt32(src.slot)
					: static_cast<int32_t>(arena->ConstantInt64(src.slot));
				int32_t *out_ptr = arena->EnsureInt32Slot(dst.slot);
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					out_ptr[row] = v;
					dst_nulls[row] = 0;
				});
				break;
			}
			case BatchVectorBank::INT64:
			{
				if (src.bank == BatchVectorBank::INT64 && arena->ConstantIsWide128(src.slot))
				{
					NumericWideInt *wdst = arena->EnsureWide128Slot(dst.slot, batch.physical_count);
					int64_t *idst = arena->EnsureInt64Slot(dst.slot);
					const NumericWideInt w = arena->ConstantWide128(src.slot);
					const int64_t lo = static_cast<int64_t>(WideIntLow64(w));
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						wdst[row] = w;
						idst[row] = lo;
						dst_nulls[row] = 0;
					});
				}
				else
				{
					const int64_t v = (src.bank == BatchVectorBank::INT32)
						? static_cast<int64_t>(arena->ConstantInt32(src.slot))
						: arena->ConstantInt64(src.slot);
					if (arena->HasWide128(dst.slot))
					{
						NumericWideInt *wdst = arena->EnsureWide128Slot(dst.slot, batch.physical_count);
						int64_t *idst = arena->EnsureInt64Slot(dst.slot);
						const NumericWideInt w = WideIntFromInt64(v);
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							wdst[row] = w;
							idst[row] = v;
							dst_nulls[row] = 0;
						});
					}
					else
					{
						int64_t *out_ptr = arena->EnsureInt64Slot(dst.slot);
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							out_ptr[row] = v;
							dst_nulls[row] = 0;
						});
					}
				}
				break;
			}
			case BatchVectorBank::DOUBLE:
			{
				const double v = arena->ConstantDouble(src.slot);
				double *out_ptr = arena->EnsureDoubleSlot(dst.slot);
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					out_ptr[row] = v;
					dst_nulls[row] = 0;
				});
				break;
			}
			case BatchVectorBank::STRING:
			{
				const EvalStringRef v = arena->ConstantString(src.slot);
				EvalStringRef *out_ptr = arena->EnsureStringSlot(dst.slot);
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					out_ptr[row] = v;
					dst_nulls[row] = 0;
				});
				break;
			}
		}
		return;
	}

	/* Ensure dictionary is materialized if present on source slot. */
	if (arena->HasDictionary(src.slot, src.bank))
		arena->MaterializeDictionary(src.slot, src.bank);

	const uint8_t *src_nulls = arena->TryNullsSlot(src.slot);
	if (src_nulls == nullptr)
	{
		/* Nulls slot absent implies all valid only if slot allocated; guard cleanly. */
		src_nulls = arena->EnsureNullsSlot(src.slot);
	}

	const bool dense = batch.IsDenseFlat(ctx);
	const uint16_t count = batch.physical_count;

	switch (dst.bank)
	{
		case BatchVectorBank::INT32:
		{
			int32_t *out_ptr = arena->EnsureInt32Slot(dst.slot);
			if (src.bank == BatchVectorBank::INT32)
			{
				const int32_t *in_ptr = arena->EnsureInt32Slot(src.slot);
				if (dense)
				{
					std::memcpy(dst_nulls, src_nulls, count);
					std::memcpy(out_ptr, in_ptr, count * sizeof(int32_t));
					return;
				}
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					dst_nulls[row] = src_nulls[row];
					if (src_nulls[row] == 0)
						out_ptr[row] = in_ptr[row];
				});
			}
			else
			{
				const int64_t *in_ptr = arena->EnsureInt64Slot(src.slot);
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					dst_nulls[row] = src_nulls[row];
					if (src_nulls[row] == 0)
						out_ptr[row] = static_cast<int32_t>(in_ptr[row]);
				});
			}
			break;
		}
		case BatchVectorBank::INT64:
		{
			const bool src_wide = (src.bank == BatchVectorBank::INT64) && arena->HasWide128(src.slot);
			const bool dst_wide = arena->HasWide128(dst.slot);
			if (src_wide || dst_wide)
			{
				/* Ensure/backfill destination wide buffer before hoisting source wide pointer. */
				NumericWideInt *wdst = arena->EnsureWide128Slot(dst.slot, count);
				int64_t *idst = arena->EnsureInt64Slot(dst.slot);
				const NumericWideInt *wsrc = src_wide ? arena->TryWide128Slot(src.slot) : nullptr;
				const int32_t *i32src = (src.bank == BatchVectorBank::INT32) ? arena->TryInt32Slot(src.slot) : nullptr;
				const int64_t *i64src = (!src_wide && src.bank == BatchVectorBank::INT64) ? arena->TryInt64Slot(src.slot) : nullptr;
				if (dense)
				{
					std::memcpy(dst_nulls, src_nulls, count);
					if (wsrc != nullptr)
					{
						for (uint16_t r = 0; r < count; ++r)
						{
							if (src_nulls[r] == 0)
							{
								wdst[r] = wsrc[r];
								idst[r] = static_cast<int64_t>(WideIntLow64(wsrc[r]));
							}
						}
					}
					else if (i32src != nullptr)
					{
						for (uint16_t r = 0; r < count; ++r)
						{
							if (src_nulls[r] == 0)
							{
								const int64_t v = static_cast<int64_t>(i32src[r]);
								wdst[r] = WideIntFromInt64(v);
								idst[r] = v;
							}
						}
					}
					else if (i64src != nullptr)
					{
						for (uint16_t r = 0; r < count; ++r)
						{
							if (src_nulls[r] == 0)
							{
								const int64_t v = i64src[r];
								wdst[r] = WideIntFromInt64(v);
								idst[r] = v;
							}
						}
					}
					return;
				}
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					dst_nulls[row] = src_nulls[row];
					if (src_nulls[row] == 0)
					{
						const NumericWideInt w = (wsrc != nullptr)
							? wsrc[row]
							: (i32src != nullptr ? WideIntFromInt64(i32src[row])
							   : (i64src != nullptr ? WideIntFromInt64(i64src[row]) : WideIntFromInt64(0)));
						wdst[row] = w;
						idst[row] = static_cast<int64_t>(WideIntLow64(w));
					}
				});
				return;
			}
			int64_t *out_ptr = arena->EnsureInt64Slot(dst.slot);
			if (src.bank == BatchVectorBank::INT32)
			{
				const int32_t *in_ptr = arena->EnsureInt32Slot(src.slot);
				if (dense)
				{
					std::memcpy(dst_nulls, src_nulls, count);
					for (uint16_t r = 0; r < count; ++r)
						out_ptr[r] = static_cast<int64_t>(in_ptr[r]);
					return;
				}
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					dst_nulls[row] = src_nulls[row];
					if (src_nulls[row] == 0)
						out_ptr[row] = static_cast<int64_t>(in_ptr[row]);
				});
			}
			else
			{
				const int64_t *in_ptr = arena->EnsureInt64Slot(src.slot);
				if (dense)
				{
					std::memcpy(dst_nulls, src_nulls, count);
					std::memcpy(out_ptr, in_ptr, count * sizeof(int64_t));
					return;
				}
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					dst_nulls[row] = src_nulls[row];
					if (src_nulls[row] == 0)
						out_ptr[row] = in_ptr[row];
				});
			}
			break;
		}
		case BatchVectorBank::DOUBLE:
		{
			double *out_ptr = arena->EnsureDoubleSlot(dst.slot);
			const double *in_ptr = arena->EnsureDoubleSlot(src.slot);
			if (dense)
			{
				std::memcpy(dst_nulls, src_nulls, count);
				std::memcpy(out_ptr, in_ptr, count * sizeof(double));
				return;
			}
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				dst_nulls[row] = src_nulls[row];
				if (src_nulls[row] == 0)
					out_ptr[row] = in_ptr[row];
			});
			break;
		}
		case BatchVectorBank::STRING:
		{
			EvalStringRef *out_ptr = arena->EnsureStringSlot(dst.slot);
			const EvalStringRef *in_ptr = arena->EnsureStringSlot(src.slot);
			if (dense)
			{
				std::memcpy(dst_nulls, src_nulls, count);
				std::memcpy(out_ptr, in_ptr, count * sizeof(EvalStringRef));
				return;
			}
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				dst_nulls[row] = src_nulls[row];
				if (src_nulls[row] == 0)
					out_ptr[row] = in_ptr[row];
			});
			break;
		}
	}
}

static void
WriteSingleRowFromConstant(EvalBatchArena &arena,
						   const StepOperand &src,
						   const StepOperand &dst,
						   uint16_t phys_count,
						   uint16_t row,
						   uint8_t *dst_nulls)
{
	if (arena.ConstantIsNull(src.slot))
	{
		dst_nulls[row] = 1;
		return;
	}
	dst_nulls[row] = 0;
	switch (dst.bank)
	{
		case BatchVectorBank::INT32:
			arena.EnsureInt32Slot(dst.slot)[row] = (src.bank == BatchVectorBank::INT32)
				? arena.ConstantInt32(src.slot)
				: static_cast<int32_t>(arena.ConstantInt64(src.slot));
			break;
		case BatchVectorBank::INT64:
			if (src.bank == BatchVectorBank::INT64 && arena.ConstantIsWide128(src.slot))
			{
				const NumericWideInt w = arena.ConstantWide128(src.slot);
				arena.EnsureWide128Slot(dst.slot, phys_count)[row] = w;
				arena.EnsureInt64Slot(dst.slot)[row] = static_cast<int64_t>(WideIntLow64(w));
			}
			else
			{
				const int64_t v = (src.bank == BatchVectorBank::INT32)
					? static_cast<int64_t>(arena.ConstantInt32(src.slot))
					: arena.ConstantInt64(src.slot);
				if (arena.HasWide128(dst.slot))
				{
					arena.EnsureWide128Slot(dst.slot, phys_count)[row] = WideIntFromInt64(v);
					arena.EnsureInt64Slot(dst.slot)[row] = v;
				}
				else
				{
					arena.EnsureInt64Slot(dst.slot)[row] = v;
				}
			}
			break;
		case BatchVectorBank::DOUBLE:
			arena.EnsureDoubleSlot(dst.slot)[row] = arena.ConstantDouble(src.slot);
			break;
		case BatchVectorBank::STRING:
			arena.EnsureStringSlot(dst.slot)[row] = arena.ConstantString(src.slot);
			break;
	}
}

static void
WriteSingleRowFromFlat(EvalBatchArena &arena,
					   const StepOperand &src,
					   const StepOperand &dst,
					   uint16_t phys_count,
					   uint16_t row)
{
	switch (dst.bank)
	{
		case BatchVectorBank::INT32:
			arena.EnsureInt32Slot(dst.slot)[row] = (src.bank == BatchVectorBank::INT32)
				? arena.TryInt32Slot(src.slot)[row]
				: static_cast<int32_t>(arena.TryInt64Slot(src.slot)[row]);
			break;
		case BatchVectorBank::INT64:
			if (src.bank == BatchVectorBank::INT64 &&
				(arena.HasWide128(src.slot) || arena.HasWide128(dst.slot)))
			{
				const NumericWideInt *wsrc = arena.TryWide128Slot(src.slot);
				const NumericWideInt w = (wsrc != nullptr)
					? wsrc[row]
					: WideIntFromInt64(arena.TryInt64Slot(src.slot)[row]);
				arena.EnsureWide128Slot(dst.slot, phys_count)[row] = w;
				arena.EnsureInt64Slot(dst.slot)[row] = static_cast<int64_t>(WideIntLow64(w));
			}
			else if (arena.HasWide128(dst.slot))
			{
				const int64_t v = (src.bank == BatchVectorBank::INT32)
					? static_cast<int64_t>(arena.TryInt32Slot(src.slot)[row])
					: arena.TryInt64Slot(src.slot)[row];
				arena.EnsureWide128Slot(dst.slot, phys_count)[row] = WideIntFromInt64(v);
				arena.EnsureInt64Slot(dst.slot)[row] = v;
			}
			else
			{
				arena.EnsureInt64Slot(dst.slot)[row] = (src.bank == BatchVectorBank::INT32)
					? static_cast<int64_t>(arena.TryInt32Slot(src.slot)[row])
					: arena.TryInt64Slot(src.slot)[row];
			}
			break;
		case BatchVectorBank::DOUBLE:
			arena.EnsureDoubleSlot(dst.slot)[row] = arena.TryDoubleSlot(src.slot)[row];
			break;
		case BatchVectorBank::STRING:
			arena.EnsureStringSlot(dst.slot)[row] = arena.TryStringSlot(src.slot)[row];
			break;
	}
}

}  // namespace

void
ExprExecutor::Execute(EvalCtx &ctx, EvalBatch &batch, const ExprProgram &program)
{
	if (batch.ActiveCount(ctx) == 0 || batch.arena == nullptr)
		return;

	for (const BoundExprDesc &expr : program.exprs)
	{
		if (static_cast<size_t>(expr.first_step_idx) + expr.n_steps > program.steps.size())
			throw CoreEvalError(CoreErrorCode::INTERNAL, "expression step range exceeds program tape");
		if (expr.n_steps == 0)
			continue;
		ExecuteRange(ctx, batch, program, expr.first_step_idx, expr.n_steps);
	}
}

void
ExprExecutor::ExecuteRange(EvalCtx &ctx,
						   EvalBatch &batch,
						   const ExprProgram &program,
						   uint16_t first_step,
						   uint16_t n_steps)
{
	if (n_steps == 0 || batch.ActiveCount(ctx) == 0 || batch.arena == nullptr)
		return;

	EvalBatchArena &arena = *batch.arena;
	MaskFrame inline_frame;
	bool inline_used = false;
	std::vector<std::unique_ptr<MaskFrame>> extra_frames;
	auto active_frame = [&]() -> MaskFrame * {
		if (!extra_frames.empty())
			return extra_frames.back().get();
		return inline_used ? &inline_frame : nullptr;
	};
	const uint16_t end_step = static_cast<uint16_t>(first_step + n_steps);

	for (uint16_t idx = first_step; idx < end_step; ++idx)
	{
		const SerializedExprStep &step = program.steps[idx];
		switch (step.kind)
		{
			case StepKind::CONST_INT32:
				if (ctx.active_rows_override == nullptr)
				{
					arena.SetInt32Constant(step.out.slot, static_cast<int32_t>(step.op_param), false);
				}
				else
				{
					arena.ClearConstant(step.out.slot);
					int32_t *out_ptr = arena.EnsureInt32Slot(step.out.slot);
					uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
					const int32_t c = static_cast<int32_t>(step.op_param);
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						out_ptr[row] = c;
						out_nulls[row] = 0;
					});
				}
				break;

			case StepKind::CONST_INT64:
				if (ctx.active_rows_override == nullptr)
				{
					arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(step.op_param), false);
				}
				else
				{
					arena.ClearConstant(step.out.slot);
					arena.ClearWide128(step.out.slot);
					int64_t *out_ptr = arena.EnsureInt64Slot(step.out.slot);
					uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
					const int64_t c = static_cast<int64_t>(step.op_param);
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						out_ptr[row] = c;
						out_nulls[row] = 0;
					});
				}
				break;

			case StepKind::CONST_WIDE128:
			{
				if (static_cast<size_t>(step.const_offset) + sizeof(NumericWideInt) > program.const_bytes.size())
					throw CoreEvalError(CoreErrorCode::INTERNAL, "CONST_WIDE128 offset out of bounds");
				NumericWideInt w{};
				std::memcpy(&w, program.const_bytes.data() + step.const_offset, sizeof(NumericWideInt));
				if (ctx.active_rows_override == nullptr)
				{
					arena.SetWide128Constant(step.out.slot, w, false);
				}
				else
				{
					arena.ClearConstant(step.out.slot);
					NumericWideInt *wdst = arena.EnsureWide128Slot(step.out.slot, batch.physical_count);
					int64_t *idst = arena.EnsureInt64Slot(step.out.slot);
					uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
					const int64_t lo = static_cast<int64_t>(WideIntLow64(w));
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						wdst[row] = w;
						idst[row] = lo;
						out_nulls[row] = 0;
					});
				}
				break;
			}

			case StepKind::CONST_DOUBLE:
			{
				double d = 0.0;
				std::memcpy(&d, &step.op_param, sizeof(double));
				if (ctx.active_rows_override == nullptr)
				{
					arena.SetDoubleConstant(step.out.slot, d, false);
				}
				else
				{
					arena.ClearConstant(step.out.slot);
					double *out_ptr = arena.EnsureDoubleSlot(step.out.slot);
					uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						out_ptr[row] = d;
						out_nulls[row] = 0;
					});
				}
				break;
			}

			case StepKind::CONST_BYTES:
			{
				if (step.const_len > 0 &&
					static_cast<size_t>(step.const_offset) + step.const_len > program.const_bytes.size())
					throw CoreEvalError(CoreErrorCode::INTERNAL, "CONST_BYTES offset out of bounds");
				const char *ptr = step.const_len > 0 ? (program.const_bytes.data() + step.const_offset) : "";
				if (ctx.active_rows_override == nullptr)
				{
					arena.SetStringConstant(step.out.slot, ptr, step.const_len, false);
				}
				else
				{
					arena.ClearConstant(step.out.slot);
					const EvalStringRef ref = arena.StoreStringBytes(ptr, step.const_len);
					EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);
					uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						out_ptr[row] = ref;
						out_nulls[row] = 0;
					});
				}
				break;
			}

			case StepKind::CONST_NULL:
				if (ctx.active_rows_override == nullptr)
				{
					EmitNullConstant(arena, step.out);
				}
				else
				{
					arena.ClearConstant(step.out.slot);
					uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
					batch.ForEachActiveRow(ctx, [&](uint16_t row) { out_nulls[row] = 1; });
				}
				break;

			case StepKind::COPY_SLOT:
				if (step.n_args >= 1)
					CopySlotActiveRows(ctx, batch, program.GetArg(step, 0), step.out);
				break;

			case StepKind::CALL_SCALAR:
			{
				if (step.func_binding_idx >= program.resolved_funcs.size())
					throw CoreEvalError(CoreErrorCode::INTERNAL, "unresolved scalar function binding");
				const ResolvedFuncTarget &target = program.resolved_funcs[step.func_binding_idx];
				if (target.native_fn != nullptr)
					target.native_fn(ctx, batch, step, program);
				else if (target.host_fn != nullptr)
					target.host_fn->Execute(ctx, batch, step, program);
				else
					throw CoreEvalError(CoreErrorCode::INTERNAL, "unresolved scalar function binding");
				break;
			}

			case StepKind::MASK_CASE_BEGIN:
			{
				MaskFrame *frame = nullptr;
				if (!inline_used)
				{
					inline_used = true;
					frame = &inline_frame;
				}
				else
				{
					extra_frames.emplace_back(new MaskFrame);
					frame = extra_frames.back().get();
				}
				frame->parent_override = ctx.active_rows_override;
				frame->parent_count = ctx.active_count_override;
				frame->parent_partial = ctx.partial_selection;
				frame->out_slot = step.out.slot;
				frame->taken_count = 0;

				arena.ClearConstant(step.out.slot);
				if (step.out.bank == BatchVectorBank::INT64)
					arena.ClearWide128(step.out.slot);
				uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);

				if (batch.IsDenseFlat(ctx))
				{
					const uint16_t n = batch.physical_count;
					for (uint16_t i = 0; i < n; ++i)
						frame->remaining[i] = i;
					frame->remaining_count = n;
					std::memset(out_nulls, 1, n);
				}
				else
				{
					uint16_t rem = 0;
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						frame->remaining[rem++] = row;
					});
					frame->remaining_count = rem;
					for (uint16_t i = 0; i < rem; ++i)
						out_nulls[frame->remaining[i]] = 1;
				}

				ctx.active_rows_override = frame->remaining;
				ctx.active_count_override = frame->remaining_count;
				ctx.partial_selection = true;
				break;
			}

			case StepKind::MASK_CASE_THEN:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_CASE_THEN without MASK_CASE_BEGIN");
				MaskFrame &frame = *fp;
				const StepOperand &cond_op = program.GetArg(step, 0);
				frame.taken_count = 0;

				if (arena.IsConstant(cond_op.slot))
				{
					const bool cond_true = !arena.ConstantIsNull(cond_op.slot) &&
						((cond_op.bank == BatchVectorBank::INT32)
							 ? (arena.ConstantInt32(cond_op.slot) != 0)
							 : (arena.ConstantInt64(cond_op.slot) != 0));
					if (cond_true)
					{
						std::memcpy(frame.taken,
									frame.remaining,
									frame.remaining_count * sizeof(uint16_t));
						frame.taken_count = frame.remaining_count;
						frame.remaining_count = 0;
					}
				}
				else
				{
					if (arena.HasDictionary(cond_op.slot, cond_op.bank))
						arena.MaterializeDictionary(cond_op.slot, cond_op.bank);
					const uint8_t *c_nulls = arena.EnsureNullsSlot(cond_op.slot);
					if (cond_op.bank == BatchVectorBank::INT32)
					{
						const int32_t *c_vals = arena.EnsureInt32Slot(cond_op.slot);
						uint16_t new_rem = 0;
						for (uint16_t i = 0; i < frame.remaining_count; ++i)
						{
							const uint16_t row = frame.remaining[i];
							if (c_nulls[row] == 0 && c_vals[row] != 0)
								frame.taken[frame.taken_count++] = row;
							else
								frame.remaining[new_rem++] = row;
						}
						frame.remaining_count = new_rem;
					}
					else
					{
						const int64_t *c_vals = arena.EnsureInt64Slot(cond_op.slot);
						uint16_t new_rem = 0;
						for (uint16_t i = 0; i < frame.remaining_count; ++i)
						{
							const uint16_t row = frame.remaining[i];
							if (c_nulls[row] == 0 && c_vals[row] != 0)
								frame.taken[frame.taken_count++] = row;
							else
								frame.remaining[new_rem++] = row;
						}
						frame.remaining_count = new_rem;
					}
				}

				if (frame.taken_count == 0)
				{
					idx = static_cast<uint16_t>(idx + static_cast<uint16_t>(step.op_param));
					ctx.active_rows_override = frame.remaining;
					ctx.active_count_override = frame.remaining_count;
				}
				else
				{
					ctx.active_rows_override = frame.taken;
					ctx.active_count_override = frame.taken_count;
				}
				break;
			}

			case StepKind::MASK_CASE_COMMIT_BRANCH:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_CASE_COMMIT_BRANCH without MASK_CASE_BEGIN");
				MaskFrame &frame = *fp;
				if (step.n_args >= 1 && ctx.active_count_override > 0)
				{
					const StepOperand &val_op = program.GetArg(step, 0);
					CopySlotActiveRows(ctx, batch, val_op, step.out);
				}
				ctx.active_rows_override = frame.remaining;
				ctx.active_count_override = frame.remaining_count;
				if (frame.remaining_count == 0 && step.op_param > 0)
					idx = static_cast<uint16_t>(idx + static_cast<uint16_t>(step.op_param));
				break;
			}

			case StepKind::MASK_COALESCE_COMMIT:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_COALESCE_COMMIT without MASK_CASE_BEGIN");
				MaskFrame &frame = *fp;
				const StepOperand &cand_op = program.GetArg(step, 0);
				uint8_t *dst_nulls = arena.EnsureNullsSlot(step.out.slot);

				if (arena.IsConstant(cand_op.slot))
				{
					if (!arena.ConstantIsNull(cand_op.slot))
					{
						for (uint16_t i = 0; i < frame.remaining_count; ++i)
							WriteSingleRowFromConstant(arena, cand_op, step.out, batch.physical_count, frame.remaining[i], dst_nulls);
						frame.remaining_count = 0;
					}
				}
				else
				{
					if (arena.HasDictionary(cand_op.slot, cand_op.bank))
						arena.MaterializeDictionary(cand_op.slot, cand_op.bank);
					const uint8_t *c_nulls = arena.EnsureNullsSlot(cand_op.slot);
					uint16_t new_rem = 0;
					for (uint16_t i = 0; i < frame.remaining_count; ++i)
					{
						const uint16_t row = frame.remaining[i];
						if (c_nulls[row] == 0)
						{
							WriteSingleRowFromFlat(arena, cand_op, step.out, batch.physical_count, row);
							dst_nulls[row] = 0;
						}
						else
						{
							frame.remaining[new_rem++] = row;
						}
					}
					frame.remaining_count = new_rem;
				}

				ctx.active_rows_override = frame.remaining;
				ctx.active_count_override = frame.remaining_count;
				if (frame.remaining_count == 0 && step.op_param > 0)
					idx = static_cast<uint16_t>(idx + static_cast<uint16_t>(step.op_param));
				break;
			}

			case StepKind::MASK_CASE_END:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_CASE_END without MASK_CASE_BEGIN");
				ctx.active_rows_override = fp->parent_override;
				ctx.active_count_override = fp->parent_count;
				ctx.partial_selection = fp->parent_partial;
				if (!extra_frames.empty())
					extra_frames.pop_back();
				else
					inline_used = false;
				break;
			}
		}
	}
}

}  // namespace yaap::core
