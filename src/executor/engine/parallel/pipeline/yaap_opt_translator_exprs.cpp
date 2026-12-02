#include "parallel/pipeline/yaap_pipeline_init_internal.hpp"

extern "C" {
#include "storage/dsm.h"
#include "storage/shm_toc.h"
#include "utils/date.h"
#include "utils/timestamp.h"
}

#include "expression/expression.hpp"
#include "functions/function_registry.hpp"
#include "parallel/pipeline/dsm_control.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace pg_yaap::optimizer_translator_detail {

using yaap::core::BatchVectorBank;
using yaap::core::BoundExprDesc;
using yaap::core::BoundFunction;
using yaap::core::CmpKind;
using yaap::core::ExprProgram;
using yaap::core::FunctionProviderKind;
using yaap::core::FunctionRegistry;
using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::NativeKernelId;
using yaap::core::NumericWideInt;
using yaap::core::SerializedExprStep;
using yaap::core::StepKind;
using yaap::core::StepOperand;

namespace {

BatchVectorBank
ColumnDecodeKindToBank(ColumnDecodeKind dk) noexcept
{
	switch (dk)
	{
		case ColumnDecodeKind::INT32_CHAR:
		case ColumnDecodeKind::INT32_DATE:
		case ColumnDecodeKind::INT32_INT4:
			return BatchVectorBank::INT32;
		case ColumnDecodeKind::INT64_INT8:
		case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			return BatchVectorBank::INT64;
		case ColumnDecodeKind::DOUBLE_FLOAT8:
			return BatchVectorBank::DOUBLE;
		case ColumnDecodeKind::STRING_REF:
		case ColumnDecodeKind::NONE:
		default:
			return BatchVectorBank::STRING;
	}
}

bool
TryParseInt64Text(const std::string &s, int64_t &out) noexcept
{
	const char *ptr = s.c_str();
	char *end = nullptr;
	errno = 0;
	long long parsed = std::strtoll(ptr, &end, 10);
	if (errno != 0 || end == ptr)
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0')
		return false;
	out = static_cast<int64_t>(parsed);
	return true;
}

bool
TryParseUInt32Text(const std::string &s, uint32_t &out) noexcept
{
	const char *ptr = s.c_str();
	char *end = nullptr;
	errno = 0;
	unsigned long parsed = std::strtoul(ptr, &end, 10);
	if (errno != 0 || end == ptr || parsed > UINT32_MAX)
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0')
		return false;
	out = static_cast<uint32_t>(parsed);
	return true;
}

bool
TryParseBoolText(const std::string &s, bool &out) noexcept
{
	if (pg_strcasecmp(s.c_str(), "true") == 0 ||
		pg_strcasecmp(s.c_str(), "t") == 0 ||
		s == "1")
	{
		out = true;
		return true;
	}
	if (pg_strcasecmp(s.c_str(), "false") == 0 ||
		pg_strcasecmp(s.c_str(), "f") == 0 ||
		s == "0")
	{
		out = false;
		return true;
	}
	return false;
}

bool
TryParseDecimalWideConstant(const BoundConstantExpression *c,
							int8_t target_scale,
							bool &out_fits_int64,
							int64_t &out_i64,
							NumericWideInt &out_wide)
{
	if (c == nullptr || c->is_null)
		return false;
	if (c->has_int64_value)
	{
		out_fits_int64 = true;
		out_i64 = c->int64_value;
		out_wide = yaap::core::WideIntFromInt64(c->int64_value);
		return true;
	}
	if (c->has_wide128_value)
	{
		out_wide = c->wide128_value;
		out_fits_int64 = yaap::core::WideIntFitsInt64(out_wide);
		if (out_fits_int64)
			out_i64 = static_cast<int64_t>(yaap::core::WideIntLow64(out_wide));
		return true;
	}
	if (ScaleConstantToTargetScale(c, target_scale, out_i64))
	{
		out_fits_int64 = true;
		out_wide = yaap::core::WideIntFromInt64(out_i64);
		return true;
	}
	Datum nd = (Datum) 0;
	if (!ConvertConstantToDatum(c, NUMERICOID, -1, nd))
		return false;
	if (!pg_yaap::TryFastNumericToScaledWideInt(nd, target_scale, &out_wide))
		return false;
	out_fits_int64 = yaap::core::WideIntFitsInt64(out_wide);
	if (out_fits_int64)
		out_i64 = static_cast<int64_t>(yaap::core::WideIntLow64(out_wide));
	return true;
}

bool
IsSynthesizedComparisonName(const std::string &name) noexcept
{
	return name == "=" || name == "==" || name == "<>" || name == "!=" ||
		   name == "<" || name == "<=" || name == ">" || name == ">=" ||
		   name == "is_distinct" || name == "is_not_distinct";
}

bool
IsSynthesizedArithName(const std::string &name) noexcept
{
	return name == "+" || name == "-" || name == "*" || name == "/" || name == "%";
}

LogicalType
NormalizeConstantType(const BoundConstantExpression *c) noexcept
{
	LogicalType lt = c->return_type.IsValid() ? c->return_type : c->logical_type;
	if (!lt.IsValid())
	{
		if (c->has_float8_value)
			return LogicalType::Double();
		if (c->has_wide128_value)
			return LogicalType::Decimal(38, 2);
		if (c->has_int64_value)
			return LogicalType::Bigint();
		return LogicalType::Varchar();
	}
	if (lt.id == LogicalTypeId::BPCHAR && lt.IsSingleByteChar() && !c->is_null && !c->has_int64_value)
	{
		const std::string &bytes = c->has_raw_bytes ? c->raw_bytes : c->value;
		if (bytes.size() != 1)
			lt.flags &= ~yaap::core::kFlagBpcharSingleByte;
	}
	return lt;
}

class ExprCompiler {
public:
	ExprCompiler(ExprProgram &program,
				 uint8_t &next_output_slot,
				 const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
				 const std::vector<ColumnRef> &cols,
				 const std::vector<ColumnSchema> &schema,
				 const std::vector<MaterializedOptExpr> *cache)
		: program_(program),
		  next_output_slot_(next_output_slot),
		  input_outputs_(input_outputs),
		  cols_(cols),
		  schema_(schema),
		  cache_(cache)
	{}

	bool CompileRoot(const Expression *expr,
					 bool force_new_output_slot,
					 bool widen_int32_to_int64,
					 ExprCompileResult &out)
	{
		if (expr == nullptr)
			return false;

		static_assert(pg_yaap::pipeline::ProjectionOperatorState::kScratchSlotCount == 64,
					  "free_scratch_mask_ assumes 64 scratch slots");
		free_scratch_mask_ = ~uint64_t{0};

		if (!force_new_output_slot && cache_ != nullptr)
		{
			for (const auto &entry : *cache_)
			{
				if (entry.expr == expr)
				{
					if (!widen_int32_to_int64 || entry.bank != BatchVectorBank::INT32)
					{
						out = ExprCompileResult{entry.slot, entry.bank, entry.type, entry.scale};
						return true;
					}
					if (next_output_slot_ >= kDataChunkMaxSlots ||
						program_.steps.size() >= UINT16_MAX)
						return false;
					const size_t saved_steps = program_.steps.size();
					const size_t saved_extra = program_.extra_args.size();
					const size_t saved_bytes = program_.const_bytes.size();
					const size_t saved_funcs = program_.func_bindings.size();
					const size_t saved_blob = program_.host_func_blob.size();
					const uint8_t saved_out_slot = next_output_slot_;
					const uint16_t first_step = static_cast<uint16_t>(saved_steps);
					StepOperand src{entry.slot, entry.bank, 0, 0, entry.type};
					StepOperand widened = EmitWidenToOutputSlot(src);
					const size_t n_steps_sz = program_.steps.size() - saved_steps;
					if (!ok_ || n_steps_sz == 0 || n_steps_sz > UINT16_MAX)
					{
						program_.steps.resize(saved_steps);
						program_.extra_args.resize(saved_extra);
						program_.const_bytes.resize(saved_bytes);
						program_.func_bindings.resize(saved_funcs);
						program_.host_func_blob.resize(saved_blob);
						next_output_slot_ = saved_out_slot;
						return false;
					}
					program_.exprs.push_back(BoundExprDesc{
						first_step,
						static_cast<uint16_t>(n_steps_sz),
						widened.slot,
						(widened.type.id == LogicalTypeId::DECIMAL) ? widened.type.scale : int8_t{0},
						0});
					out = ExprCompileResult{widened.slot, widened.bank, widened.type,
						(widened.type.id == LogicalTypeId::DECIMAL) ? widened.type.scale : int8_t{0}};
					return true;
				}
			}
		}

		if (expr->type == ExpressionType::BOUND_COLUMN_REF && !force_new_output_slot && !widen_int32_to_int64)
		{
			const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
			const ColumnSchema *src_col = nullptr;
			if (!ResolveColumn(col_expr, src_col) || src_col == nullptr)
				return false;
			LogicalType lt = SchemaLogicalType(*src_col);
			const BatchVectorBank bank = ColumnDecodeKindToBank(src_col->decode_kind);
			if (bank == BatchVectorBank::STRING && lt.IsSingleByteChar())
				lt.flags &= ~yaap::core::kFlagBpcharSingleByte;
			out = ExprCompileResult{
				src_col->chunk_slot,
				bank,
				lt,
				(lt.id == LogicalTypeId::DECIMAL) ? lt.scale : int8_t{0}};
			return true;
		}

		const size_t saved_steps = program_.steps.size();
		const size_t saved_extra = program_.extra_args.size();
		const size_t saved_bytes = program_.const_bytes.size();
		const size_t saved_funcs = program_.func_bindings.size();
		const size_t saved_blob = program_.host_func_blob.size();
		const uint8_t saved_out_slot = next_output_slot_;
		const uint64_t saved_scratch_mask = free_scratch_mask_;
		const uint16_t first_step = static_cast<uint16_t>(saved_steps);

		auto rollback = [&]() {
			program_.steps.resize(saved_steps);
			program_.extra_args.resize(saved_extra);
			program_.const_bytes.resize(saved_bytes);
			program_.func_bindings.resize(saved_funcs);
			program_.host_func_blob.resize(saved_blob);
			next_output_slot_ = saved_out_slot;
			free_scratch_mask_ = saved_scratch_mask;
		};

		StepOperand val_op{};
		if (!CompileNode(expr, val_op) || !ok_)
		{
			rollback();
			return false;
		}

		if (widen_int32_to_int64 && val_op.bank == BatchVectorBank::INT32)
		{
			val_op = EmitWidenToOutputSlot(val_op);
			if (!ok_)
			{
				rollback();
				return false;
			}
		}
		else if (val_op.slot >= kDataChunkMaxSlots || force_new_output_slot)
		{
			if (next_output_slot_ >= kDataChunkMaxSlots)
			{
				rollback();
				return false;
			}
			const StepOperand old_op = val_op;
			const uint8_t dst_slot = next_output_slot_++;
			const bool can_retarg_last =
				val_op.slot >= pg_yaap::pipeline::ProjectionOperatorState::kScratchSlotBase &&
				program_.steps.size() > saved_steps &&
				program_.steps.back().kind != StepKind::MASK_CASE_END &&
				program_.steps.back().out.slot == val_op.slot;
			if (can_retarg_last)
			{
				program_.steps.back().out.slot = dst_slot;
				val_op.slot = dst_slot;
			}
			else
			{
				StepOperand dst{dst_slot, val_op.bank, 0, 0, val_op.type};
				SerializedExprStep cp{};
				cp.kind = StepKind::COPY_SLOT;
				cp.out = dst;
				std::vector<StepOperand> args{val_op};
				if (!EmitStep(cp, &args))
				{
					rollback();
					return false;
				}
				val_op = dst;
			}
			ReleaseScratchOperand(old_op);
		}

		if (program_.steps.size() > saved_steps)
		{
			const size_t n_steps_sz = program_.steps.size() - saved_steps;
			if (n_steps_sz > UINT16_MAX || saved_steps > UINT16_MAX)
			{
				rollback();
				return false;
			}
			program_.exprs.push_back(BoundExprDesc{
				first_step,
				static_cast<uint16_t>(n_steps_sz),
				val_op.slot,
				(val_op.type.id == LogicalTypeId::DECIMAL) ? val_op.type.scale : int8_t{0},
				0});
		}

		out = ExprCompileResult{
			val_op.slot,
			val_op.bank,
			val_op.type,
			(val_op.type.id == LogicalTypeId::DECIMAL) ? val_op.type.scale : int8_t{0}};
		return true;
	}

private:
	bool EmitStep(SerializedExprStep step, const std::vector<StepOperand> *all_args = nullptr)
	{
		if (program_.steps.size() >= UINT16_MAX)
		{
			ok_ = false;
			return false;
		}
		if (all_args != nullptr)
		{
			if (all_args->size() > UINT8_MAX)
			{
				ok_ = false;
				return false;
			}
			if (all_args->size() > yaap::core::kExprStepInlineArgs)
			{
				const size_t extra = all_args->size() - yaap::core::kExprStepInlineArgs;
				if (program_.extra_args.size() > UINT16_MAX ||
					extra > static_cast<size_t>(UINT16_MAX) - program_.extra_args.size())
				{
					ok_ = false;
					return false;
				}
			}
		}
		program_.AppendStep(step, all_args);
		return true;
	}

	uint16_t AddFuncBindingChecked(const BoundFunction &bf)
	{
		if (program_.func_bindings.size() >= UINT16_MAX)
		{
			ok_ = false;
			return 0;
		}
		return program_.AddFuncBinding(bf);
	}

	uint8_t AllocScratchSlot()
	{
		if (free_scratch_mask_ == 0)
		{
			ok_ = false;
			return 0;
		}
		const int idx = __builtin_ctzll(free_scratch_mask_);
		free_scratch_mask_ &= ~(uint64_t{1} << idx);
		return static_cast<uint8_t>(pg_yaap::pipeline::ProjectionOperatorState::kScratchSlotBase + idx);
	}

	void ReleaseScratchSlot(uint8_t slot) noexcept
	{
		constexpr uint16_t kBase = pg_yaap::pipeline::ProjectionOperatorState::kScratchSlotBase;
		constexpr uint16_t kEnd =
			kBase + pg_yaap::pipeline::ProjectionOperatorState::kScratchSlotCount;
		const uint16_t slot16 = static_cast<uint16_t>(slot);
		if (slot16 >= kBase && slot16 < kEnd)
			free_scratch_mask_ |= (uint64_t{1} << (slot16 - kBase));
	}

	void ReleaseScratchOperand(const StepOperand &op) noexcept
	{
		ReleaseScratchSlot(op.slot);
	}

	bool ResolveColumn(const BoundColumnRefExpression *col_expr, const ColumnSchema *&out_col) const
	{
		ColumnRef ref{};
		if (LookupNamedExprInputColumn(col_expr, input_outputs_, cols_, schema_, ref, out_col) && out_col != nullptr)
			return true;
		if (LookupBindingColumn(col_expr->binding, cols_, schema_, ref, out_col) && out_col != nullptr)
			return true;
		return false;
	}

	StepOperand EmitCastStep(StepOperand src, NativeKernelId kid, const char *name, const LogicalType &dst_lt)
	{
		const uint8_t dst_slot = AllocScratchSlot();
		if (!ok_)
			return {};
		const BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			kid, name, {src.type.id}, dst_lt.id);
		const uint16_t bidx = AddFuncBindingChecked(bf);
		if (!ok_)
			return {};
		StepOperand dst{dst_slot, dst_lt.BatchBank(), 0, 0, dst_lt};
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = bidx;
		step.out = dst;
		step.op_param = bf.op_param;
		std::vector<StepOperand> args{src};
		if (!EmitStep(step, &args))
			return {};
		ReleaseScratchOperand(src);
		return dst;
	}

	StepOperand EmitWidenToOutputSlot(StepOperand src)
	{
		if (next_output_slot_ >= kDataChunkMaxSlots)
		{
			ok_ = false;
			return {};
		}
		const uint8_t dst_slot = next_output_slot_++;
		LogicalType out_lt = (src.type.id == LogicalTypeId::DATE ||
							  src.type.id == LogicalTypeId::TINYINT ||
							  src.type.id == LogicalTypeId::SMALLINT ||
							  src.type.id == LogicalTypeId::INTEGER ||
							  src.type.id == LogicalTypeId::BOOLEAN ||
							  src.type.IsSingleByteChar())
			? src.type
			: LogicalType::Bigint();
		StepOperand dst{dst_slot, BatchVectorBank::INT64, 0, 0, out_lt};
		if (src.type.id == LogicalTypeId::UINTEGER)
		{
			const BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCastIntToInt, "cast", {LogicalTypeId::UINTEGER}, LogicalTypeId::BIGINT);
			const uint16_t bidx = AddFuncBindingChecked(bf);
			if (!ok_)
				return {};
			SerializedExprStep step{};
			step.kind = StepKind::CALL_SCALAR;
			step.func_binding_idx = bidx;
			step.out = dst;
			step.op_param = bf.op_param;
			std::vector<StepOperand> args{src};
			if (!EmitStep(step, &args))
				return {};
			ReleaseScratchOperand(src);
			return dst;
		}
		SerializedExprStep cp{};
		cp.kind = StepKind::COPY_SLOT;
		cp.out = dst;
		std::vector<StepOperand> args{src};
		if (!EmitStep(cp, &args))
			return {};
		ReleaseScratchOperand(src);
		return dst;
	}

	StepOperand CoerceOperandToTarget(StepOperand op, const LogicalType &target_lt)
	{
		if (!target_lt.IsValid())
			return op;

		if (op.type.id == LogicalTypeId::BPCHAR &&
			op.bank == BatchVectorBank::INT32 &&
			target_lt.BatchBank() == BatchVectorBank::STRING)
		{
			LogicalType str_bp = op.type;
			str_bp.flags &= ~yaap::core::kFlagBpcharSingleByte;
			op = EmitCastStep(op, NativeKernelId::kChar1ByteToStr, "char1_to_str", str_bp);
			if (!ok_)
				return {};
		}

		if (op.type.id == LogicalTypeId::DECIMAL && target_lt.id == LogicalTypeId::DECIMAL)
		{
			if (op.type.scale != target_lt.scale)
				return EmitCastStep(op, NativeKernelId::kCastDecToDec, "cast", target_lt);
			op.type = target_lt;
			return op;
		}

		if (op.type.id != target_lt.id)
		{
			if (op.type.IsIntegral() && target_lt.id == LogicalTypeId::DECIMAL)
				return EmitCastStep(op, NativeKernelId::kCastIntToDec, "cast", target_lt);
			if (op.type.IsIntegral() && target_lt.IsFloatingPoint())
				return EmitCastStep(op, NativeKernelId::kCastIntToFloat, "cast", target_lt);
			if (op.type.id == LogicalTypeId::DECIMAL && target_lt.IsFloatingPoint())
				return EmitCastStep(op, NativeKernelId::kCastDecToFloat, "cast", target_lt);
			if (op.type.IsIntegral() && target_lt.IsIntegral() &&
				op.bank != target_lt.BatchBank())
			{
				if (op.type.id == LogicalTypeId::UINTEGER)
					return EmitCastStep(op, NativeKernelId::kCastIntToInt, "cast", target_lt);
				const uint8_t s = AllocScratchSlot();
				if (!ok_)
					return {};
				StepOperand dst{s, target_lt.BatchBank(), 0, 0, target_lt};
				SerializedExprStep cp{};
				cp.kind = StepKind::COPY_SLOT;
				cp.out = dst;
				std::vector<StepOperand> args{op};
				if (!EmitStep(cp, &args))
					return {};
				ReleaseScratchOperand(op);
				return dst;
			}
		}

		if (op.bank == BatchVectorBank::INT64 && target_lt.BatchBank() == BatchVectorBank::INT32)
		{
			const uint8_t s = AllocScratchSlot();
			if (!ok_)
				return {};
			StepOperand dst{s, BatchVectorBank::INT32, 0, 0, target_lt};
			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = dst;
			std::vector<StepOperand> args{op};
			if (!EmitStep(cp, &args))
				return {};
			ReleaseScratchOperand(op);
			return dst;
		}
		return op;
	}

	bool CompileColumnRef(const BoundColumnRefExpression *col_expr, StepOperand &out)
	{
		const ColumnSchema *src_col = nullptr;
		if (!ResolveColumn(col_expr, src_col) || src_col == nullptr)
			return false;
		LogicalType lt = SchemaLogicalType(*src_col);
		const BatchVectorBank phys_bank = ColumnDecodeKindToBank(src_col->decode_kind);
		if (phys_bank == BatchVectorBank::STRING && lt.IsSingleByteChar())
			lt.flags &= ~yaap::core::kFlagBpcharSingleByte;

		if (phys_bank == BatchVectorBank::INT64 && lt.BatchBank() == BatchVectorBank::INT32)
		{
			const uint8_t s = AllocScratchSlot();
			if (!ok_)
				return false;
			StepOperand src{src_col->chunk_slot, BatchVectorBank::INT64, 0, 0, lt};
			StepOperand dst{s, BatchVectorBank::INT32, 0, 0, lt};
			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = dst;
			std::vector<StepOperand> args{src};
			if (!EmitStep(cp, &args))
				return false;
			out = dst;
			return true;
		}

		out = StepOperand{src_col->chunk_slot, phys_bank, 0, 0, lt};
		return true;
	}

	bool CompileConstant(const BoundConstantExpression *c, StepOperand &out)
	{
		const LogicalType lt = NormalizeConstantType(c);
		const BatchVectorBank bank = lt.BatchBank();
		const uint8_t slot = AllocScratchSlot();
		if (!ok_)
			return false;
		out = StepOperand{slot, bank, 0, 0, lt};

		SerializedExprStep step{};
		step.out = out;

		if (c->is_null)
		{
			step.kind = StepKind::CONST_NULL;
			return EmitStep(step);
		}

		if (lt.id == LogicalTypeId::DECIMAL)
		{
			bool fits_i64 = false;
			int64_t s64 = 0;
			NumericWideInt wide{};
			if (!TryParseDecimalWideConstant(c, lt.scale, fits_i64, s64, wide))
				return false;
			if (fits_i64)
			{
				step.kind = StepKind::CONST_INT64;
				step.op_param = static_cast<uint64_t>(s64);
			}
			else
			{
				step.kind = StepKind::CONST_WIDE128;
				step.const_len = static_cast<uint32_t>(sizeof(NumericWideInt));
				step.const_offset = program_.AppendConstBytes(&wide, sizeof(NumericWideInt));
			}
			return EmitStep(step);
		}

		switch (bank)
		{
			case BatchVectorBank::DOUBLE:
			{
				double d = 0.0;
				if (c->has_float8_value)
				{
					d = c->float8_value;
				}
				else if (c->has_int64_value)
				{
					d = static_cast<double>(c->int64_value);
				}
				else
				{
					const char *ptr = c->value.c_str();
					char *end = nullptr;
					errno = 0;
					double parsed = std::strtod(ptr, &end);
					while (end != nullptr && *end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
						++end;
					if (errno == 0 && end != ptr && *end == '\0')
					{
						d = parsed;
					}
					else
					{
						Datum fd = (Datum) 0;
						if (!ConvertConstantToDatum(c, FLOAT8OID, -1, fd))
							return false;
						d = DatumGetFloat8(fd);
					}
				}
				step.kind = StepKind::CONST_DOUBLE;
				std::memcpy(&step.op_param, &d, sizeof(double));
				return EmitStep(step);
			}
			case BatchVectorBank::STRING:
			{
				const std::string &bytes = c->has_raw_bytes ? c->raw_bytes : c->value;
				step.kind = StepKind::CONST_BYTES;
				step.const_len = static_cast<uint32_t>(bytes.size());
				step.const_offset = program_.AppendConstBytes(bytes.data(), step.const_len);
				return EmitStep(step);
			}
			case BatchVectorBank::INT32:
			{
				int32_t v = 0;
				if (c->has_int64_value)
				{
					v = static_cast<int32_t>(c->int64_value);
				}
				else if (lt.IsSingleByteChar())
				{
					const std::string &bytes = c->has_raw_bytes ? c->raw_bytes : c->value;
					const uint8_t ch = bytes.empty()
						? static_cast<uint8_t>(lt.id == LogicalTypeId::TINYINT ? 0 : ' ')
						: static_cast<uint8_t>(bytes[0]);
					v = static_cast<int32_t>(ch);
				}
				else if (lt.id == LogicalTypeId::BOOLEAN)
				{
					bool b = false;
					if (!TryParseBoolText(c->value, b))
						return false;
					v = b ? 1 : 0;
				}
				else if (lt.id == LogicalTypeId::DATE)
				{
					Datum d = (Datum) 0;
					if (!ConvertConstantToDatum(c, DATEOID, -1, d))
						return false;
					v = static_cast<int32_t>(DatumGetDateADT(d));
				}
				else if (lt.id == LogicalTypeId::UINTEGER)
				{
					uint32_t u = 0;
					if (!TryParseUInt32Text(c->value, u))
						return false;
					v = static_cast<int32_t>(u);
				}
				else
				{
					int64_t parsed = 0;
					if (!TryParseInt64Text(c->value, parsed))
						return false;
					v = static_cast<int32_t>(parsed);
				}
				step.kind = StepKind::CONST_INT32;
				step.op_param = static_cast<uint64_t>(static_cast<int64_t>(v));
				return EmitStep(step);
			}
			case BatchVectorBank::INT64:
			{
				int64_t v = 0;
				if (c->has_int64_value)
				{
					v = c->int64_value;
				}
				else if (lt.id == LogicalTypeId::TIMESTAMP ||
						 lt.id == LogicalTypeId::TIMESTAMPTZ ||
						 lt.id == LogicalTypeId::TIME)
				{
					Oid oid = TIMESTAMPOID;
					if (lt.id == LogicalTypeId::TIMESTAMPTZ) oid = TIMESTAMPTZOID;
					else if (lt.id == LogicalTypeId::TIME) oid = TIMEOID;
					Datum d = (Datum) 0;
					if (!ConvertConstantToDatum(c, oid, -1, d))
						return false;
					if (lt.id == LogicalTypeId::TIME) v = static_cast<int64_t>(DatumGetTimeADT(d));
					else if (lt.id == LogicalTypeId::TIMESTAMPTZ) v = static_cast<int64_t>(DatumGetTimestampTz(d));
					else v = static_cast<int64_t>(DatumGetTimestamp(d));
				}
				else if (!TryParseInt64Text(c->value, v))
				{
					return false;
				}
				step.kind = StepKind::CONST_INT64;
				step.op_param = static_cast<uint64_t>(v);
				return EmitStep(step);
			}
		}
		return false;
	}

	bool CompileConjunction(const BoundConjunctionExpression *conj, StepOperand &out)
	{
		if (conj->children.empty())
			return false;

		if (conj->conjunction_kind == yaap::ConjunctionKind::NOT)
		{
			if (conj->children.size() != 1)
				return false;
			StepOperand child_op{};
			if (!CompileNode(conj->children[0].get(), child_op) || !ok_)
				return false;
			const uint8_t dst_slot = AllocScratchSlot();
			if (!ok_)
				return false;
			const BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kBoolNot, "not", {LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN);
			const uint16_t bidx = AddFuncBindingChecked(bf);
			if (!ok_)
				return false;
			out = StepOperand{dst_slot, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
			SerializedExprStep step{};
			step.kind = StepKind::CALL_SCALAR;
			step.func_binding_idx = bidx;
			step.out = out;
			std::vector<StepOperand> args{child_op};
			if (!EmitStep(step, &args))
				return false;
			ReleaseScratchOperand(child_op);
			return true;
		}

		const bool is_and = (conj->conjunction_kind == yaap::ConjunctionKind::AND);
		const NativeKernelId kid = is_and ? NativeKernelId::kBoolAnd : NativeKernelId::kBoolOr;
		const char *fname = is_and ? "and" : "or";

		StepOperand cur{};
		if (!CompileNode(conj->children[0].get(), cur) || !ok_)
			return false;
		if (conj->children.size() == 1)
		{
			out = cur;
			return true;
		}

		for (size_t i = 1; i < conj->children.size(); ++i)
		{
			StepOperand rhs{};
			if (!CompileNode(conj->children[i].get(), rhs) || !ok_)
				return false;
			const uint8_t dst_slot = AllocScratchSlot();
			if (!ok_)
				return false;
			const BoundFunction bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				kid, fname, {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN);
			const uint16_t bidx = AddFuncBindingChecked(bf);
			if (!ok_)
				return false;
			StepOperand combined{dst_slot, BatchVectorBank::INT32, 0, 0, LogicalType::Boolean()};
			SerializedExprStep step{};
			step.kind = StepKind::CALL_SCALAR;
			step.func_binding_idx = bidx;
			step.out = combined;
			std::vector<StepOperand> args{cur, rhs};
			if (!EmitStep(step, &args))
				return false;
			ReleaseScratchOperand(cur);
			ReleaseScratchOperand(rhs);
			cur = combined;
		}
		out = cur;
		return true;
	}

	bool CompileCase(const BoundFunctionExpression *fn, StepOperand &out)
	{
		LogicalType out_lt = fn->return_type;
		if (!out_lt.IsValid() && !InferOptimizerExprType(fn, input_outputs_, cols_, schema_, out_lt))
			return false;
		if (out_lt.id == LogicalTypeId::BPCHAR && out_lt.IsSingleByteChar())
			out_lt.flags &= ~yaap::core::kFlagBpcharSingleByte;

		const uint8_t case_slot = AllocScratchSlot();
		if (!ok_)
			return false;
		StepOperand case_out{case_slot, out_lt.BatchBank(), 0, 0, out_lt};

		SerializedExprStep begin_step{};
		begin_step.kind = StepKind::MASK_CASE_BEGIN;
		begin_step.out = case_out;
		if (!EmitStep(begin_step))
			return false;

		std::vector<size_t> branch_commits;
		for (const auto &ch : fn->children)
		{
			const auto *when_fn = dynamic_cast<const BoundFunctionExpression *>(ch.get());
			if (when_fn != nullptr && when_fn->function_name == "when" && when_fn->children.size() == 2)
			{
				StepOperand cond_op{};
				if (!CompileNode(when_fn->children[0].get(), cond_op) || !ok_)
					return false;

				const size_t then_idx = program_.steps.size();
				SerializedExprStep then_step{};
				then_step.kind = StepKind::MASK_CASE_THEN;
				std::vector<StepOperand> cond_args{cond_op};
				if (!EmitStep(then_step, &cond_args))
					return false;
				ReleaseScratchOperand(cond_op);

				StepOperand val_op{};
				if (!CompileNode(when_fn->children[1].get(), val_op) || !ok_)
					return false;
				val_op = CoerceOperandToTarget(val_op, out_lt);
				if (!ok_)
					return false;

				const size_t commit_idx = program_.steps.size();
				SerializedExprStep commit_step{};
				commit_step.kind = StepKind::MASK_CASE_COMMIT_BRANCH;
				commit_step.out = case_out;
				std::vector<StepOperand> val_args{val_op};
				if (!EmitStep(commit_step, &val_args))
					return false;
				ReleaseScratchOperand(val_op);

				program_.steps[then_idx].op_param = static_cast<uint64_t>(commit_idx - then_idx);
				branch_commits.push_back(commit_idx);
			}
			else
			{
				StepOperand else_op{};
				if (!CompileNode(ch.get(), else_op) || !ok_)
					return false;
				else_op = CoerceOperandToTarget(else_op, out_lt);
				if (!ok_)
					return false;

				SerializedExprStep cp{};
				cp.kind = StepKind::COPY_SLOT;
				cp.out = case_out;
				std::vector<StepOperand> else_args{else_op};
				if (!EmitStep(cp, &else_args))
					return false;
				ReleaseScratchOperand(else_op);
			}
		}

		const size_t end_idx = program_.steps.size();
		SerializedExprStep end_step{};
		end_step.kind = StepKind::MASK_CASE_END;
		end_step.out = case_out;
		if (!EmitStep(end_step))
			return false;

		for (size_t ci : branch_commits)
			program_.steps[ci].op_param = static_cast<uint64_t>(end_idx - ci - 1);

		out = case_out;
		return true;
	}

	bool CompileCoalesce(const BoundFunctionExpression *fn, StepOperand &out)
	{
		if (fn->children.empty())
			return false;
		LogicalType out_lt = fn->return_type;
		if (!out_lt.IsValid() && !InferOptimizerExprType(fn, input_outputs_, cols_, schema_, out_lt))
			return false;
		if (out_lt.id == LogicalTypeId::BPCHAR && out_lt.IsSingleByteChar())
			out_lt.flags &= ~yaap::core::kFlagBpcharSingleByte;

		const uint8_t coal_slot = AllocScratchSlot();
		if (!ok_)
			return false;
		StepOperand coal_out{coal_slot, out_lt.BatchBank(), 0, 0, out_lt};

		SerializedExprStep begin_step{};
		begin_step.kind = StepKind::MASK_CASE_BEGIN;
		begin_step.out = coal_out;
		if (!EmitStep(begin_step))
			return false;

		std::vector<size_t> commits;
		commits.reserve(fn->children.size());
		for (const auto &ch : fn->children)
		{
			StepOperand cand_op{};
			if (!CompileNode(ch.get(), cand_op) || !ok_)
				return false;
			cand_op = CoerceOperandToTarget(cand_op, out_lt);
			if (!ok_)
				return false;

			const size_t ci = program_.steps.size();
			SerializedExprStep commit_step{};
			commit_step.kind = StepKind::MASK_COALESCE_COMMIT;
			commit_step.out = coal_out;
			std::vector<StepOperand> cand_args{cand_op};
			if (!EmitStep(commit_step, &cand_args))
				return false;
			ReleaseScratchOperand(cand_op);
			commits.push_back(ci);
		}

		const size_t end_idx = program_.steps.size();
		SerializedExprStep end_step{};
		end_step.kind = StepKind::MASK_CASE_END;
		end_step.out = coal_out;
		if (!EmitStep(end_step))
			return false;

		for (size_t ci : commits)
			program_.steps[ci].op_param = static_cast<uint64_t>(end_idx - ci - 1);

		out = coal_out;
		return true;
	}

	bool ResolveSynthesizedFunction(const BoundFunctionExpression *fn,
									std::vector<StepOperand> &child_ops,
									BoundFunction &out_bf,
									LogicalType &out_ret)
	{
		if (fn->function_name == "is_null" || fn->function_name == "is_not_null")
		{
			if (child_ops.size() != 1)
				return false;
			const bool is_null = (fn->function_name == "is_null");
			out_ret = LogicalType::Boolean();
			out_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				is_null ? NativeKernelId::kIsNull : NativeKernelId::kIsNotNull,
				fn->function_name,
				{child_ops[0].type.id},
				LogicalTypeId::BOOLEAN);
			return true;
		}
		if (fn->function_name == "prefix_slice" && child_ops.size() == 2)
		{
			if (child_ops[0].type.id == LogicalTypeId::BPCHAR &&
				child_ops[0].bank == BatchVectorBank::INT32)
			{
				LogicalType str_bp = child_ops[0].type;
				str_bp.flags &= ~yaap::core::kFlagBpcharSingleByte;
				child_ops[0] = EmitCastStep(
					child_ops[0], NativeKernelId::kChar1ByteToStr, "char1_to_str", str_bp);
				if (!ok_)
					return false;
			}
			out_ret = LogicalType::Varchar();
			out_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kStrPrefixSlice,
				"prefix_slice",
				{LogicalTypeId::VARCHAR, LogicalTypeId::INTEGER},
				LogicalTypeId::VARCHAR);
			return true;
		}
		if (child_ops.size() == 2 &&
			(IsSynthesizedComparisonName(fn->function_name) || IsSynthesizedArithName(fn->function_name)))
		{
			const bool has_const =
				yaap::ExpressionIsUnwrappedConstant(fn->children[0].get()) ||
				yaap::ExpressionIsUnwrappedConstant(fn->children[1].get());
			yaap::SynthesizedBinaryBinding synth{};
			const bool resolved = IsSynthesizedComparisonName(fn->function_name)
				? yaap::TryResolveComparisonBinding(
					  fn->function_name, child_ops[0].type, child_ops[1].type, synth)
				: yaap::TryResolveBinaryArithBinding(
					  fn->function_name, child_ops[0].type, child_ops[1].type, has_const, synth);
			if (!resolved || !synth.bound_fn.IsValid())
				return false;
			if (synth.lhs_cast_kernel != NativeKernelId::kNone)
			{
				child_ops[0] = EmitCastStep(
					child_ops[0], synth.lhs_cast_kernel, "cast", synth.lhs_cast_type);
				if (!ok_)
					return false;
			}
			if (synth.rhs_cast_kernel != NativeKernelId::kNone)
			{
				child_ops[1] = EmitCastStep(
					child_ops[1], synth.rhs_cast_kernel, "cast", synth.rhs_cast_type);
				if (!ok_)
					return false;
			}
			out_bf = std::move(synth.bound_fn);
			out_ret = fn->return_type.IsValid() ? fn->return_type : synth.return_type;
			return true;
		}
		return false;
	}

	bool CompileFunction(const BoundFunctionExpression *fn, StepOperand &out)
	{
		if (fn->function_name == "case")
			return CompileCase(fn, out);
		if (fn->function_name == "when")
			return false;
		if (fn->function_name == "coalesce" ||
			(fn->bound_fn.IsNative() && fn->bound_fn.native_kernel_id == NativeKernelId::kCoalesce))
			return CompileCoalesce(fn, out);

		std::vector<StepOperand> child_ops;
		child_ops.reserve(fn->children.size());
		for (const auto &ch : fn->children)
		{
			StepOperand op{};
			if (!CompileNode(ch.get(), op) || !ok_)
				return false;
			child_ops.push_back(op);
		}

		BoundFunction bf = fn->bound_fn;
		LogicalType ret_lt = fn->return_type;
		if (!bf.IsValid())
		{
			if (!ResolveSynthesizedFunction(fn, child_ops, bf, ret_lt))
				return false;
		}
		if (!ret_lt.IsValid())
			return false;

		if (bf.provider == FunctionProviderKind::NATIVE)
		{
			const bool allow_single_byte_int32 =
				(bf.native_kernel_id == NativeKernelId::kIsNull ||
				 bf.native_kernel_id == NativeKernelId::kIsNotNull);
			if (!allow_single_byte_int32)
			{
				for (size_t i = 0; i < child_ops.size(); ++i)
				{
					if (child_ops[i].type.id == LogicalTypeId::BPCHAR &&
						child_ops[i].bank == BatchVectorBank::INT32)
					{
						LogicalType str_bp = child_ops[i].type;
						str_bp.flags &= ~yaap::core::kFlagBpcharSingleByte;
						child_ops[i] = EmitCastStep(
							child_ops[i], NativeKernelId::kChar1ByteToStr, "char1_to_str", str_bp);
						if (!ok_)
							return false;
					}
				}
			}
			if (ret_lt.id == LogicalTypeId::BPCHAR && ret_lt.IsSingleByteChar())
				ret_lt.flags &= ~yaap::core::kFlagBpcharSingleByte;
		}

		const uint8_t dst_slot = AllocScratchSlot();
		if (!ok_)
			return false;
		const uint16_t bidx = AddFuncBindingChecked(bf);
		if (!ok_)
			return false;
		out = StepOperand{dst_slot, ret_lt.BatchBank(), 0, 0, ret_lt};
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = bidx;
		step.out = out;
		step.op_param = bf.op_param;
		if (!EmitStep(step, &child_ops))
			return false;
		for (const auto &cop : child_ops)
			ReleaseScratchOperand(cop);
		return true;
	}

	bool CompileNode(const Expression *expr, StepOperand &out)
	{
		if (expr == nullptr)
			return false;
		switch (expr->type)
		{
			case ExpressionType::BOUND_COLUMN_REF:
				return CompileColumnRef(static_cast<const BoundColumnRefExpression *>(expr), out);
			case ExpressionType::BOUND_CONSTANT:
				return CompileConstant(static_cast<const BoundConstantExpression *>(expr), out);
			case ExpressionType::BOUND_CONJUNCTION:
				return CompileConjunction(static_cast<const BoundConjunctionExpression *>(expr), out);
			case ExpressionType::BOUND_FUNCTION:
				return CompileFunction(static_cast<const BoundFunctionExpression *>(expr), out);
			default:
				return false;
		}
	}

	ExprProgram &program_;
	uint8_t &next_output_slot_;
	const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs_;
	const std::vector<ColumnRef> &cols_;
	const std::vector<ColumnSchema> &schema_;
	const std::vector<MaterializedOptExpr> *cache_;
	uint64_t free_scratch_mask_ = ~uint64_t{0};
	bool ok_ = true;
};

}  // namespace

LogicalType
SchemaLogicalType(const ColumnSchema &col)
{
	if (col.logical_type.IsValid())
	{
		LogicalType lt = col.logical_type;
		if (col.decode_kind == ColumnDecodeKind::STRING_REF && lt.IsSingleByteChar())
			lt.flags &= ~yaap::core::kFlagBpcharSingleByte;
		return lt;
	}
	switch (col.decode_kind)
	{
		case ColumnDecodeKind::INT32_CHAR:
			return (col.type_oid == CHAROID) ? LogicalType::Tinyint() : LogicalType::Bpchar(1);
		case ColumnDecodeKind::INT32_DATE:
			return LogicalType::Date();
		case ColumnDecodeKind::INT32_INT4:
			if (col.type_oid == BOOLOID) return LogicalType::Boolean();
			if (col.type_oid == INT2OID) return LogicalType::Smallint();
			if (col.type_oid == OIDOID) return LogicalType::UInteger();
			return LogicalType::Integer();
		case ColumnDecodeKind::INT64_INT8:
			if (col.type_oid == DATEOID) return LogicalType::Date();
			if (col.type_oid == TIMESTAMPOID) return LogicalType::Timestamp();
			if (col.type_oid == TIMESTAMPTZOID) return LogicalType::Timestamptz();
			if (col.type_oid == TIMEOID) return LogicalType::Time();
			return LogicalType::Bigint();
		case ColumnDecodeKind::INT64_NUMERIC_SCALED:
		{
			const int sc = yaap::adapter::postgres::PgGetNumericScaleFromTypmod(col.typmod);
			return LogicalType::Decimal(18, static_cast<int8_t>(sc));
		}
		case ColumnDecodeKind::DOUBLE_FLOAT8:
			return LogicalType::Double();
		case ColumnDecodeKind::STRING_REF:
			if (col.type_oid == BPCHAROID)
				return LogicalType::Bpchar(col.typmod >= VARHDRSZ ? static_cast<uint16_t>(col.typmod - VARHDRSZ) : 0);
			if (col.type_oid == UUIDOID)
				return LogicalType::Uuid();
			if (col.type_oid == BYTEAOID)
				return LogicalType::Varbinary();
			return LogicalType::Varchar();
		case ColumnDecodeKind::NONE:
		default:
			return LogicalType::Invalid();
	}
}

bool
InferOptimizerExprType(const Expression *expr,
					   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
					   const std::vector<ColumnRef> &cols,
					   const std::vector<ColumnSchema> &schema,
					   LogicalType &out_type)
{
	if (expr == nullptr)
		return false;

	if (expr->type == ExpressionType::BOUND_COLUMN_REF)
	{
		const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
		ColumnRef ref{};
		const ColumnSchema *src = nullptr;
		if ((!LookupNamedExprInputColumn(col_expr, input_outputs, cols, schema, ref, src) || src == nullptr) &&
			(!LookupBindingColumn(col_expr->binding, cols, schema, ref, src) || src == nullptr))
			return false;
		out_type = expr->return_type.IsValid() ? expr->return_type : SchemaLogicalType(*src);
		if (src->decode_kind == ColumnDecodeKind::STRING_REF && out_type.IsSingleByteChar())
			out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
		return out_type.IsValid();
	}

	if (expr->return_type.IsValid())
	{
		out_type = expr->return_type;
		if (expr->type == ExpressionType::BOUND_FUNCTION)
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if ((fn->function_name == "case" || fn->function_name == "coalesce" ||
				 fn->bound_fn.IsNative()) &&
				out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
				out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
		}
		return true;
	}

	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		out_type = NormalizeConstantType(static_cast<const BoundConstantExpression *>(expr));
		return out_type.IsValid();
	}

	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		out_type = LogicalType::Boolean();
		return true;
	}

	if (expr->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
		if (IsSynthesizedComparisonName(fn->function_name) ||
			fn->function_name == "is_null" || fn->function_name == "is_not_null" ||
			fn->function_name == "~~" || fn->function_name == "!~~" ||
			fn->function_name == "~~*" || fn->function_name == "!~~*" ||
			fn->function_name == "like" || fn->function_name == "not_like" ||
			fn->function_name == "ilike" || fn->function_name == "not_ilike")
		{
			out_type = LogicalType::Boolean();
			return true;
		}
		if (fn->function_name == "prefix_slice")
		{
			out_type = LogicalType::Varchar();
			return true;
		}
		if (fn->function_name == "case")
		{
			for (const auto &ch : fn->children)
			{
				const auto *w = dynamic_cast<const BoundFunctionExpression *>(ch.get());
				const Expression *val = (w != nullptr && w->function_name == "when" && w->children.size() == 2)
					? w->children[1].get() : ch.get();
				if (InferOptimizerExprType(val, input_outputs, cols, schema, out_type))
				{
					if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
						out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
					return true;
				}
			}
			return false;
		}
		if (fn->function_name == "coalesce" && !fn->children.empty())
		{
			if (!InferOptimizerExprType(fn->children[0].get(), input_outputs, cols, schema, out_type))
				return false;
			if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
				out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
			return true;
		}
		if (fn->children.size() == 2 && IsSynthesizedArithName(fn->function_name))
		{
			LogicalType lt{}, rt{};
			if (!InferOptimizerExprType(fn->children[0].get(), input_outputs, cols, schema, lt) ||
				!InferOptimizerExprType(fn->children[1].get(), input_outputs, cols, schema, rt))
				return false;
			const bool has_const =
				yaap::ExpressionIsUnwrappedConstant(fn->children[0].get()) ||
				yaap::ExpressionIsUnwrappedConstant(fn->children[1].get());
			yaap::SynthesizedBinaryBinding synth{};
			if (yaap::TryResolveBinaryArithBinding(fn->function_name, lt, rt, has_const, synth) &&
				synth.return_type.IsValid())
			{
				out_type = synth.return_type;
				return true;
			}
		}
	}
	return false;
}

bool
CompileOptimizerExpr(const Expression *expr,
					 ExprProgram &program,
					 uint8_t &next_output_slot,
					 const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
					 const std::vector<ColumnRef> &cols,
					 const std::vector<ColumnSchema> &schema,
					 const std::vector<MaterializedOptExpr> *cache,
					 ExprCompileResult &out,
					 bool force_new_output_slot,
					 bool widen_int32_to_int64)
{
	ExprCompiler compiler(program, next_output_slot, input_outputs, cols, schema, cache);
	return compiler.CompileRoot(expr, force_new_output_slot, widen_int32_to_int64, out);
}

uint8_t
NextFreeSlot(const std::vector<ColumnSchema> &schema)
{
	uint8_t next_slot = 0;
	for (const ColumnSchema &col : schema)
	{
		const uint8_t candidate = static_cast<uint8_t>(col.chunk_slot + 1);
		if (candidate > next_slot)
			next_slot = candidate;
	}
	return next_slot;
}

bool
ClassifyOptimizerAggregate(const BoundAggregateExpression *agg,
						   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						   const std::vector<ColumnRef> &cols,
						   const std::vector<ColumnSchema> &schema,
						   ExprProgram &expr_program,
						   std::vector<MaterializedOptExpr> &materialized_exprs,
						   uint8_t &next_slot,
						   AggFuncDesc &out_desc,
						   TdcAggKind &out_kind,
						   int16_t &out_numeric_scale,
						   LogicalType &out_type,
						   bool &out_input_is_string)
{
	if (agg == nullptr)
		return false;

	out_desc = AggFuncDesc{InvalidOid, InvalidOid, InvalidOid, 0, 0};
	out_numeric_scale = 0;
	out_type = agg->return_type;
	out_input_is_string = false;

	if (agg->agg_kind == yaap::AggregateKind::COUNT_STAR ||
		(agg->children.empty() && agg->agg_kind == yaap::AggregateKind::COUNT))
	{
		out_kind = TdcAggKind::COUNT_STAR;
		out_type = LogicalType::Bigint();
		return true;
	}
	if (agg->children.size() != 1 || agg->children[0] == nullptr)
		return false;

	const Expression *arg = agg->children[0].get();
	const bool is_count_non_distinct =
		(agg->agg_kind == yaap::AggregateKind::COUNT && !agg->is_distinct);

	ExprCompileResult compiled{};
	if (!CompileOptimizerExpr(arg,
							  expr_program,
							  next_slot,
							  input_outputs,
							  cols,
							  schema,
							  &materialized_exprs,
							  compiled,
							  false,
							  !is_count_non_distinct))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: classify aggregate compile failed fn=%s kind=%d",
				 agg->function_name.c_str(), static_cast<int>(agg->agg_kind));
		return false;
	}

	if (arg->type != ExpressionType::BOUND_COLUMN_REF)
	{
		materialized_exprs.push_back(MaterializedOptExpr{
			arg, compiled.type, compiled.bank, compiled.numeric_scale, compiled.slot});
	}

	out_desc.input_col_idx = compiled.slot;

	switch (agg->agg_kind)
	{
		case yaap::AggregateKind::COUNT:
			if (agg->is_distinct)
			{
				if (compiled.bank == BatchVectorBank::DOUBLE)
					return false;
				out_kind = TdcAggKind::COUNT_DISTINCT_NONNULL;
				out_input_is_string = (compiled.bank == BatchVectorBank::STRING);
			}
			else
			{
				out_kind = TdcAggKind::COUNT_NONNULL;
				out_input_is_string = (compiled.bank == BatchVectorBank::STRING);
			}
			out_type = LogicalType::Bigint();
			return true;

		case yaap::AggregateKind::SUM:
			if (compiled.bank != BatchVectorBank::INT64)
				return false;
			if (agg->return_type.id == LogicalTypeId::BIGINT &&
				compiled.type.id != LogicalTypeId::DECIMAL)
			{
				out_kind = TdcAggKind::SUM_INT64;
				out_numeric_scale = 0;
				out_type = LogicalType::Bigint();
			}
			else
			{
				out_kind = TdcAggKind::SUM_NUMERIC;
				out_numeric_scale = (compiled.type.id == LogicalTypeId::DECIMAL)
					? compiled.type.scale : int16_t{0};
				out_type = LogicalType::Decimal(38, static_cast<int8_t>(out_numeric_scale));
			}
			return true;

		case yaap::AggregateKind::AVG:
		case yaap::AggregateKind::STDDEV_SAMP:
			if (compiled.bank != BatchVectorBank::INT64)
				return false;
			out_kind = (agg->agg_kind == yaap::AggregateKind::AVG)
				? TdcAggKind::AVG_NUMERIC
				: TdcAggKind::STDDEV_SAMP;
			out_numeric_scale = static_cast<int16_t>(
				((compiled.type.id == LogicalTypeId::DECIMAL) ? compiled.type.scale : int16_t{0}) +
				kAvgNumericExtraScale);
			out_type = LogicalType::Decimal(38, static_cast<int8_t>(out_numeric_scale));
			return true;

		case yaap::AggregateKind::MIN:
		case yaap::AggregateKind::MAX:
		{
			const bool is_min = (agg->agg_kind == yaap::AggregateKind::MIN);
			if (compiled.type.id == LogicalTypeId::DECIMAL)
			{
				out_kind = is_min ? TdcAggKind::MIN_NUMERIC : TdcAggKind::MAX_NUMERIC;
				out_numeric_scale = compiled.type.scale;
				out_type = LogicalType::Decimal(
					compiled.type.precision > 18 ? 38 : 18, compiled.type.scale);
				return true;
			}
			if (compiled.bank == BatchVectorBank::STRING)
			{
				out_kind = is_min ? TdcAggKind::MIN_STRING : TdcAggKind::MAX_STRING;
				out_input_is_string = true;
				out_type = compiled.type;
				if (out_type.IsSingleByteChar())
					out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
				return true;
			}
			if (compiled.bank == BatchVectorBank::INT64)
			{
				out_kind = is_min ? TdcAggKind::MIN_INT64 : TdcAggKind::MAX_INT64;
				out_type = compiled.type.IsValid() ? compiled.type : agg->return_type;
				return true;
			}
			return false;
		}

		default:
			return false;
	}
}

bool
BuildOptimizerAggOutput(const PhysicalHashAggregate &agg,
						const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						const std::vector<ColumnRef> &input_cols,
						const std::vector<ColumnSchema> &input_schema,
						const AggBuildState &agg_state,
						std::vector<ColumnRef> &out_cols,
						std::vector<ColumnSchema> &out_schema)
{
	out_cols.clear();
	out_schema.clear();
	if (agg.groups.size() + agg.expressions.size() > kDataChunkMaxSlots)
		return false;

	for (size_t i = 0; i < agg.groups.size(); ++i)
	{
		ColumnSchema cs{};
		if (i < agg_state.group_schemas.size())
		{
			cs = agg_state.group_schemas[i];
		}
		else
		{
			const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(agg.groups[i]);
			if (col_expr == nullptr)
				return false;
			ColumnRef ref{};
			const ColumnSchema *src = nullptr;
			if ((!LookupNamedExprInputColumn(col_expr, input_outputs, input_cols, input_schema, ref, src) ||
				 src == nullptr) &&
				(!LookupBindingColumn(col_expr->binding, input_cols, input_schema, ref, src) ||
				 src == nullptr))
				return false;
			cs = *src;
		}
		cs.chunk_slot = static_cast<uint8_t>(i);
		cs.src_attno = 0;
		out_schema.push_back(cs);
		out_cols.push_back(BindingToColumnRef(yaap::ColumnBinding{
			agg.group_index,
			yaap::ProjectionIndex{i}}));
	}

	const auto &reg = CurrentTypeRegistry();
	for (size_t i = 0; i < agg_state.agg_kinds.size(); ++i)
	{
		LogicalType out_lt = (i < agg_state.agg_out_types.size() && agg_state.agg_out_types[i].IsValid())
			? agg_state.agg_out_types[i]
			: LogicalType::Bigint();
		ColumnSchema cs{};
		if (!MapProjectedExprSchema(out_lt, reg, static_cast<uint8_t>(agg.groups.size() + i), cs))
			return false;

		switch (agg_state.agg_kinds[i])
		{
			case TdcAggKind::COUNT_STAR:
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
			case TdcAggKind::SUM_INT64:
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
				cs.decode_kind = ColumnDecodeKind::INT64_INT8;
				break;
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			case TdcAggKind::STDDEV_SAMP:
				cs.decode_kind = ColumnDecodeKind::INT64_NUMERIC_SCALED;
				cs.typmod = MakeNumericTypmod(38, agg_state.agg_numeric_scales[i]);
				cs.codec.pg_typmod = cs.typmod;
				cs.logical_type = LogicalType::Decimal(38, static_cast<int8_t>(agg_state.agg_numeric_scales[i]));
				cs.codec.scale = static_cast<int8_t>(agg_state.agg_numeric_scales[i]);
				break;
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_NUMERIC:
			{
				const int prec = out_lt.precision > 18 ? 38 : 18;
				cs.decode_kind = ColumnDecodeKind::INT64_NUMERIC_SCALED;
				cs.typmod = MakeNumericTypmod(prec, agg_state.agg_numeric_scales[i]);
				cs.codec.pg_typmod = cs.typmod;
				cs.logical_type = LogicalType::Decimal(static_cast<uint8_t>(prec),
													   static_cast<int8_t>(agg_state.agg_numeric_scales[i]));
				cs.codec.scale = static_cast<int8_t>(agg_state.agg_numeric_scales[i]);
				break;
			}
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
				cs.decode_kind = ColumnDecodeKind::STRING_REF;
				break;
			default:
				return false;
		}
		out_schema.push_back(cs);
		out_cols.push_back(ColumnRef{
			static_cast<Index>(agg.aggregate_index.index + 1),
			static_cast<AttrNumber>(i + 1)});
	}

	return out_cols.size() == out_schema.size();
}

bool
CollectJoinKeys(const Expression *expr,
				const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
				const std::vector<ColumnRef> &left_cols,
				const std::vector<ColumnSchema> &left_schema,
				const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
				const std::vector<ColumnRef> &right_cols,
				const std::vector<ColumnSchema> &right_schema,
				std::vector<ColumnRef> &left_keys,
				std::vector<ColumnRef> &right_keys,
				std::vector<Expression *> &residuals)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind != yaap::ConjunctionKind::AND)
		{
			residuals.push_back(const_cast<Expression *>(expr));
			return true;
		}
		for (const auto &child : conj->children)
		{
			if (!CollectJoinKeys(child.get(),
								 left_outputs,
								 left_cols,
								 left_schema,
								 right_outputs,
								 right_cols,
								 right_schema,
								 left_keys,
								 right_keys,
								 residuals))
				return false;
		}
		return true;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}
	const auto *func = static_cast<const BoundFunctionExpression *>(expr);
	if (func->function_name != "=" || func->children.size() != 2)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}
	const auto *lhs = dynamic_cast<const BoundColumnRefExpression *>(func->children[0].get());
	const auto *rhs = dynamic_cast<const BoundColumnRefExpression *>(func->children[1].get());
	if (lhs == nullptr || rhs == nullptr)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}

	ColumnRef lhs_left_ref{};
	ColumnRef lhs_right_ref{};
	ColumnRef rhs_left_ref{};
	ColumnRef rhs_right_ref{};
	const ColumnSchema *lhs_left_schema = nullptr;
	const ColumnSchema *lhs_right_schema = nullptr;
	const ColumnSchema *rhs_left_schema = nullptr;
	const ColumnSchema *rhs_right_schema = nullptr;
	const bool lhs_left = LookupNamedExprInputColumn(lhs, left_outputs, left_cols, left_schema, lhs_left_ref, lhs_left_schema);
	const bool lhs_right = LookupNamedExprInputColumn(lhs, right_outputs, right_cols, right_schema, lhs_right_ref, lhs_right_schema);
	const bool rhs_left = LookupNamedExprInputColumn(rhs, left_outputs, left_cols, left_schema, rhs_left_ref, rhs_left_schema);
	const bool rhs_right = LookupNamedExprInputColumn(rhs, right_outputs, right_cols, right_schema, rhs_right_ref, rhs_right_schema);
	if (lhs_left && rhs_right &&
		lhs_left_schema != nullptr && rhs_right_schema != nullptr &&
		lhs_left_schema->decode_kind == rhs_right_schema->decode_kind)
	{
		left_keys.push_back(lhs_left_ref);
		right_keys.push_back(rhs_right_ref);
		return true;
	}
	if (lhs_right && rhs_left &&
		lhs_right_schema != nullptr && rhs_left_schema != nullptr &&
		lhs_right_schema->decode_kind == rhs_left_schema->decode_kind)
	{
		left_keys.push_back(rhs_left_ref);
		right_keys.push_back(lhs_right_ref);
		return true;
	}
	if (pg_yaap_trace_hooks &&
		((lhs_left || lhs_right) && (rhs_left || rhs_right)))
		elog(LOG,
			 "pg_yaap: collect join keys schema mismatch lhs=(%zu,%zu left=%d right=%d) rhs=(%zu,%zu left=%d right=%d) lhs_left_decode=%d lhs_right_decode=%d rhs_left_decode=%d rhs_right_decode=%d",
			 lhs->binding.table_index.index,
			 lhs->binding.column_index.index,
			 lhs_left ? 1 : 0,
			 lhs_right ? 1 : 0,
			 rhs->binding.table_index.index,
			 rhs->binding.column_index.index,
			 rhs_left ? 1 : 0,
			 rhs_right ? 1 : 0,
			 lhs_left_schema != nullptr ? static_cast<int>(lhs_left_schema->decode_kind) : -1,
			 lhs_right_schema != nullptr ? static_cast<int>(lhs_right_schema->decode_kind) : -1,
			 rhs_left_schema != nullptr ? static_cast<int>(rhs_left_schema->decode_kind) : -1,
			 rhs_right_schema != nullptr ? static_cast<int>(rhs_right_schema->decode_kind) : -1);
	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: collect join keys side miss lhs=(%zu,%zu left=%d right=%d) rhs=(%zu,%zu left=%d right=%d)",
			 lhs->binding.table_index.index,
			 lhs->binding.column_index.index,
			 lhs_left ? 1 : 0,
			 lhs_right ? 1 : 0,
			 rhs->binding.table_index.index,
			 rhs->binding.column_index.index,
			 rhs_left ? 1 : 0,
			 rhs_right ? 1 : 0);
	residuals.push_back(const_cast<Expression *>(expr));
	return true;
}

static bool
HasOuterHashJoin(const PipelineOperator *op)
{
	if (op == nullptr)
		return false;
	if (op->type() == pg_yaap::pipeline::PhysicalOperatorType::WINDOW)
		return true;
	if (op->type() == pg_yaap::pipeline::PhysicalOperatorType::HASH_JOIN) {
		const auto *join = static_cast<const PipelineHashJoin *>(op);
		if (join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::LEFT ||
			join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::RIGHT ||
			join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::FULL)
			return true;
	}
	for (const auto &child : op->children())
		if (HasOuterHashJoin(child.get()))
			return true;
	return false;
}

std::unique_ptr<PipelineOperator>
BuildOutputContract(OptimizerNodeTranslation &node,
					QueryDesc *queryDesc,
					PgYaapQueryState *state)
{
	if (node.op == nullptr || state == nullptr || state->runtime_dsa == nullptr || node.schema.empty())
		return nullptr;
	TupleDataLayout output_layout;
	if (!BuildColumnOnlyLayout(node.schema, output_layout))
		return nullptr;
	if (HasOuterHashJoin(node.op.get()))
		TupleDataLayoutEnableValidity(&output_layout);
	dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(node.schema, state->runtime_dsa);
	dsa_pointer output_layout_dp = SerializeTupleDataLayout(output_layout, state->runtime_dsa);
	if (!DsaPointerIsValid(output_schema_dp) || !DsaPointerIsValid(output_layout_dp))
		return nullptr;
	const bool topn_output =
		!node.final_sort_keys.empty() &&
		node.limit_count > 0;
	const bool unsorted_limit_output =
		node.final_sort_keys.empty() &&
		node.limit_count > 0;
	const uint64_t keep_rows_u64 = (node.limit_count > 0)
		? (node.limit_offset <= UINT64_MAX - node.limit_count
			? node.limit_offset + node.limit_count
			: UINT64_MAX)
		: 0;
	uint32_t row_capacity = EstimateInitialResultRows(queryDesc, node.estimated_groups);
	if (topn_output)
		row_capacity = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(row_capacity, node.limit_count)));
	else if (unsorted_limit_output && keep_rows_u64 <= 4096)
		row_capacity = static_cast<uint32_t>(std::max<uint64_t>(1, keep_rows_u64));
	dsa_pointer segment_arena_dp = InvalidDsaPointer;
	dsa_pointer buffer_state_dp = InvalidDsaPointer;
	if (state->runtime_dsm != nullptr)
	{
		shm_toc *toc = shm_toc_attach(pipeline::PIPELINE_DSM_MAGIC,
			dsm_segment_address(state->runtime_dsm));
		if (toc != nullptr)
		{
			auto *control = static_cast<pipeline::PipelineSharedControl *>(
				shm_toc_lookup(toc, pipeline::PIPELINE_DSM_KEY_CONTROL, true));
			if (control != nullptr)
			{
				segment_arena_dp = control->shared_segment_arena_root;
				buffer_state_dp = control->buffer_state_root;
			}
		}
	}
	if ((topn_output && node.limit_count <= 4096) ||
		(unsorted_limit_output && keep_rows_u64 <= 4096))
	{
		segment_arena_dp = InvalidDsaPointer;
		buffer_state_dp = InvalidDsaPointer;
	}
	const dsa_pointer output_payload_dp = BuildOutputTdc(state->runtime_dsa,
		output_layout_dp, output_layout, row_capacity, segment_arena_dp, buffer_state_dp);
	if (!DsaPointerIsValid(output_payload_dp))
		return nullptr;
	if (auto *output_payload = static_cast<pipeline::OutputSharedPayload *>(
			dsa_get_address(state->runtime_dsa, output_payload_dp)))
		output_payload->skip_emit_rows = node.limit_offset;
	const dsa_pointer final_sort_keys_dp = BuildFilterArray(state->runtime_dsa,
		node.final_sort_keys.data(),
		sizeof(SortKeyDesc),
		node.final_sort_keys.size());
	if (!node.final_sort_keys.empty() && !DsaPointerIsValid(final_sort_keys_dp))
		return nullptr;

	auto output_op = std::make_unique<OutputSink>(
		queryDesc->dest,
		queryDesc->tupDesc,
		static_cast<int>(queryDesc->operation),
		output_schema_dp,
		output_layout_dp,
		final_sort_keys_dp,
		static_cast<uint16_t>(node.final_sort_keys.size()),
		output_payload_dp,
		row_capacity,
		node.limit_count,
		nullptr);
	output_op->SetSkipEmitRows(node.limit_offset);
	output_op->AddChild(std::move(node.op));
	return output_op;
}

}  // namespace pg_yaap::optimizer_translator_detail
