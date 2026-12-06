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

using yaap::core::BoundExprDesc;
using yaap::core::BoundFunction;
using yaap::core::CmpKind;
using yaap::core::ExprProgram;
using yaap::core::FunctionProviderKind;
using yaap::core::FunctionRegistry;
using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::MakeStepOperand;
using yaap::core::NativeKernelId;
using yaap::core::NumericWideInt;
using yaap::core::PhysicalType;
using yaap::core::SerializedExprStep;
using yaap::core::StepKind;
using yaap::core::StepOperand;

namespace {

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
	if (c == nullptr || c->IsNull())
		return false;
	if (c->val.HasInt64())
	{
		out_fits_int64 = true;
		out_i64 = c->val.GetInt64();
		/* A DECIMAL of the 64-bit bank keeps -Infinity / Infinity / NaN when it
		 * is read in the 128-bit bank. */
		const LogicalType const_type = c->return_type.IsValid() ? c->return_type : c->val.type();
		out_wide = (const_type.id == LogicalTypeId::DECIMAL) ? yaap::core::DecimalWiden(out_i64)
															 : yaap::core::WideIntFromInt64(out_i64);
		return true;
	}
	if (c->val.HasInt128())
	{
		out_wide = c->val.GetInt128();
		out_fits_int64 = yaap::core::WideIntFitsInt64(out_wide) &&
						 !yaap::core::IsDecimalSpecial(out_wide);
		if (out_fits_int64)
			out_i64 = static_cast<int64_t>(yaap::core::WideIntLow64(out_wide));
		return true;
	}
	/* A finite number whose int64 would be the code of -Infinity / Infinity /
	 * NaN in the 64-bit bank (see DecimalFitsBank64) is not stored there: it
	 * goes to the 128-bit bank. */
	if (ScaleConstantToTargetScale(c, target_scale, out_i64))
	{
		out_fits_int64 = !yaap::core::IsDecimalSpecial(out_i64);
		out_wide = yaap::core::WideIntFromInt64(out_i64);
		return true;
	}
	Datum nd = (Datum) 0;
	if (!ConvertConstantToDatum(
			c,
			yaap::adapter::postgres::PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Decimal()),
			-1,
			nd))
		return false;
	if (!pg_yaap::TryFastNumericToScaledWideInt(nd, target_scale, &out_wide))
		return false;
	out_fits_int64 = yaap::core::WideIntFitsInt64(out_wide) &&
					 !yaap::core::IsDecimalSpecial(static_cast<int64_t>(out_wide));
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
	LogicalType lt = c->return_type.IsValid() ? c->return_type : c->val.type();
	if (!lt.IsValid())
	{
		if (c->val.HasFloat64())
			return LogicalType::Double();
		if (c->val.HasInt128())
			return LogicalType::Decimal(38, 2);
		if (c->val.HasInt64())
			return LogicalType::Bigint();
		return LogicalType::Varchar();
	}
	if (lt.id == LogicalTypeId::BPCHAR && lt.IsSingleByteChar() && !c->IsNull() && !c->val.HasInt64())
	{
		const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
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
					 ExprCompileResult &out,
					 bool keep_output_in_scratch = false)
	{
		if (expr == nullptr)
			return false;

		static_assert(ExprEvalScratchState::kScratchSlotCount == 64,
					  "free_scratch_mask_ assumes 64 scratch slots");
		free_scratch_mask_ = ~uint64_t{0};

		if (!force_new_output_slot && cache_ != nullptr)
		{
			for (const auto &entry : *cache_)
			{
				if (entry.expr == expr)
				{
					out = ExprCompileResult{entry.slot, entry.phys, entry.type, entry.scale};
					return true;
				}
			}
		}

		if (expr->type == ExpressionType::BOUND_COLUMN_REF && !force_new_output_slot)
		{
			const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
			const ColumnSchema *src_col = nullptr;
			if (!ResolveColumn(col_expr, src_col) || src_col == nullptr)
				return false;
			LogicalType lt = SchemaLogicalType(*src_col);
			const PhysicalType phys = src_col->storage_phys;
			if (phys == PhysicalType::STRING && lt.IsSingleByteChar())
				lt.flags &= ~yaap::core::kFlagBpcharSingleByte;
			const int8_t scale = (lt.id == LogicalTypeId::DECIMAL) ? lt.scale : int8_t{0};
			if (keep_output_in_scratch)
			{
				if (program_.steps.size() > UINT16_MAX)
					return false;
				program_.exprs.push_back(BoundExprDesc{
					static_cast<uint16_t>(program_.steps.size()),
					0,
					src_col->chunk_slot,
					scale,
					0});
			}
			out = ExprCompileResult{
				src_col->chunk_slot,
				phys,
				lt,
				scale};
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

		if (!keep_output_in_scratch && (val_op.slot >= kDataChunkMaxSlots || force_new_output_slot))
		{
			if (next_output_slot_ >= kDataChunkMaxSlots)
			{
				rollback();
				return false;
			}
			const StepOperand old_op = val_op;
			const uint8_t dst_slot = next_output_slot_++;
			const bool can_retarg_last =
				val_op.slot >= ExprEvalScratchState::kScratchSlotBase &&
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
				StepOperand dst = MakeStepOperand(dst_slot, val_op.type);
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

		const int8_t out_scale = (val_op.type.id == LogicalTypeId::DECIMAL) ? val_op.type.scale : int8_t{0};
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
				out_scale,
				0});
		}
		else if (keep_output_in_scratch)
		{
			if (saved_steps > UINT16_MAX)
			{
				rollback();
				return false;
			}
			program_.exprs.push_back(BoundExprDesc{
				first_step,
				0,
				val_op.slot,
				out_scale,
				0});
		}

		if (keep_output_in_scratch)
			ReleaseScratchOperand(val_op);

		out = ExprCompileResult{
			val_op.slot,
			val_op.BankType(),
			val_op.type,
			out_scale};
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
		return static_cast<uint8_t>(ExprEvalScratchState::kScratchSlotBase + idx);
	}

	void ReleaseScratchSlot(uint8_t slot) noexcept
	{
		constexpr uint16_t kBase = ExprEvalScratchState::kScratchSlotBase;
		constexpr uint16_t kEnd =
			kBase + ExprEvalScratchState::kScratchSlotCount;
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
			kid, name, {src.type}, dst_lt);
		const uint16_t bidx = AddFuncBindingChecked(bf);
		if (!ok_)
			return {};
		StepOperand dst = MakeStepOperand(dst_slot, dst_lt);
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = bidx;
		step.out = dst;
		step.bind_data = bf.bind_data;
		std::vector<StepOperand> args{src};
		if (!EmitStep(step, &args))
			return {};
		ReleaseScratchOperand(src);
		return dst;
	}

	StepOperand CoerceOperandToTarget(StepOperand op, const LogicalType &target_lt)
	{
		if (!target_lt.IsValid())
			return op;

		const PhysicalType target_bank = target_lt.StoragePhysicalType();
		if (op.type.id == LogicalTypeId::BPCHAR &&
			op.BankType() == PhysicalType::INT8 &&
			target_bank == PhysicalType::STRING)
		{
			LogicalType str_bp = op.type;
			str_bp.flags &= ~yaap::core::kFlagBpcharSingleByte;
			op = EmitCastStep(op, NativeKernelId::kChar1ByteToStr, "char1_to_str", str_bp);
			if (!ok_)
				return {};
		}

		if (op.type.id == LogicalTypeId::DECIMAL && target_lt.id == LogicalTypeId::DECIMAL)
		{
			if (op.type.scale != target_lt.scale || op.BankType() != target_bank)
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
			if (op.type.IsFloatingPoint() && target_lt.id == LogicalTypeId::DECIMAL)
				return EmitCastStep(op, NativeKernelId::kCastFloatToDec, "cast", target_lt);
			if (op.type.IsFloatingPoint() && target_lt.IsFloatingPoint() &&
				op.BankType() != target_bank)
				return EmitCastStep(op, NativeKernelId::kCastFloatToFloat, "cast", target_lt);
			if (op.type.IsIntegral() && target_lt.IsIntegral() &&
				op.BankType() != target_bank)
				return EmitCastStep(op, NativeKernelId::kCastIntToInt, "cast", target_lt);
		}

		if (op.BankType() != target_bank)
		{
			const uint8_t s = AllocScratchSlot();
			if (!ok_)
				return {};
			StepOperand dst = MakeStepOperand(s, target_lt);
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
		const PhysicalType phys = src_col->storage_phys;
		if (phys == PhysicalType::STRING && lt.IsSingleByteChar())
			lt.flags &= ~yaap::core::kFlagBpcharSingleByte;

		if (phys != lt.StoragePhysicalType())
		{
			const uint8_t s = AllocScratchSlot();
			if (!ok_)
				return false;
			LogicalType src_lt = lt;
			switch (phys)
			{
				case PhysicalType::INT8:    src_lt = LogicalType::Tinyint(); break;
				case PhysicalType::INT16:   src_lt = LogicalType::Smallint(); break;
				case PhysicalType::INT32:   src_lt = LogicalType::Integer(); break;
				case PhysicalType::UINT32:  src_lt = LogicalType::UInteger(); break;
				case PhysicalType::INT64:   src_lt = (lt.id == LogicalTypeId::DECIMAL) ? LogicalType::Decimal(18, lt.scale) : LogicalType::Bigint(); break;
				case PhysicalType::INT128:  src_lt = (lt.id == LogicalTypeId::DECIMAL) ? LogicalType::Decimal(38, lt.scale) : LogicalType::Hugeint(); break;
				case PhysicalType::FLOAT32: src_lt = LogicalType::Real(); break;
				case PhysicalType::FLOAT64: src_lt = LogicalType::Double(); break;
				case PhysicalType::STRING:  src_lt = LogicalType::Varchar(); break;
				default: break;
			}
			StepOperand src = MakeStepOperand(src_col->chunk_slot, src_lt);
			StepOperand dst = MakeStepOperand(s, lt);
			SerializedExprStep cp{};
			cp.kind = StepKind::COPY_SLOT;
			cp.out = dst;
			std::vector<StepOperand> args{src};
			if (!EmitStep(cp, &args))
				return false;
			out = dst;
			return true;
		}

		out = MakeStepOperand(src_col->chunk_slot, lt);
		return true;
	}

	bool CompileConstant(const BoundConstantExpression *c, StepOperand &out)
	{
		LogicalType lt = NormalizeConstantType(c);
		PhysicalType bank = lt.StoragePhysicalType();
		const uint8_t slot = AllocScratchSlot();
		if (!ok_)
			return false;
		out = MakeStepOperand(slot, lt);

		SerializedExprStep step{};
		step.out = out;

		if (c->IsNull())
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
			if (bank == PhysicalType::INT64 && fits_i64)
			{
				step.kind = StepKind::CONST_INT64;
				step.imm_u64 = static_cast<uint64_t>(s64);
			}
			else
			{
				if (bank != PhysicalType::INT128)
				{
					lt.precision = 38;
					lt.physical_type = PhysicalType::INT128;
					out = MakeStepOperand(slot, lt);
					step.out = out;
				}
				step.kind = StepKind::CONST_INT128;
				step.const_len = static_cast<uint32_t>(sizeof(NumericWideInt));
				step.const_offset = program_.AppendConstBytes(&wide, sizeof(NumericWideInt));
			}
			return EmitStep(step);
		}

		switch (bank)
		{
			case PhysicalType::FLOAT32:
			{
				float f = 0.0f;
				if (c->val.HasFloat64())
				{
					f = static_cast<float>(c->val.GetFloat64());
				}
				else if (c->val.HasInt64())
				{
					f = static_cast<float>(c->val.GetInt64());
				}
				else
				{
					Datum fd = (Datum) 0;
					if (!ConvertConstantToDatum(
							c,
							yaap::adapter::postgres::PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Real()),
							-1,
							fd))
						return false;
					f = DatumGetFloat4(fd);
				}
				uint32_t bits = 0;
				std::memcpy(&bits, &f, sizeof(float));
				step.kind = StepKind::CONST_FLOAT32;
				step.imm_u64 = static_cast<uint64_t>(bits);
				return EmitStep(step);
			}
			case PhysicalType::FLOAT64:
			{
				double d = 0.0;
				if (c->val.HasFloat64())
				{
					d = c->val.GetFloat64();
				}
				else if (c->val.HasInt64())
				{
					d = static_cast<double>(c->val.GetInt64());
				}
				else
				{
					const char *ptr = c->Text().c_str();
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
						if (!ConvertConstantToDatum(
								c,
								yaap::adapter::postgres::PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Double()),
								-1,
								fd))
							return false;
						d = DatumGetFloat8(fd);
					}
				}
				step.kind = StepKind::CONST_FLOAT64;
				std::memcpy(&step.imm_u64, &d, sizeof(double));
				return EmitStep(step);
			}
			case PhysicalType::STRING:
			{
				const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
				step.kind = StepKind::CONST_BYTES;
				step.const_len = static_cast<uint32_t>(bytes.size());
				step.const_offset = program_.AppendConstBytes(bytes.data(), step.const_len);
				return EmitStep(step);
			}
			case PhysicalType::INT8:
			{
				uint8_t v = 0;
				if (c->val.HasInt64())
				{
					v = static_cast<uint8_t>(c->val.GetInt64());
				}
				else if (lt.id == LogicalTypeId::BPCHAR && lt.IsSingleByteChar())
				{
					const std::string &bytes = c->val.HasRawBytes() ? c->val.GetRawBytes() : c->Text();
					v = bytes.empty() ? static_cast<uint8_t>(' ') : static_cast<uint8_t>(bytes[0]);
				}
				else if (lt.id == LogicalTypeId::BOOLEAN)
				{
					bool b = false;
					if (!TryParseBoolText(c->Text(), b))
						return false;
					v = b ? 1 : 0;
				}
				else
				{
					int64_t parsed = 0;
					if (!TryParseInt64Text(c->Text(), parsed))
						return false;
					v = static_cast<uint8_t>(parsed);
				}
				step.kind = StepKind::CONST_UINT8;
				step.imm_u64 = static_cast<uint64_t>(v);
				return EmitStep(step);
			}
			case PhysicalType::INT16:
			{
				int16_t v = 0;
				if (c->val.HasInt64())
				{
					v = static_cast<int16_t>(c->val.GetInt64());
				}
				else
				{
					int64_t parsed = 0;
					if (!TryParseInt64Text(c->Text(), parsed))
						return false;
					v = static_cast<int16_t>(parsed);
				}
				step.kind = StepKind::CONST_INT16;
				step.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(v));
				return EmitStep(step);
			}
			case PhysicalType::INT32:
			{
				int32_t v = 0;
				if (c->val.HasInt64())
				{
					v = static_cast<int32_t>(c->val.GetInt64());
				}
				else if (lt.id == LogicalTypeId::DATE)
				{
					Datum d = (Datum) 0;
					if (!ConvertConstantToDatum(
							c,
							yaap::adapter::postgres::PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Date()),
							-1,
							d))
						return false;
					v = static_cast<int32_t>(DatumGetDateADT(d));
				}
				else
				{
					int64_t parsed = 0;
					if (!TryParseInt64Text(c->Text(), parsed))
						return false;
					v = static_cast<int32_t>(parsed);
				}
				step.kind = StepKind::CONST_INT32;
				step.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(v));
				return EmitStep(step);
			}
			case PhysicalType::UINT32:
			{
				uint32_t u = 0;
				if (c->val.HasInt64())
				{
					u = static_cast<uint32_t>(c->val.GetInt64());
				}
				else if (!TryParseUInt32Text(c->Text(), u))
				{
					return false;
				}
				step.kind = StepKind::CONST_UINT32;
				step.imm_u64 = static_cast<uint64_t>(u);
				return EmitStep(step);
			}
			case PhysicalType::INT64:
			{
				int64_t v = 0;
				if (c->val.HasInt64())
				{
					v = c->val.GetInt64();
				}
				else if (lt.id == LogicalTypeId::TIMESTAMP ||
						 lt.id == LogicalTypeId::TIMESTAMPTZ ||
						 lt.id == LogicalTypeId::TIME)
				{
					const Oid oid = yaap::adapter::postgres::PgEdgeCodec::PgTypeOidForLogicalType(lt);
					Datum d = (Datum) 0;
					if (!ConvertConstantToDatum(c, oid, -1, d))
						return false;
					if (lt.id == LogicalTypeId::TIME) v = static_cast<int64_t>(DatumGetTimeADT(d));
					else if (lt.id == LogicalTypeId::TIMESTAMPTZ) v = static_cast<int64_t>(DatumGetTimestampTz(d));
					else v = static_cast<int64_t>(DatumGetTimestamp(d));
				}
				else if (!TryParseInt64Text(c->Text(), v))
				{
					return false;
				}
				step.kind = StepKind::CONST_INT64;
				step.imm_u64 = static_cast<uint64_t>(v);
				return EmitStep(step);
			}
			case PhysicalType::INT128:
			{
				NumericWideInt wide{};
				if (c->val.HasInt128())
				{
					wide = c->val.GetInt128();
				}
				else if (c->val.HasInt64())
				{
					/* A DECIMAL constant keeps -Infinity / Infinity / NaN. */
					wide = (lt.id == LogicalTypeId::DECIMAL) ? yaap::core::DecimalWiden(c->val.GetInt64())
															 : yaap::core::WideIntFromInt64(c->val.GetInt64());
				}
				else
				{
					bool dummy_fits = false;
					int64_t dummy_i64 = 0;
					if (!TryParseDecimalWideConstant(c, 0, dummy_fits, dummy_i64, wide))
						return false;
				}
				step.kind = StepKind::CONST_INT128;
				step.const_len = static_cast<uint32_t>(sizeof(NumericWideInt));
				step.const_offset = program_.AppendConstBytes(&wide, sizeof(NumericWideInt));
				return EmitStep(step);
			}
			default:
				break;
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
				NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()}, LogicalType::Boolean());
			const uint16_t bidx = AddFuncBindingChecked(bf);
			if (!ok_)
				return false;
			out = MakeStepOperand(dst_slot, LogicalType::Boolean());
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
				kid, fname, {LogicalType::Boolean(), LogicalType::Boolean()}, LogicalType::Boolean());
			const uint16_t bidx = AddFuncBindingChecked(bf);
			if (!ok_)
				return false;
			StepOperand combined = MakeStepOperand(dst_slot, LogicalType::Boolean());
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

	bool CompileCase(const BoundCaseExpression *cs, StepOperand &out)
	{
		LogicalType out_lt = cs->return_type;
		if (!out_lt.IsValid() && !InferOptimizerExprType(cs, input_outputs_, cols_, schema_, out_lt))
			return false;
		if (out_lt.id == LogicalTypeId::BPCHAR && out_lt.IsSingleByteChar())
			out_lt.flags &= ~yaap::core::kFlagBpcharSingleByte;

		const uint8_t case_slot = AllocScratchSlot();
		if (!ok_)
			return false;
		StepOperand case_out = MakeStepOperand(case_slot, out_lt);

		SerializedExprStep begin_step{};
		begin_step.kind = StepKind::MASK_CASE_BEGIN;
		begin_step.out = case_out;
		if (!EmitStep(begin_step))
			return false;

		std::vector<size_t> branch_commits;
		for (const auto &chk : cs->case_checks)
		{
			StepOperand cond_op{};
			if (!CompileNode(chk.when_expr.get(), cond_op) || !ok_)
				return false;

			const size_t then_idx = program_.steps.size();
			SerializedExprStep then_step{};
			then_step.kind = StepKind::MASK_CASE_THEN;
			std::vector<StepOperand> cond_args{cond_op};
			if (!EmitStep(then_step, &cond_args))
				return false;
			ReleaseScratchOperand(cond_op);

			StepOperand val_op{};
			if (!CompileNode(chk.then_expr.get(), val_op) || !ok_)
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

			program_.steps[then_idx].imm_u64 = static_cast<uint64_t>(commit_idx - then_idx);
			branch_commits.push_back(commit_idx);
		}
		if (cs->else_expr != nullptr)
		{
			StepOperand else_op{};
			if (!CompileNode(cs->else_expr.get(), else_op) || !ok_)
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

		const size_t end_idx = program_.steps.size();
		SerializedExprStep end_step{};
		end_step.kind = StepKind::MASK_CASE_END;
		end_step.out = case_out;
		if (!EmitStep(end_step))
			return false;

		for (size_t ci : branch_commits)
			program_.steps[ci].imm_u64 = static_cast<uint64_t>(end_idx - ci - 1);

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
		StepOperand coal_out = MakeStepOperand(coal_slot, out_lt);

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
			program_.steps[ci].imm_u64 = static_cast<uint64_t>(end_idx - ci - 1);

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
				{child_ops[0].type},
				LogicalType::Boolean());
			return true;
		}
		if (fn->function_name == "prefix_slice" && child_ops.size() == 2)
		{
			if (child_ops[0].type.id == LogicalTypeId::BPCHAR &&
				child_ops[0].BankType() == PhysicalType::INT8)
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
				{LogicalType::Varchar(), LogicalType::Integer()},
				LogicalType::Varchar());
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

	bool EmitScalarCall(const BoundFunction &bf,
						std::vector<StepOperand> &child_ops,
						LogicalType ret_lt,
						StepOperand &out)
	{
		BoundFunction effective_bf = bf;
		if (effective_bf.provider == FunctionProviderKind::NATIVE)
		{
			if (effective_bf.native_kernel_id == NativeKernelId::kCmpU8 && child_ops.size() == 2)
			{
				const bool has_string_bank_bpchar =
					(child_ops[0].type.id == LogicalTypeId::BPCHAR &&
					 child_ops[0].BankType() == PhysicalType::STRING) ||
					(child_ops[1].type.id == LogicalTypeId::BPCHAR &&
					 child_ops[1].BankType() == PhysicalType::STRING);
				if (has_string_bank_bpchar)
				{
					const CmpKind ck = (effective_bf.bind_data.AsCmpKind() == CmpKind::NE)
						? CmpKind::NE : CmpKind::EQ;
					effective_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
						NativeKernelId::kCmpStrEqNe,
						(ck == CmpKind::NE) ? "<>" : "=",
						{child_ops[0].type, child_ops[1].type},
						ret_lt,
						yaap::core::KernelBindData::Cmp(ck));
				}
			}
			const bool allow_single_byte_int8 =
				(effective_bf.native_kernel_id == NativeKernelId::kIsNull ||
				 effective_bf.native_kernel_id == NativeKernelId::kIsNotNull ||
				 effective_bf.native_kernel_id == NativeKernelId::kCmpU8);
			if (!allow_single_byte_int8)
			{
				for (size_t i = 0; i < child_ops.size(); ++i)
				{
					if (child_ops[i].type.id == LogicalTypeId::BPCHAR &&
						child_ops[i].BankType() == PhysicalType::INT8)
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
		const uint16_t bidx = AddFuncBindingChecked(effective_bf);
		if (!ok_)
			return false;
		out = MakeStepOperand(dst_slot, ret_lt);
		SerializedExprStep step{};
		step.kind = StepKind::CALL_SCALAR;
		step.func_binding_idx = bidx;
		step.out = out;
		step.bind_data = effective_bf.bind_data;
		if (!EmitStep(step, &child_ops))
			return false;
		for (const auto &cop : child_ops)
			ReleaseScratchOperand(cop);
		return true;
	}

	bool CompileCast(const BoundCastExpression *cast, StepOperand &out)
	{
		if (cast == nullptr || cast->child == nullptr)
			return false;
		StepOperand child_op{};
		if (!CompileNode(cast->child.get(), child_op) || !ok_)
			return false;

		LogicalType ret_lt = cast->return_type;
		if (!ret_lt.IsValid() && !InferOptimizerExprType(cast, input_outputs_, cols_, schema_, ret_lt))
			return false;

		if (cast->bound_fn.IsValid())
		{
			std::vector<StepOperand> child_ops{child_op};
			return EmitScalarCall(cast->bound_fn, child_ops, ret_lt, out);
		}
		if (ret_lt.id == LogicalTypeId::BPCHAR && ret_lt.IsSingleByteChar() &&
			child_op.BankType() == PhysicalType::STRING)
			ret_lt.flags &= ~yaap::core::kFlagBpcharSingleByte;
		out = CoerceOperandToTarget(child_op, ret_lt);
		return ok_;
	}

	bool CompileFunction(const BoundFunctionExpression *fn, StepOperand &out)
	{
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

		return EmitScalarCall(bf, child_ops, ret_lt, out);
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
			case ExpressionType::BOUND_CASE:
				return CompileCase(static_cast<const BoundCaseExpression *>(expr), out);
			case ExpressionType::BOUND_CAST:
				return CompileCast(static_cast<const BoundCastExpression *>(expr), out);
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
		if (col.storage_phys == PhysicalType::STRING && lt.IsSingleByteChar())
			lt.flags &= ~yaap::core::kFlagBpcharSingleByte;
		return lt;
	}
	return yaap::adapter::postgres::PgEdgeCodec::TryBindLogicalTypeFallback(
		col.type_oid,
		col.typmod,
		col.storage_phys,
		pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(col),
		pg_yaap::pipeline::ColumnSchemaIsDecimal(col));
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
		if (src->storage_phys == PhysicalType::STRING && out_type.IsSingleByteChar())
			out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
		return out_type.IsValid();
	}

	if (expr->return_type.IsValid())
	{
		out_type = expr->return_type;
		if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
		{
			if (expr->type == ExpressionType::BOUND_CASE)
				out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
			else if (expr->type == ExpressionType::BOUND_CAST &&
					 static_cast<const BoundCastExpression *>(expr)->bound_fn.IsNative())
				out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
			else if (expr->type == ExpressionType::BOUND_FUNCTION)
			{
				const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
				if (fn->function_name == "coalesce" || fn->bound_fn.IsNative())
					out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
			}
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

	if (expr->type == ExpressionType::BOUND_CASE)
	{
		const auto *cs = static_cast<const BoundCaseExpression *>(expr);
		for (const auto &chk : cs->case_checks)
		{
			if (InferOptimizerExprType(chk.then_expr.get(), input_outputs, cols, schema, out_type))
			{
				if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
					out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
				return true;
			}
		}
		if (cs->else_expr != nullptr &&
			InferOptimizerExprType(cs->else_expr.get(), input_outputs, cols, schema, out_type))
		{
			if (out_type.id == LogicalTypeId::BPCHAR && out_type.IsSingleByteChar())
				out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
			return true;
		}
		return false;
	}

	if (expr->type == ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const BoundCastExpression *>(expr);
		return cast->child != nullptr &&
			   InferOptimizerExprType(cast->child.get(), input_outputs, cols, schema, out_type);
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
					 bool force_new_output_slot)
{
	ExprCompiler compiler(program, next_output_slot, input_outputs, cols, schema, cache);
	return compiler.CompileRoot(expr, force_new_output_slot, out, false);
}

static void
CollectFlattenedAndConjuncts(const Expression *expr, std::vector<const Expression *> &out)
{
	if (expr == nullptr)
		return;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind == yaap::ConjunctionKind::AND)
		{
			for (const auto &child : conj->children)
				CollectFlattenedAndConjuncts(child.get(), out);
			return;
		}
	}
	out.push_back(expr);
}

bool
CompileOptimizerFilterProgram(const std::vector<Expression *> &filters,
							  const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
							  const std::vector<ColumnRef> &cols,
							  const std::vector<ColumnSchema> &schema,
							  ExprProgram &out_program)
{
	out_program = ExprProgram{};
	std::vector<const Expression *> conjuncts;
	for (const Expression *expr : filters)
	{
		if (expr == nullptr)
			return false;
		CollectFlattenedAndConjuncts(expr, conjuncts);
	}
	if (conjuncts.empty())
		return true;

	uint8_t next_output_slot = 0;
	ExprCompiler compiler(out_program, next_output_slot, input_outputs, cols, schema, nullptr);
	for (const Expression *conjunct : conjuncts)
	{
		ExprCompileResult res{};
		if (!compiler.CompileRoot(conjunct, false, res, true))
		{
			out_program = ExprProgram{};
			return false;
		}
		const PhysicalType phys = yaap::core::CanonicalBankType(res.phys);
		if (phys != PhysicalType::INT8 &&
			phys != PhysicalType::INT16 &&
			phys != PhysicalType::INT32 &&
			phys != PhysicalType::UINT32 &&
			phys != PhysicalType::INT64)
		{
			out_program = ExprProgram{};
			return false;
		}
	}
	return true;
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
						   PhysicalType &out_input_phys,
						   PhysicalType &out_output_phys,
						   bool &out_input_is_string,
						   uint16_t &out_state_width,
						   uint16_t &out_state_align,
						   uint64_t &out_agg_hash)
{
	if (agg == nullptr)
		return false;

	out_desc = AggFuncDesc{InvalidOid, InvalidOid, InvalidOid, 0, 0};
	out_numeric_scale = 0;
	out_type = agg->return_type;
	out_input_phys = PhysicalType::INT64;
	out_output_phys = PhysicalType::INT64;
	out_input_is_string = false;
	out_state_width = 0;
	out_state_align = 8;
	out_agg_hash = agg->bound_agg.agg_hash;

	if (agg->bound_agg.IsCountStar() ||
		(agg->children.empty() && agg->bound_agg.IsCount()))
	{
		out_kind = TdcAggKind::COUNT_STAR;
		out_type = LogicalType::Bigint();
		return true;
	}
	if (agg->children.size() != 1 || agg->children[0] == nullptr)
		return false;

	const Expression *arg = agg->children[0].get();

	ExprCompileResult compiled{};
	if (!CompileOptimizerExpr(arg,
							  expr_program,
							  next_slot,
							  input_outputs,
							  cols,
							  schema,
							  &materialized_exprs,
							  compiled,
							  false))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: classify aggregate compile failed fn=%s hash=%llu",
				 agg->function_name.c_str(),
				 static_cast<unsigned long long>(agg->bound_agg.agg_hash));
		return false;
	}

	if (arg->type != ExpressionType::BOUND_COLUMN_REF)
	{
		materialized_exprs.push_back(MaterializedOptExpr{
			arg, compiled.type, compiled.phys, compiled.numeric_scale, compiled.slot});
	}

	out_desc.input_col_idx = compiled.slot;
	out_input_phys = compiled.phys;

	if (agg->bound_agg.is_generic_callback)
	{
		if (agg->is_distinct)
			return false;
		const auto *agg_fn = yaap::core::AggregateRegistry::Instance().ResolveByHash(agg->bound_agg.agg_hash);
		if (agg_fn == nullptr || !agg_fn->is_generic_callback || agg_fn->state_size == 0)
			return false;
		if (yaap::core::CanonicalBankType(compiled.phys) != yaap::core::CanonicalBankType(agg_fn->input_phys))
			return false;
		out_kind = TdcAggKind::GENERIC_CALLBACK;
		out_state_width = agg_fn->state_size;
		out_state_align = agg_fn->state_align;
		out_agg_hash = agg_fn->agg_hash;
		out_type = agg->return_type.IsValid() ? agg->return_type : compiled.type;
		out_output_phys = agg_fn->output_phys;
		return true;
	}

	auto is_sum_avg_int_or_dec = [](PhysicalType p) noexcept {
		return p == PhysicalType::INT16 ||
			   p == PhysicalType::INT32 ||
			   p == PhysicalType::UINT32 ||
			   p == PhysicalType::INT64 ||
			   p == PhysicalType::INT128;
	};

	if (agg->bound_agg.IsCount())
	{
		if (agg->is_distinct)
		{
			if (compiled.phys == PhysicalType::FLOAT32 ||
				compiled.phys == PhysicalType::FLOAT64)
				return false;
			out_kind = TdcAggKind::COUNT_DISTINCT_NONNULL;
			out_input_is_string = (compiled.phys == PhysicalType::STRING);
		}
		else
		{
			out_kind = TdcAggKind::COUNT_NONNULL;
			out_input_is_string = (compiled.phys == PhysicalType::STRING);
		}
		out_type = LogicalType::Bigint();
		out_output_phys = PhysicalType::INT64;
		return true;
	}
	if (agg->bound_agg.IsSum())
	{
		if (!is_sum_avg_int_or_dec(compiled.phys))
			return false;
		if (agg->return_type.id == LogicalTypeId::BIGINT &&
			compiled.type.id != LogicalTypeId::DECIMAL &&
			compiled.phys != PhysicalType::INT128)
		{
			out_kind = TdcAggKind::SUM_INT64;
			out_numeric_scale = 0;
			out_type = LogicalType::Bigint();
			out_output_phys = PhysicalType::INT64;
		}
		else
		{
			out_kind = TdcAggKind::SUM_NUMERIC;
			out_numeric_scale = (compiled.type.id == LogicalTypeId::DECIMAL)
				? compiled.type.scale : int16_t{0};
			out_type = LogicalType::Decimal(38, static_cast<int8_t>(out_numeric_scale));
			out_output_phys = PhysicalType::INT128;
		}
		return true;
	}
	if (agg->bound_agg.IsAvg() || agg->bound_agg.IsStddevSamp())
	{
		if (!is_sum_avg_int_or_dec(compiled.phys))
			return false;
		out_kind = agg->bound_agg.IsAvg()
			? TdcAggKind::AVG_NUMERIC
			: TdcAggKind::STDDEV_SAMP;
		out_numeric_scale = static_cast<int16_t>(
			((compiled.type.id == LogicalTypeId::DECIMAL) ? compiled.type.scale : int16_t{0}) +
			kAvgNumericExtraScale);
		out_type = LogicalType::Decimal(38, static_cast<int8_t>(out_numeric_scale));
		out_output_phys = PhysicalType::INT128;
		return true;
	}
	if (agg->bound_agg.IsMin() || agg->bound_agg.IsMax())
	{
		const bool is_min = agg->bound_agg.IsMin();
		if (compiled.type.id == LogicalTypeId::DECIMAL)
		{
			const bool is_wide = (compiled.phys == PhysicalType::INT128 ||
								  compiled.type.precision > 18);
			if (is_wide)
			{
				out_kind = is_min ? TdcAggKind::MIN_INT128 : TdcAggKind::MAX_INT128;
				out_numeric_scale = compiled.type.scale;
				out_type = LogicalType::Decimal(38, compiled.type.scale);
				out_output_phys = PhysicalType::INT128;
			}
			else
			{
				out_kind = is_min ? TdcAggKind::MIN_NUMERIC : TdcAggKind::MAX_NUMERIC;
				out_numeric_scale = compiled.type.scale;
				out_type = LogicalType::Decimal(18, compiled.type.scale);
				out_output_phys = PhysicalType::INT64;
			}
			return true;
		}
		if (compiled.phys == PhysicalType::STRING)
		{
			out_kind = is_min ? TdcAggKind::MIN_STRING : TdcAggKind::MAX_STRING;
			out_input_is_string = true;
			out_type = compiled.type;
			if (out_type.IsSingleByteChar())
				out_type.flags &= ~yaap::core::kFlagBpcharSingleByte;
			out_output_phys = PhysicalType::STRING;
			return true;
		}
		if (compiled.phys == PhysicalType::INT128)
		{
			out_kind = is_min ? TdcAggKind::MIN_INT128 : TdcAggKind::MAX_INT128;
			out_type = compiled.type.IsValid() ? compiled.type : agg->return_type;
			out_output_phys = PhysicalType::INT128;
			return true;
		}
		if (compiled.phys == PhysicalType::INT8 ||
			compiled.phys == PhysicalType::INT16 ||
			compiled.phys == PhysicalType::INT32 ||
			compiled.phys == PhysicalType::UINT32 ||
			compiled.phys == PhysicalType::INT64)
		{
			out_kind = is_min ? TdcAggKind::MIN_INT64 : TdcAggKind::MAX_INT64;
			out_type = compiled.type.IsValid() ? compiled.type : agg->return_type;
			out_output_phys = compiled.phys;
			return true;
		}
		return false;
	}
	return false;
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
				cs.storage_phys = PhysicalType::INT64;
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
				break;
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
				if (i < agg_state.agg_output_phys.size())
					cs.storage_phys = agg_state.agg_output_phys[i];
				break;
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			case TdcAggKind::STDDEV_SAMP:
				cs.storage_phys = PhysicalType::INT128;
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagDecimal;
				cs.typmod = MakeNumericTypmod(38, agg_state.agg_numeric_scales[i]);
				cs.codec.pg_typmod = cs.typmod;
				cs.logical_type = LogicalType::Decimal(38, static_cast<int8_t>(agg_state.agg_numeric_scales[i]));
				cs.codec.scale = static_cast<int8_t>(agg_state.agg_numeric_scales[i]);
				break;
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_NUMERIC:
				cs.storage_phys = PhysicalType::INT64;
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagDecimal;
				cs.typmod = MakeNumericTypmod(18, agg_state.agg_numeric_scales[i]);
				cs.codec.pg_typmod = cs.typmod;
				cs.logical_type = LogicalType::Decimal(18, static_cast<int8_t>(agg_state.agg_numeric_scales[i]));
				cs.codec.scale = static_cast<int8_t>(agg_state.agg_numeric_scales[i]);
				break;
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
				cs.storage_phys = PhysicalType::INT128;
				if (out_lt.id == LogicalTypeId::DECIMAL)
				{
					cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagDecimal;
					cs.typmod = MakeNumericTypmod(38, agg_state.agg_numeric_scales[i]);
					cs.codec.pg_typmod = cs.typmod;
					cs.logical_type = LogicalType::Decimal(38, static_cast<int8_t>(agg_state.agg_numeric_scales[i]));
					cs.codec.scale = static_cast<int8_t>(agg_state.agg_numeric_scales[i]);
				}
				else
				{
					cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
				}
				break;
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
				cs.storage_phys = PhysicalType::STRING;
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
				break;
			case TdcAggKind::GENERIC_CALLBACK:
				if (i < agg_state.agg_output_phys.size())
					cs.storage_phys = agg_state.agg_output_phys[i];
				cs.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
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
	auto same_join_key_storage = [](const ColumnSchema &a, const ColumnSchema &b) noexcept {
		if (a.storage_phys != b.storage_phys ||
			pg_yaap::pipeline::ColumnSchemaIsDecimal(a) != pg_yaap::pipeline::ColumnSchemaIsDecimal(b) ||
			pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(a) !=
				pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(b))
			return false;
		if (pg_yaap::pipeline::ColumnSchemaIsDecimal(a))
			return a.logical_type.scale == b.logical_type.scale;
		return true;
	};
	if (lhs_left && rhs_right &&
		lhs_left_schema != nullptr && rhs_right_schema != nullptr &&
		same_join_key_storage(*lhs_left_schema, *rhs_right_schema))
	{
		left_keys.push_back(lhs_left_ref);
		right_keys.push_back(rhs_right_ref);
		return true;
	}
	if (lhs_right && rhs_left &&
		lhs_right_schema != nullptr && rhs_left_schema != nullptr &&
		same_join_key_storage(*lhs_right_schema, *rhs_left_schema))
	{
		left_keys.push_back(rhs_left_ref);
		right_keys.push_back(lhs_right_ref);
		return true;
	}
	if (pg_yaap_trace_hooks &&
		((lhs_left || lhs_right) && (rhs_left || rhs_right)))
		elog(LOG,
			 "pg_yaap: collect join keys schema mismatch lhs=(%zu,%zu left=%d right=%d) rhs=(%zu,%zu left=%d right=%d) lhs_left_phys=%d lhs_right_phys=%d rhs_left_phys=%d rhs_right_phys=%d",
			 lhs->binding.table_index.index,
			 lhs->binding.column_index.index,
			 lhs_left ? 1 : 0,
			 lhs_right ? 1 : 0,
			 rhs->binding.table_index.index,
			 rhs->binding.column_index.index,
			 rhs_left ? 1 : 0,
			 rhs_right ? 1 : 0,
			 lhs_left_schema != nullptr ? static_cast<int>(lhs_left_schema->storage_phys) : -1,
			 lhs_right_schema != nullptr ? static_cast<int>(lhs_right_schema->storage_phys) : -1,
			 rhs_left_schema != nullptr ? static_cast<int>(rhs_left_schema->storage_phys) : -1,
			 rhs_right_schema != nullptr ? static_cast<int>(rhs_right_schema->storage_phys) : -1);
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
	/* `FETCH FIRST n ROWS WITH TIES`: the ordered output is cut by the sink,
	 * which then extends the window with the peers of the last row. */
	const bool with_ties_output =
		node.limit_with_ties &&
		node.limit_count > 0 &&
		!node.final_sort_keys.empty();
	if (node.limit_with_ties && !with_ties_output)
		return nullptr;
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: output contract limit_count=%llu offset=%llu with_ties=%d sort_keys=%zu",
			 (unsigned long long) node.limit_count, (unsigned long long) node.limit_offset,
			 with_ties_output ? 1 : 0, node.final_sort_keys.size());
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
	/* WITH TIES may return more rows than the limit (peers are unbounded), so it
	 * keeps the segment-backed output path available. */
	if ((topn_output && node.limit_count <= 4096 && !with_ties_output) ||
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
	{
		output_payload->skip_emit_rows = node.limit_offset;
		output_payload->limit_with_ties = with_ties_output;
	}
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
	output_op->SetLimitWithTies(with_ties_output);
	output_op->AddChild(std::move(node.op));
	return output_op;
}

}  // namespace pg_yaap::optimizer_translator_detail
