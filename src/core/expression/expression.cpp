#include "expression/expression.hpp"
#include "functions/function_registry.hpp"

#include <algorithm>
#include <functional>
#include <sstream>

namespace yaap {

namespace {

inline core::LogicalType
PromoteIntTypes(core::LogicalType a, core::LogicalType b) noexcept
{
	if (a.id == core::LogicalTypeId::INVALID || a.id == core::LogicalTypeId::UNTYPED_NULL) return b;
	if (b.id == core::LogicalTypeId::INVALID || b.id == core::LogicalTypeId::UNTYPED_NULL) return a;
	if (a.id == b.id) return a;
	if ((a.id == core::LogicalTypeId::BIGINT || b.id == core::LogicalTypeId::BIGINT) &&
		a.IsSignedIntegral() && b.IsSignedIntegral())
		return core::LogicalType::Bigint();
	if ((a.id == core::LogicalTypeId::INTEGER || b.id == core::LogicalTypeId::INTEGER) &&
		a.IsSignedIntegral() && b.IsSignedIntegral())
		return core::LogicalType::Integer();
	if ((a.id == core::LogicalTypeId::SMALLINT || b.id == core::LogicalTypeId::SMALLINT) &&
		a.IsSignedIntegral() && b.IsSignedIntegral())
		return core::LogicalType::Smallint();
	if (a.id == core::LogicalTypeId::DECIMAL || b.id == core::LogicalTypeId::DECIMAL)
		return a.id == core::LogicalTypeId::DECIMAL ? a : b;
	if (a.id == core::LogicalTypeId::DOUBLE || b.id == core::LogicalTypeId::DOUBLE)
		return core::LogicalType::Double();
	if (a.id == core::LogicalTypeId::REAL || b.id == core::LogicalTypeId::REAL)
		return core::LogicalType::Real();
	return a;
}

inline bool
TrySelectImplicitCastKernel(core::LogicalType src_type,
							core::LogicalType target_type,
							core::NativeKernelId &out_kid) noexcept
{
	if (!target_type.IsValid() || !src_type.IsValid() || src_type.id == target_type.id)
		return false;

	core::NativeKernelId kid = core::NativeKernelId::kNone;
	if (src_type.IsIntegral() && target_type.IsIntegral())
		kid = core::NativeKernelId::kCastIntToInt;
	else if (src_type.IsIntegral() && target_type.id == core::LogicalTypeId::DECIMAL)
		kid = core::NativeKernelId::kCastIntToDec;
	else if (src_type.IsIntegral() && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastIntToFloat;
	else if (src_type.id == core::LogicalTypeId::DECIMAL && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastDecToFloat;
	else if (src_type.IsFloatingPoint() && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastFloatToFloat;

	if (kid == core::NativeKernelId::kNone)
		return false;
	out_kid = kid;
	return true;
}

inline std::unique_ptr<Expression>
WrapWithCastKernel(std::unique_ptr<Expression> expr,
				   core::NativeKernelId kid,
				   core::LogicalType target_type)
{
	if (!expr || kid == core::NativeKernelId::kNone || !target_type.IsValid())
		return expr;
	const auto &reg = core::FunctionRegistry::Instance();
	auto cast_fn = std::make_unique<BoundFunctionExpression>(
		"cast",
		reg.MakeNativeBoundFunction(kid, "cast", {expr->return_type.id}, target_type.id),
		target_type);
	cast_fn->children.push_back(std::move(expr));
	return cast_fn;
}

inline bool
SymbolToCmpKind(const std::string &sym, core::CmpKind &out) noexcept
{
	if (sym == "=" || sym == "==") { out = core::CmpKind::EQ; return true; }
	if (sym == "<>" || sym == "!=") { out = core::CmpKind::NE; return true; }
	if (sym == "<") { out = core::CmpKind::LT; return true; }
	if (sym == "<=") { out = core::CmpKind::LE; return true; }
	if (sym == ">") { out = core::CmpKind::GT; return true; }
	if (sym == ">=") { out = core::CmpKind::GE; return true; }
	if (sym == "is_distinct") { out = core::CmpKind::IS_DISTINCT; return true; }
	if (sym == "is_not_distinct") { out = core::CmpKind::IS_NOT_DISTINCT; return true; }
	return false;
}

}  // namespace

bool
ExpressionIsUnwrappedConstant(const Expression *expr) noexcept
{
	while (expr != nullptr && expr->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
		if (fn->function_name == "cast" && fn->children.size() == 1 && fn->children[0])
		{
			expr = fn->children[0].get();
			continue;
		}
		break;
	}
	return expr != nullptr && expr->type == ExpressionType::BOUND_CONSTANT;
}

core::LogicalType
ComputeDecimalBinaryResultType(core::NativeKernelId kid,
							   core::LogicalType lhs_type,
							   core::LogicalType rhs_type,
							   bool has_const_operand) noexcept
{
	const int8_t ls = lhs_type.scale;
	const int8_t rs = rhs_type.scale;
	const uint8_t lp = lhs_type.precision;
	const uint8_t rp = rhs_type.precision;
	int8_t out_scale = std::max(ls, rs);
	if (kid == core::NativeKernelId::kMulDec)
	{
		out_scale = static_cast<int8_t>(
			std::min<int>(18, static_cast<int>(ls) + static_cast<int>(rs)));
	}
	else if (kid == core::NativeKernelId::kDivDec)
	{
		const int desired_scale = has_const_operand
			? std::max<int>(6, std::max<int>(ls, rs))
			: 16;
		const int max_scale = 18 + static_cast<int>(ls) - static_cast<int>(rs);
		out_scale = static_cast<int8_t>(std::max(0, std::min(desired_scale, max_scale)));
	}
	const uint8_t out_prec = (out_scale > 6 || lp > 18 || rp > 18) ? 38 : 18;
	return core::LogicalType::Decimal(out_prec, out_scale);
}

bool
TryResolveComparisonBinding(const std::string &op_symbol,
							core::LogicalType lhs_type,
							core::LogicalType rhs_type,
							SynthesizedBinaryBinding &out)
{
	out = SynthesizedBinaryBinding{};
	core::CmpKind kind = core::CmpKind::EQ;
	if (!SymbolToCmpKind(op_symbol, kind) || (!lhs_type.IsValid() && !rhs_type.IsValid()))
		return false;

	core::LogicalType common = PromoteIntTypes(lhs_type, rhs_type);
	if (!common.IsValid())
		return false;

	core::NativeKernelId kid = core::NativeKernelId::kNone;
	if ((lhs_type.IsSingleByteChar() || rhs_type.IsSingleByteChar()) &&
		lhs_type.IsStringLike() && rhs_type.IsStringLike() &&
		!(lhs_type.IsSingleByteChar() && rhs_type.IsSingleByteChar()))
	{
		common = lhs_type.IsSingleByteChar() ? rhs_type : lhs_type;
		if (lhs_type.IsSingleByteChar())
		{
			out.lhs_cast_kernel = core::NativeKernelId::kChar1ByteToStr;
			out.lhs_cast_type = common;
		}
		if (rhs_type.IsSingleByteChar())
		{
			out.rhs_cast_kernel = core::NativeKernelId::kChar1ByteToStr;
			out.rhs_cast_type = common;
		}
		const bool eq_ne = (kind == core::CmpKind::EQ || kind == core::CmpKind::NE ||
							kind == core::CmpKind::IS_DISTINCT || kind == core::CmpKind::IS_NOT_DISTINCT);
		kid = eq_ne ? core::NativeKernelId::kCmpStrEqNe : core::NativeKernelId::kCmpStrOrder;
	}
	else if (common.id == core::LogicalTypeId::BOOLEAN || common.IsSingleByteChar())
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = core::NativeKernelId::kCmpU8;
	}
	else if (common.id == core::LogicalTypeId::SMALLINT)
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = core::NativeKernelId::kCmpI16;
	}
	else if (common.id == core::LogicalTypeId::INTEGER ||
			 common.id == core::LogicalTypeId::DATE)
	{
		if (lhs_type.IsValid() && rhs_type.IsValid() &&
			lhs_type.id != rhs_type.id &&
			(lhs_type.id == core::LogicalTypeId::BIGINT ||
			 rhs_type.id == core::LogicalTypeId::BIGINT))
		{
			common = core::LogicalType::Bigint();
			kid = core::NativeKernelId::kCmpI64;
		}
		else
		{
			kid = core::NativeKernelId::kCmpI32;
		}
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
	}
	else if (common.id == core::LogicalTypeId::BIGINT ||
			 common.id == core::LogicalTypeId::TIMESTAMP ||
			 common.id == core::LogicalTypeId::TIMESTAMPTZ ||
			 common.id == core::LogicalTypeId::TIME)
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = core::NativeKernelId::kCmpI64;
	}
	else if (common.id == core::LogicalTypeId::UINTEGER)
	{
		kid = core::NativeKernelId::kCmpU32;
	}
	else if (common.id == core::LogicalTypeId::DECIMAL)
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = core::NativeKernelId::kCmpDec;
	}
	else if (common.IsFloatingPoint())
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = (common.id == core::LogicalTypeId::REAL)
			? core::NativeKernelId::kCmpF32
			: core::NativeKernelId::kCmpF64;
	}
	else if (common.IsStringLike())
	{
		const bool eq_ne = (kind == core::CmpKind::EQ || kind == core::CmpKind::NE ||
							kind == core::CmpKind::IS_DISTINCT || kind == core::CmpKind::IS_NOT_DISTINCT);
		kid = eq_ne ? core::NativeKernelId::kCmpStrEqNe : core::NativeKernelId::kCmpStrOrder;
	}
	else if (common.id == core::LogicalTypeId::UUID ||
			 common.id == core::LogicalTypeId::VARBINARY ||
			 common.id == core::LogicalTypeId::EXTERNAL)
	{
		const bool eq_ne = (kind == core::CmpKind::EQ || kind == core::CmpKind::NE ||
							kind == core::CmpKind::IS_DISTINCT || kind == core::CmpKind::IS_NOT_DISTINCT);
		if (eq_ne ? !common.SupportsByteHashEq() : !common.SupportsByteOrder())
			return false;
		if (common.id == core::LogicalTypeId::UUID ||
			common.id == core::LogicalTypeId::VARBINARY ||
			core::PhysicalTypeUsesStringBank(common.physical_type))
		{
			kid = eq_ne ? core::NativeKernelId::kCmpBytesEqNe : core::NativeKernelId::kCmpBytesOrder;
		}
		else
		{
			switch (common.StoragePhysicalType())
			{
				case core::PhysicalType::INT8:    kid = core::NativeKernelId::kCmpU8; break;
				case core::PhysicalType::INT16:   kid = core::NativeKernelId::kCmpI16; break;
				case core::PhysicalType::INT32:   kid = core::NativeKernelId::kCmpI32; break;
				case core::PhysicalType::UINT32:  kid = core::NativeKernelId::kCmpU32; break;
				case core::PhysicalType::INT64:   kid = core::NativeKernelId::kCmpI64; break;
				case core::PhysicalType::FLOAT32: kid = core::NativeKernelId::kCmpF32; break;
				case core::PhysicalType::FLOAT64: kid = core::NativeKernelId::kCmpF64; break;
				case core::PhysicalType::STRING:
					kid = eq_ne ? core::NativeKernelId::kCmpBytesEqNe : core::NativeKernelId::kCmpBytesOrder;
					break;
				default:
					break;
			}
		}
	}

	if (kid == core::NativeKernelId::kNone)
		return false;

	out.return_type = core::LogicalType::Boolean();
	out.bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, op_symbol, {common.id, common.id}, core::LogicalTypeId::BOOLEAN,
		static_cast<uint64_t>(kind));
	return true;
}

bool
TryResolveBinaryArithBinding(const std::string &op_symbol,
							 core::LogicalType lhs_type,
							 core::LogicalType rhs_type,
							 bool has_const_operand,
							 SynthesizedBinaryBinding &out)
{
	out = SynthesizedBinaryBinding{};
	if (!lhs_type.IsValid() || !rhs_type.IsValid())
		return false;

	core::LogicalType common = PromoteIntTypes(lhs_type, rhs_type);
	core::NativeKernelId kid = core::NativeKernelId::kNone;

	if (common.id == core::LogicalTypeId::DECIMAL)
	{
		if (op_symbol == "+") kid = core::NativeKernelId::kAddDec;
		else if (op_symbol == "-") kid = core::NativeKernelId::kSubDec;
		else if (op_symbol == "*") kid = core::NativeKernelId::kMulDec;
		else if (op_symbol == "/") kid = core::NativeKernelId::kDivDec;
		else if (op_symbol == "%") kid = core::NativeKernelId::kModDec;
		if (kid == core::NativeKernelId::kNone)
			return false;

		const core::LogicalType int_dec = core::LogicalType::Decimal(18, 0);
		core::LogicalType eff_lhs = lhs_type;
		core::LogicalType eff_rhs = rhs_type;
		if (lhs_type.IsIntegral())
		{
			out.lhs_cast_kernel = core::NativeKernelId::kCastIntToDec;
			out.lhs_cast_type = int_dec;
			eff_lhs = int_dec;
		}
		if (rhs_type.IsIntegral())
		{
			out.rhs_cast_kernel = core::NativeKernelId::kCastIntToDec;
			out.rhs_cast_type = int_dec;
			eff_rhs = int_dec;
		}
		if (eff_lhs.id == core::LogicalTypeId::DECIMAL && eff_rhs.id == core::LogicalTypeId::DECIMAL)
		{
			common = ComputeDecimalBinaryResultType(kid, eff_lhs, eff_rhs, has_const_operand);
		}
	}
	else
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;

		if (common.id == core::LogicalTypeId::SMALLINT)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddI16Checked;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubI16Checked;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulI16Checked;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivI16Checked;
			else if (op_symbol == "%") kid = core::NativeKernelId::kModI16Checked;
		}
		else if (common.id == core::LogicalTypeId::INTEGER)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddI32Checked;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubI32Checked;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulI32Checked;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivI32Checked;
			else if (op_symbol == "%") kid = core::NativeKernelId::kModI32Checked;
		}
		else if (common.id == core::LogicalTypeId::BIGINT)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddI64Checked;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubI64Checked;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulI64Checked;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivI64Checked;
			else if (op_symbol == "%") kid = core::NativeKernelId::kModI64Checked;
		}
		else if (common.id == core::LogicalTypeId::REAL)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddF32;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubF32;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulF32;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivF32;
		}
		else if (common.id == core::LogicalTypeId::DOUBLE)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddF64;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubF64;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulF64;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivF64;
		}
	}

	if (kid == core::NativeKernelId::kNone)
		return false;

	out.return_type = common;
	out.bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, op_symbol, {common.id, common.id}, common.id);
	return true;
}

std::unique_ptr<BoundFunctionExpression>
MakeBoundComparison(const std::string &op_symbol,
					std::unique_ptr<Expression> lhs,
					std::unique_ptr<Expression> rhs)
{
	auto fn = std::make_unique<BoundFunctionExpression>(op_symbol);
	fn->return_type = core::LogicalType::Boolean();

	if (lhs && rhs && (lhs->return_type.IsValid() || rhs->return_type.IsValid()))
	{
		SynthesizedBinaryBinding binding{};
		if (TryResolveComparisonBinding(op_symbol, lhs->return_type, rhs->return_type, binding))
		{
			lhs = WrapWithCastKernel(std::move(lhs), binding.lhs_cast_kernel, binding.lhs_cast_type);
			rhs = WrapWithCastKernel(std::move(rhs), binding.rhs_cast_kernel, binding.rhs_cast_type);
			fn->bound_fn = std::move(binding.bound_fn);
		}
	}

	fn->children.push_back(std::move(lhs));
	fn->children.push_back(std::move(rhs));
	return fn;
}

std::unique_ptr<BoundFunctionExpression>
MakeBoundBinaryArith(const std::string &op_symbol,
					 std::unique_ptr<Expression> lhs,
					 std::unique_ptr<Expression> rhs)
{
	auto fn = std::make_unique<BoundFunctionExpression>(op_symbol);
	if (lhs && rhs && lhs->return_type.IsValid() && rhs->return_type.IsValid())
	{
		const bool has_const =
			ExpressionIsUnwrappedConstant(lhs.get()) ||
			ExpressionIsUnwrappedConstant(rhs.get());
		SynthesizedBinaryBinding binding{};
		if (TryResolveBinaryArithBinding(
				op_symbol, lhs->return_type, rhs->return_type, has_const, binding))
		{
			lhs = WrapWithCastKernel(std::move(lhs), binding.lhs_cast_kernel, binding.lhs_cast_type);
			rhs = WrapWithCastKernel(std::move(rhs), binding.rhs_cast_kernel, binding.rhs_cast_type);
			fn->return_type = binding.return_type;
			fn->bound_fn = std::move(binding.bound_fn);
		}
	}
	fn->children.push_back(std::move(lhs));
	fn->children.push_back(std::move(rhs));
	return fn;
}

std::string
BoundFunctionFingerprint(const BoundFunctionExpression &fn)
{
	std::ostringstream ss;
	ss << fn.function_name
	   << ":k=" << static_cast<unsigned>(fn.bound_fn.native_kernel_id)
	   << ":p=" << fn.bound_fn.op_param
	   << ":r=" << fn.return_type.ToString();
	if (!fn.bound_fn.host_payload.empty())
	{
		uint64_t h = 14695981039346656037ULL;
		for (uint8_t b : fn.bound_fn.host_payload)
		{
			h ^= b;
			h *= 1099511628211ULL;
		}
		ss << ":hp=" << h;
	}
	return ss.str();
}

}  // namespace yaap
