#include "expression/expression.hpp"
#include "functions/function_registry.hpp"

#include <functional>
#include <sstream>

namespace yaap {

namespace {

inline core::LogicalType
PromoteIntTypes(core::LogicalType a, core::LogicalType b) noexcept
{
	if (a.id == core::LogicalTypeId::INVALID) return b;
	if (b.id == core::LogicalTypeId::INVALID) return a;
	if (a.id == b.id) return a;
	if ((a.id == core::LogicalTypeId::BIGINT || b.id == core::LogicalTypeId::BIGINT) &&
		a.IsSignedIntegral() && b.IsSignedIntegral())
		return core::LogicalType::Bigint();
	if ((a.id == core::LogicalTypeId::DECIMAL || b.id == core::LogicalTypeId::DECIMAL))
		return a.id == core::LogicalTypeId::DECIMAL ? a : b;
	if (a.id == core::LogicalTypeId::DOUBLE || b.id == core::LogicalTypeId::DOUBLE)
		return core::LogicalType::Double();
	return a;
}

inline std::unique_ptr<Expression>
WrapCastIfNeeded(std::unique_ptr<Expression> expr, core::LogicalType target_type)
{
	if (!expr || !target_type.IsValid() || !expr->return_type.IsValid() ||
		expr->return_type.id == target_type.id)
		return expr;

	core::NativeKernelId kid = core::NativeKernelId::kNone;
	if (expr->return_type.IsIntegral() && target_type.IsIntegral())
		kid = core::NativeKernelId::kCastIntToInt;
	else if (expr->return_type.IsIntegral() && target_type.id == core::LogicalTypeId::DECIMAL)
		kid = core::NativeKernelId::kCastIntToDec;
	else if (expr->return_type.IsIntegral() && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastIntToFloat;
	else if (expr->return_type.id == core::LogicalTypeId::DECIMAL && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastDecToFloat;
	else if (expr->return_type.IsFloatingPoint() && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastFloatToFloat;

	if (kid == core::NativeKernelId::kNone)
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

std::unique_ptr<BoundFunctionExpression>
MakeBoundComparison(const std::string &op_symbol,
					std::unique_ptr<Expression> lhs,
					std::unique_ptr<Expression> rhs)
{
	auto fn = std::make_unique<BoundFunctionExpression>(op_symbol);
	fn->return_type = core::LogicalType::Boolean();

	core::CmpKind kind = core::CmpKind::EQ;
	if (SymbolToCmpKind(op_symbol, kind) && lhs && rhs &&
		lhs->return_type.IsValid() && rhs->return_type.IsValid())
	{
		core::LogicalType common = PromoteIntTypes(lhs->return_type, rhs->return_type);
		if (common.id == core::LogicalTypeId::TINYINT ||
			common.id == core::LogicalTypeId::SMALLINT ||
			common.id == core::LogicalTypeId::INTEGER ||
			common.id == core::LogicalTypeId::BOOLEAN ||
			common.id == core::LogicalTypeId::DATE)
		{
			core::NativeKernelId kid = core::NativeKernelId::kCmpI32;
			if (lhs->return_type.id != rhs->return_type.id &&
				(lhs->return_type.id == core::LogicalTypeId::BIGINT ||
				 rhs->return_type.id == core::LogicalTypeId::BIGINT))
			{
				common = core::LogicalType::Bigint();
				lhs = WrapCastIfNeeded(std::move(lhs), common);
				rhs = WrapCastIfNeeded(std::move(rhs), common);
				kid = core::NativeKernelId::kCmpI64;
			}
			fn->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				kid, op_symbol, {common.id, common.id}, core::LogicalTypeId::BOOLEAN,
				static_cast<uint64_t>(kind));
		}
		else if (common.id == core::LogicalTypeId::BIGINT ||
				 common.id == core::LogicalTypeId::TIMESTAMP ||
				 common.id == core::LogicalTypeId::TIMESTAMPTZ ||
				 common.id == core::LogicalTypeId::TIME)
		{
			lhs = WrapCastIfNeeded(std::move(lhs), common);
			rhs = WrapCastIfNeeded(std::move(rhs), common);
			fn->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				core::NativeKernelId::kCmpI64, op_symbol, {common.id, common.id},
				core::LogicalTypeId::BOOLEAN, static_cast<uint64_t>(kind));
		}
		else if (common.id == core::LogicalTypeId::UINTEGER)
		{
			fn->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				core::NativeKernelId::kCmpU32, op_symbol, {common.id, common.id},
				core::LogicalTypeId::BOOLEAN, static_cast<uint64_t>(kind));
		}
		else if (common.id == core::LogicalTypeId::DECIMAL)
		{
			lhs = WrapCastIfNeeded(std::move(lhs), common);
			rhs = WrapCastIfNeeded(std::move(rhs), common);
			fn->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				core::NativeKernelId::kCmpDec, op_symbol, {common.id, common.id},
				core::LogicalTypeId::BOOLEAN, static_cast<uint64_t>(kind));
		}
		else if (common.IsFloatingPoint())
		{
			lhs = WrapCastIfNeeded(std::move(lhs), common);
			rhs = WrapCastIfNeeded(std::move(rhs), common);
			fn->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				core::NativeKernelId::kCmpF64, op_symbol, {common.id, common.id},
				core::LogicalTypeId::BOOLEAN, static_cast<uint64_t>(kind));
		}
		else if (common.IsStringLike())
		{
			const bool eq_ne = (kind == core::CmpKind::EQ || kind == core::CmpKind::NE ||
								kind == core::CmpKind::IS_DISTINCT || kind == core::CmpKind::IS_NOT_DISTINCT);
			fn->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				eq_ne ? core::NativeKernelId::kCmpStrEqNe : core::NativeKernelId::kCmpStrOrder,
				op_symbol, {common.id, common.id}, core::LogicalTypeId::BOOLEAN,
				static_cast<uint64_t>(kind));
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
		core::LogicalType common = PromoteIntTypes(lhs->return_type, rhs->return_type);
		lhs = WrapCastIfNeeded(std::move(lhs), common);
		rhs = WrapCastIfNeeded(std::move(rhs), common);
		fn->return_type = common;

		core::NativeKernelId kid = core::NativeKernelId::kNone;
		if (common.id == core::LogicalTypeId::INTEGER)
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
		else if (common.id == core::LogicalTypeId::DECIMAL)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddDec;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubDec;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulDec;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivDec;
			else if (op_symbol == "%") kid = core::NativeKernelId::kModDec;
		}
		else if (common.IsFloatingPoint())
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddF64;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubF64;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulF64;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivF64;
		}
		if (kid != core::NativeKernelId::kNone)
		{
			fn->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				kid, op_symbol, {common.id, common.id}, common.id);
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
