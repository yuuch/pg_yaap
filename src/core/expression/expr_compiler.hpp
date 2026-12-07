#pragma once

#include "expression/expr_executor.hpp"
#include "expression/expression.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace yaap::core {

inline constexpr int8_t kProjectionDivisionScale = 16;
inline constexpr int8_t kProjectionConstDivisionScale = 6;

/*
 * Check whether `function_name` names a PostgreSQL cast helper that may act
 * as a no-op / transparent cast when its source and destination types match
 * the criteria checked by `IsTransparentCastSpec`.
 */
inline bool
IsTransparentCastFunctionName(const std::string &function_name)
{
	return function_name == "text" ||
		   function_name == "varchar" ||
		   function_name == "bpchar" ||
		   function_name == "char" ||
		   function_name == "int8" ||
		   function_name == "int4" ||
		   function_name == "int2" ||
		   function_name == "numeric" ||
		   function_name == "float8" ||
		   function_name == "float4";
}

/* Determine whether casting `child_expr` to `expr->return_type` preserves value semantics transparently. */
inline bool
IsTransparentCastSpec(const yaap::Expression *expr,
					  const yaap::Expression *child_expr,
					  NativeKernelId kid,
					  bool allow_name_passthrough)
{
	if (expr == nullptr || child_expr == nullptr)
		return false;
	const auto &src = child_expr->return_type;
	const auto &dst = expr->return_type;
	/* PG "char" (TINYINT) casts (i4tochar, chartoi4, text_char, char_text)
	 * change signedness or octal-escape representation and are never transparent
	 * across different LogicalTypeIds. */
	if ((src.id == LogicalTypeId::TINYINT ||
		 dst.id == LogicalTypeId::TINYINT) &&
		src.id != dst.id)
		return false;
	if (allow_name_passthrough)
		return true;
	switch (kid)
	{
		case NativeKernelId::kCastReinterpret:
		case NativeKernelId::kCastBpcharTrim:
		case NativeKernelId::kChar1ByteToStr:
		case NativeKernelId::kCastIntToDec:
		case NativeKernelId::kCastDecToDec:
		case NativeKernelId::kCastIntToFloat:
		case NativeKernelId::kCastFloatToFloat:
		case NativeKernelId::kCastDecToFloat:
			return true;
		case NativeKernelId::kCastIntToInt:
		{
			if (src.id == LogicalTypeId::BOOLEAN ||
				dst.id == LogicalTypeId::BOOLEAN)
				return false;
			const uint16_t sw = PhysicalTypeByteWidth(src.physical_type);
			const uint16_t dw = PhysicalTypeByteWidth(dst.physical_type);
			return src.id == dst.id ||
				   (src.IsSignedIntegral() && dst.IsSignedIntegral() && dw >= sw) ||
				   (src.id == LogicalTypeId::UINTEGER && dst.IsSignedIntegral() && dw > 4);
		}
		default:
			return false;
	}
}

/* Return true if `func` is a single-argument transparent cast function node. */
inline bool
IsTransparentCastExprNode(const yaap::BoundFunctionExpression *func)
{
	if (func == nullptr || func->children.size() != 1 || func->children[0] == nullptr)
		return false;
	const bool by_name = IsTransparentCastFunctionName(func->function_name);
	if (!by_name && func->function_name != "cast")
		return false;
	return IsTransparentCastSpec(func, func->children[0].get(), func->bound_fn.native_kernel_id, by_name);
}

/* Return true if `cast` is a transparent BOUND_CAST expression node. */
inline bool
IsTransparentCastExprNode(const yaap::BoundCastExpression *cast)
{
	if (cast == nullptr || cast->child == nullptr)
		return false;
	if (!cast->bound_fn.IsValid())
	{
		const auto &src = cast->child->return_type;
		const auto &dst = cast->return_type;
		return src.IsValid() && dst.IsValid() && src.id == dst.id;
	}
	return IsTransparentCastSpec(cast, cast->child.get(), cast->bound_fn.native_kernel_id, false);
}

/* Strip leading transparent casts around an expression and return the inner expression. */
inline const yaap::Expression *
UnwrapTransparentCastExpr(const yaap::Expression *expr)
{
	while (expr != nullptr)
	{
		if (expr->type == yaap::ExpressionType::BOUND_CAST)
		{
			const auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
			if (!IsTransparentCastExprNode(cast))
				return expr;
			expr = cast->child.get();
			continue;
		}
		const auto *func = dynamic_cast<const yaap::BoundFunctionExpression *>(expr);
		if (!IsTransparentCastExprNode(func))
			return expr;
		expr = func->children[0].get();
	}
	return nullptr;
}

/* Return the underlying BoundColumnRefExpression if `expr` unwraps to a column ref, else nullptr. */
inline const yaap::BoundColumnRefExpression *
UnwrapTransparentCastColumn(const yaap::Expression *expr)
{
	return dynamic_cast<const yaap::BoundColumnRefExpression *>(UnwrapTransparentCastExpr(expr));
}

/*
 * Host-neutral description of an input slot exposed to `ExprCompiler`.
 * Primary bindings match named operator outputs; fallback bindings match raw
 * relation column bindings when primary bindings are absent or unmatched.
 */
struct ExprInputColumn {
	yaap::ColumnBinding primary_binding{};
	yaap::ColumnBinding fallback_binding{};
	bool                has_primary = false;
	bool                has_fallback = false;
	uint8_t             chunk_slot = 0;
	PhysicalType        storage_phys = PhysicalType::INVALID;
	LogicalType         type = LogicalType::Invalid();
};

/* Cached expression output already materialized in a chunk slot. */
struct MaterializedExprSlot {
	const yaap::Expression *expr = nullptr;
	LogicalType             type = LogicalType::Invalid();
	PhysicalType            phys = PhysicalType::INT64;
	int8_t                  scale = 0;
	uint8_t                 slot = 0;
};

/* Output metadata produced by `CompileExpr`. */
struct ExprCompileResult {
	uint8_t      slot = 0;
	PhysicalType phys = PhysicalType::INT64;
	LogicalType  type = LogicalType::Invalid();
	int8_t       numeric_scale = 0;
};

/* Normalize a constant expression's LogicalType for bytecode emission. */
LogicalType NormalizeConstantType(const yaap::BoundConstantExpression *c) noexcept;

/* Infer the result LogicalType of `expr` against `inputs`. */
bool InferExprType(const yaap::Expression *expr,
				   const std::vector<ExprInputColumn> &inputs,
				   LogicalType &out_type);

/* Optional thread-local resolver for runtime-only leaf expressions (e.g., BOUND_SQL_VALUE / BOUND_PARAM). */
using RuntimeValueResolver = std::function<bool(const yaap::Expression &, Value &)>;

class ScopedRuntimeValueResolver {
public:
	explicit ScopedRuntimeValueResolver(RuntimeValueResolver resolver) noexcept;
	~ScopedRuntimeValueResolver() noexcept;
	ScopedRuntimeValueResolver(const ScopedRuntimeValueResolver &) = delete;
	ScopedRuntimeValueResolver &operator=(const ScopedRuntimeValueResolver &) = delete;

private:
	RuntimeValueResolver prev_;
};

/* Invoke the active thread-local RuntimeValueResolver (if any) to materialize `expr`. */
bool TryResolveRuntimeValue(const yaap::Expression &expr, Value &out_val);

/* Compile `expr` into `program`, allocating output slots starting from `next_output_slot`. */
bool CompileExpr(const yaap::Expression *expr,
				 ExprProgram &program,
				 uint8_t &next_output_slot,
				 const std::vector<ExprInputColumn> &inputs,
				 const std::vector<MaterializedExprSlot> *cache,
				 ExprCompileResult &out,
				 bool force_new_output_slot = false);

/* Compile filter predicates in `filters` (including `kInConstSet` runs) into `out_program`. */
bool CompileFilterProgram(const std::vector<yaap::Expression *> &filters,
						  const std::vector<ExprInputColumn> &inputs,
						  ExprProgram &out_program);

}  // namespace yaap::core
