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
 * Host-neutral description of an input slot exposed to `ExprCompiler`.
 * Primary bindings match named operator outputs; fallback bindings match raw
 * relation column bindings when primary bindings are absent or unmatched.
 */
struct ExprInputColumn {
	yaap::ColumnBinding primary_binding{};
	yaap::ColumnBinding fallback_binding{};
	bool                has_primary = false;
	bool                has_fallback = false;
	uint16_t            chunk_slot = 0;
	PhysicalType        storage_phys = PhysicalType::INVALID;
	LogicalType         type = LogicalType::Invalid();
};

/* Cached expression output already materialized in a chunk slot. */
struct MaterializedExprSlot {
	const yaap::Expression *expr = nullptr;
	LogicalType             type = LogicalType::Invalid();
	PhysicalType            phys = PhysicalType::INT64;
	int8_t                  scale = 0;
	uint16_t                slot = 0;
};

/* Output metadata produced by `CompileExpr`. */
struct ExprCompileResult {
	uint16_t     slot = 0;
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

/* Optional resolver for runtime-only leaf expressions (e.g., BOUND_SQL_VALUE / BOUND_PARAM). */
using RuntimeValueResolver = std::function<bool(const yaap::Expression &, Value &)>;

/* Optional compile-time binder that maps BOUND_PARAM / BOUND_SQL_VALUE to a RuntimeParamTable slot. */
using RuntimeParamBinder = std::function<bool(const yaap::Expression &, uint32_t &out_slot_idx, LogicalType &out_type)>;

/* Compile `expr` into `program`, allocating output slots starting from `next_output_slot`. */
bool CompileExpr(const yaap::Expression *expr,
				 ExprProgram &program,
				 uint16_t &next_output_slot,
				 const std::vector<ExprInputColumn> &inputs,
				 const std::vector<MaterializedExprSlot> *cache,
				 ExprCompileResult &out,
				 bool force_new_output_slot = false,
				 const RuntimeValueResolver *runtime_resolver = nullptr,
				 const RuntimeParamBinder *runtime_param_binder = nullptr);

/* Compile filter predicates in `filters` (including `kInConstSet` runs) into `out_program`. */
bool CompileFilterProgram(const std::vector<yaap::Expression *> &filters,
						  const std::vector<ExprInputColumn> &inputs,
						  ExprProgram &out_program,
						  const RuntimeValueResolver *runtime_resolver = nullptr,
						  const RuntimeParamBinder *runtime_param_binder = nullptr);

}  // namespace yaap::core
