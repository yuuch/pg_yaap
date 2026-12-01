#pragma once

#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "expression/expression.hpp"
#include "functions/function_signature.hpp"
#include "optimizer/logical_operator.hpp"
#include "types/external_type.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace yaap::adapter::postgres {

struct PgFuncBindingPayload {
	uint32_t func_oid = 0;
	uint32_t input_collid = 0;
	PgColumnCodecSpec return_codec{};
	uint8_t return_bank = 0; /* yaap::core::BatchVectorBank */
	uint8_t fn_strict = 1;
	uint8_t provolatile = 0;
	uint8_t n_args = 0;
	PgColumnCodecSpec arg_codecs[yaap::core::kSigMaxInlineArgs]{};
	uint8_t arg_banks[yaap::core::kSigMaxInlineArgs]{};
};

static_assert(std::is_trivially_copyable_v<PgFuncBindingPayload>);

class FunctionBinder {
public:
	static std::unique_ptr<yaap::Expression> MakeExplicitCast(
		std::unique_ptr<yaap::Expression> child,
		const yaap::core::LogicalType &target_type);

	static std::unique_ptr<yaap::Expression> BindFuncExpr(
		uint32_t func_oid,
		uint32_t result_type_oid,
		int32_t result_typmod,
		uint32_t result_collid,
		uint32_t input_collid,
		std::vector<std::unique_ptr<yaap::Expression>> children,
		yaap::core::TypeRegistry &reg);

	static std::unique_ptr<yaap::Expression> BindOpExpr(
		const char *op_name_fallback,
		uint32_t func_oid,
		uint32_t result_type_oid,
		int32_t result_typmod,
		uint32_t result_collid,
		uint32_t input_collid,
		std::vector<std::unique_ptr<yaap::Expression>> children,
		yaap::core::TypeRegistry &reg);

	static std::unique_ptr<yaap::Expression> BindCoerceViaIO(
		std::unique_ptr<yaap::Expression> child,
		uint32_t src_type_oid,
		int32_t src_typmod,
		uint32_t src_collid,
		uint32_t dst_type_oid,
		int32_t dst_typmod,
		uint32_t dst_collid,
		yaap::core::TypeRegistry &reg);

	static yaap::core::BoundFunction MakeHostScalarBinding(
		const std::string &func_name,
		uint32_t func_oid,
		uint32_t input_collid,
		uint32_t result_type_oid,
		int32_t result_typmod,
		uint32_t result_collid,
		const std::vector<yaap::core::LogicalType> &arg_types,
		yaap::core::TypeRegistry &reg,
		bool force_cstring_return = false);

	static yaap::AggregateKind ClassifyAggregate(
		const std::string &agg_name,
		bool is_star) noexcept;

	static yaap::WindowFunctionKind ClassifyWindow(
		const std::string &win_name) noexcept;
};

}  // namespace yaap::adapter::postgres
