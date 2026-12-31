#pragma once

#include "postgres/types/pg_edge_codec.hpp"
#include "expression/expression.hpp"
#include "functions/function_signature.hpp"
#include "functions/window_function.hpp"
#include "types/external_type.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace yaap::postgres {

struct PgFuncBindingPayload {
	uint32_t func_oid = 0;
	uint32_t input_collid = 0;
	PgColumnCodecSpec return_codec{};
	uint8_t return_phys = 0; /* yaap::core::PhysicalType */
	uint8_t fn_strict = 1;
	uint8_t provolatile = 0;
	uint8_t n_args = 0;
	uint8_t fn_variadic = 0;
	uint8_t skip_acl_check = 0;
	uint8_t has_pg_prosupport = 0;
	uint8_t _pad[1]{};
	PgColumnCodecSpec arg_codecs[yaap::core::kSigMaxInlineArgs]{};
	uint8_t arg_phys[yaap::core::kSigMaxInlineArgs]{};
};

static_assert(std::is_trivially_copyable_v<PgFuncBindingPayload>);
static_assert(sizeof(PgColumnCodecSpec) == 16);
static_assert(sizeof(PgFuncBindingPayload) ==
			  32 + yaap::core::kSigMaxInlineArgs * sizeof(PgColumnCodecSpec) + yaap::core::kSigMaxInlineArgs);

static constexpr uint64_t kPgHostArrayConstructMagic = UINT64_C(0x5941524350473134);
static constexpr uint64_t kPgHostScalarArrayOpMagic = UINT64_C(0x5953414F50473134);

struct PgArrayConstructPayloadHeader {
	uint64_t magic = kPgHostArrayConstructMagic;
	uint32_t elem_type_oid = 0;
	uint32_t array_type_oid = 0;
	uint16_t n_elems = 0;
	int16_t typlen = 0;
	uint8_t typbyval = 0;
	char typalign = 0;
	uint8_t _pad[2]{};
	PgColumnCodecSpec return_codec{};
	/* Followed by PgColumnCodecSpec arg_codecs[n_elems]. */
};

static_assert(std::is_trivially_copyable_v<PgArrayConstructPayloadHeader>);

struct PgScalarArrayOpPayload {
	uint64_t magic = kPgHostScalarArrayOpMagic;
	uint32_t op_func_oid = 0;
	uint32_t input_collid = 0;
	uint32_t elem_type_oid = 0;
	uint8_t use_or = 1;
	uint8_t fn_strict = 1;
	uint8_t provolatile = 0;
	uint8_t skip_acl_check = 0;
	PgColumnCodecSpec lhs_codec{};
	PgColumnCodecSpec arr_codec{};
};

static_assert(std::is_trivially_copyable_v<PgScalarArrayOpPayload>);

inline bool
IsPgArrayConstructPayload(const uint8_t *data, size_t len) noexcept
{
	if (data == nullptr || len < sizeof(PgArrayConstructPayloadHeader))
		return false;
	uint64_t magic = 0;
	std::memcpy(&magic, data, sizeof(magic));
	return magic == kPgHostArrayConstructMagic;
}

inline bool
IsPgScalarArrayOpPayload(const uint8_t *data, size_t len) noexcept
{
	if (data == nullptr || len != sizeof(PgScalarArrayOpPayload))
		return false;
	uint64_t magic = 0;
	std::memcpy(&magic, data, sizeof(magic));
	return magic == kPgHostScalarArrayOpMagic;
}

inline bool
IsPgScalarFuncPayload(const uint8_t *data, size_t len) noexcept
{
	return data != nullptr &&
		   len == sizeof(PgFuncBindingPayload) &&
		   !IsPgArrayConstructPayload(data, len) &&
		   !IsPgScalarArrayOpPayload(data, len);
}

class FunctionBinder {
public:
	static std::unique_ptr<yaap::Expression> MakeExplicitCast(
		std::unique_ptr<yaap::Expression> child,
		const yaap::core::LogicalType &target_type,
		yaap::core::TypeRegistry &reg,
		bool enforce_numeric_typmod = false);

	static std::unique_ptr<yaap::Expression> BindFuncExpr(
		uint32_t func_oid,
		uint32_t result_type_oid,
		int32_t result_typmod,
		uint32_t result_collid,
		uint32_t input_collid,
		std::vector<std::unique_ptr<yaap::Expression>> children,
		yaap::core::TypeRegistry &reg,
		bool func_variadic = false);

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
		bool force_cstring_return = false,
		bool func_variadic = false,
		bool skip_acl_check = false);

	static yaap::WindowFunctionKind ClassifyWindow(
		const std::string &win_name) noexcept;

};

}  // namespace yaap::postgres
