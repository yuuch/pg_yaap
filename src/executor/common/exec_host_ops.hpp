#pragma once

/*
 * executor/common/exec_host_ops.hpp
 *
 * Host-registered type, collation, varnumeric, array, index-constant, and
 * trace-logging operations invoked by executor kernels and the pipeline
 * compiler without coupling them to PostgreSQL backend headers or PgEdgeCodec.
 *
 * Registered once at extension startup by the host adapter initializer.
 */

#include "eval/eval_batch.hpp"
#include "types/codec_spec.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"
#include "types/value.hpp"
#include "core/vector/allocator.hpp"

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>

extern "C++" {

namespace pg_yaap {

struct ExecHostTypeOps {
	void (*trace_log)(const char *msg) noexcept = nullptr;

	yaap::core::ColumnCodecSpec (*build_column_codec_spec)(
		const yaap::core::LogicalType &type,
		const yaap::core::TypeRegistry &reg) noexcept = nullptr;

	uint32_t (*pg_type_oid_for_logical_type)(
		const yaap::core::LogicalType &type) noexcept = nullptr;

	uint32_t (*element_oid_for_array_oid)(uint32_t array_oid) = nullptr;

	yaap::core::LogicalType (*bind_logical_type_fallback)(
		uint32_t type_oid,
		int32_t typmod,
		yaap::core::PhysicalType storage_phys,
		bool is_single_byte_char,
		bool is_decimal) noexcept = nullptr;

	bool (*encode_index_key_const)(
		const yaap::core::Value &val,
		uint32_t rhs_type_oid,
		int32_t rhs_typmod,
		int16_t typlen,
		bool typbyval,
		const yaap::core::TypeRegistry &reg,
		bool &out_isnull,
		uint64_t &out_inline_datum,
		yaap::core::CoreHostVector<uint8_t> &out_raw_bytes) = nullptr;

	int (*compare_text_collation)(const char *a,
	                              uint32_t alen,
	                              const char *b,
	                              uint32_t blen,
	                              uint32_t collation_oid) = nullptr;

	bool (*window_key_in_range_interval)(uint32_t key_type_oid,
	                                     int64_t val,
	                                     int64_t base,
	                                     const uint8_t interval_bytes[16],
	                                     bool sub,
	                                     bool less) = nullptr;

	void (*lerp_interval_bytes)(const char lo[16],
	                            const char hi[16],
	                            double prop,
	                            char out[16]) = nullptr;

	bool (*eval_varnumeric_stat_agg)(yaap::core::VarNumericAggOp op,
	                                 yaap::core::PhysicalType input_phys,
	                                 int16_t input_scale,
	                                 uint8_t input_flags,
	                                 const void *const *ptrs,
	                                 const uint32_t *lens,
	                                 size_t count,
	                                 yaap::core::CoreHostVector<char> &out_varlena_body) = nullptr;

	void (*add_varnumeric_payloads)(const char *lhs_ptr,
	                                uint32_t lhs_len,
	                                const char *rhs_ptr,
	                                uint32_t rhs_len,
	                                yaap::core::CoreHostVector<char> &out_varlena_body) = nullptr;

	void (*div_varnumeric_payload_by_count)(const char *sum_ptr,
	                                        uint32_t sum_len,
	                                        int64_t count,
	                                        yaap::core::CoreHostVector<char> &out_varlena_body) = nullptr;

	bool (*build_array_1d_bytes)(uint32_t elem_oid,
	                             int32_t elem_typmod,
	                             yaap::core::PhysicalType elem_phys,
	                             int16_t elem_scale,
	                             uint8_t elem_flags,
	                             const void *const *elem_ptrs,
	                             const uint32_t *elem_lens,
	                             const uint8_t *elem_nulls,
	                             size_t n_elems,
	                             yaap::core::CoreHostVector<char> &out_varlena_body) = nullptr;
};

inline ExecHostTypeOps &
MutableExecHostTypeOpsStorage() noexcept
{
	static ExecHostTypeOps ops{};
	return ops;
}

inline const ExecHostTypeOps &
GetExecHostTypeOps() noexcept
{
	return MutableExecHostTypeOpsStorage();
}

inline void
RegisterExecHostTypeOps(const ExecHostTypeOps &ops) noexcept
{
	MutableExecHostTypeOpsStorage() = ops;
}

namespace host_ops {

__attribute__((format(printf, 1, 2))) inline void
TraceLogf(const char *fmt, ...) noexcept
{
	const auto fn = GetExecHostTypeOps().trace_log;
	if (fn == nullptr || fmt == nullptr)
		return;
	char buf[2048];
	va_list ap;
	va_start(ap, fmt);
#ifdef vsnprintf
	vsnprintf(buf, sizeof(buf), fmt, ap);
#else
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
#endif
	va_end(ap);
	fn(buf);
}

inline yaap::core::ColumnCodecSpec
BuildDefaultColumnCodecSpec(const yaap::core::LogicalType &type,
                            const yaap::core::TypeRegistry &reg) noexcept
{
	using yaap::core::ColumnCodecKind;
	using yaap::core::LogicalTypeId;

	yaap::core::ColumnCodecSpec spec{};
	spec.physical_type = static_cast<uint8_t>(type.physical_type);
	spec.scale = type.scale;
	if (type.IsUnconstrainedDecimal())
		spec.flags |= yaap::core::kCodecFlagAllowNumericRound;
	spec.fixed_len = type.fixed_byte_len;
	spec.byval_len = static_cast<uint8_t>(yaap::core::PhysicalTypeByteWidth(type.physical_type));

	if (type.ext_handle != yaap::core::kInvalidTypeHandle && !type.IsNested())
	{
		if (const auto *ext = reg.Find(type.ext_handle))
		{
			spec.host_type_tag = ext->host_type_tag;
			spec.host_type_mod = ext->host_type_mod;
		}
	}

	switch (type.id)
	{
		case LogicalTypeId::BOOLEAN:     spec.kind = ColumnCodecKind::kBool; break;
		case LogicalTypeId::CHAR1:       spec.kind = ColumnCodecKind::kChar1; break;
		case LogicalTypeId::TINYINT:
		case LogicalTypeId::SMALLINT:    spec.kind = ColumnCodecKind::kInt2; break;
		case LogicalTypeId::INTEGER:     spec.kind = ColumnCodecKind::kInt4; break;
		case LogicalTypeId::BIGINT:      spec.kind = ColumnCodecKind::kInt8; break;
		case LogicalTypeId::UINTEGER:    spec.kind = ColumnCodecKind::kUInt32Oid; break;
		case LogicalTypeId::REAL:        spec.kind = ColumnCodecKind::kFloat4; break;
		case LogicalTypeId::DOUBLE:      spec.kind = ColumnCodecKind::kFloat8; break;
		case LogicalTypeId::DECIMAL:
			spec.kind = ColumnCodecKind::kNumericScaled;
			if (type.precision > 0 && spec.host_type_mod < yaap::core::kPackedTypmodHeaderBias)
				spec.host_type_mod = yaap::core::MakePackedNumericTypmod(type.precision, type.scale);
			break;
		case LogicalTypeId::DATE:        spec.kind = ColumnCodecKind::kDate; break;
		case LogicalTypeId::TIME:        spec.kind = ColumnCodecKind::kTime; break;
		case LogicalTypeId::TIMETZ:
			spec.kind = ColumnCodecKind::kFixedPassThrough;
			spec.fixed_len = 12;
			break;
		case LogicalTypeId::TIMESTAMP:   spec.kind = ColumnCodecKind::kTimestamp; break;
		case LogicalTypeId::TIMESTAMPTZ: spec.kind = ColumnCodecKind::kTimestamptz; break;
		case LogicalTypeId::INTERVAL:
			spec.kind = ColumnCodecKind::kFixedPassThrough;
			spec.fixed_len = 16;
			break;
		case LogicalTypeId::VARCHAR:     spec.kind = ColumnCodecKind::kText; break;
		case LogicalTypeId::BPCHAR:
			spec.kind = ColumnCodecKind::kBpchar;
			if (type.fixed_byte_len > 0 && spec.host_type_mod < yaap::core::kPackedTypmodHeaderBias)
				spec.host_type_mod = static_cast<int32_t>(type.fixed_byte_len) + yaap::core::kPackedTypmodHeaderBias;
			break;
		case LogicalTypeId::UUID:
			spec.kind = ColumnCodecKind::kUuid;
			spec.fixed_len = 16;
			break;
		case LogicalTypeId::VARBINARY:   spec.kind = ColumnCodecKind::kBytea; break;
		case LogicalTypeId::VARNUMERIC:  spec.kind = ColumnCodecKind::kVarlenaPassThrough; break;
		default:
			if (spec.byval_len > 0)
				spec.kind = ColumnCodecKind::kByValPassThrough;
			else if (spec.fixed_len > 0)
				spec.kind = ColumnCodecKind::kFixedPassThrough;
			break;
	}
	return spec;
}

inline yaap::core::ColumnCodecSpec
BuildColumnCodecSpec(const yaap::core::LogicalType &type,
                     const yaap::core::TypeRegistry &reg) noexcept
{
	const auto fn = GetExecHostTypeOps().build_column_codec_spec;
	return fn != nullptr ? fn(type, reg) : BuildDefaultColumnCodecSpec(type, reg);
}

inline uint32_t
PgTypeOidForLogicalType(const yaap::core::LogicalType &type) noexcept
{
	const auto fn = GetExecHostTypeOps().pg_type_oid_for_logical_type;
	return fn != nullptr ? fn(type) : 0u;
}

inline uint32_t
ElementOidForArrayOid(uint32_t array_oid)
{
	const auto fn = GetExecHostTypeOps().element_oid_for_array_oid;
	return fn != nullptr ? fn(array_oid) : 0u;
}

inline yaap::core::LogicalType
BindLogicalTypeFallback(uint32_t type_oid,
                        int32_t typmod,
                        yaap::core::PhysicalType storage_phys,
                        bool is_single_byte_char,
                        bool is_decimal) noexcept
{
	const auto fn = GetExecHostTypeOps().bind_logical_type_fallback;
	return fn != nullptr
		? fn(type_oid, typmod, storage_phys, is_single_byte_char, is_decimal)
		: yaap::core::LogicalType::Invalid();
}

inline bool
EncodeIndexKeyConst(const yaap::core::Value &val,
                    uint32_t rhs_type_oid,
                    int32_t rhs_typmod,
                    int16_t typlen,
                    bool typbyval,
                    const yaap::core::TypeRegistry &reg,
                    bool &out_isnull,
                    uint64_t &out_inline_datum,
                    yaap::core::CoreHostVector<uint8_t> &out_raw_bytes)
{
	const auto fn = GetExecHostTypeOps().encode_index_key_const;
	if (fn == nullptr)
		return false;
	return fn(val, rhs_type_oid, rhs_typmod, typlen, typbyval, reg,
	          out_isnull, out_inline_datum, out_raw_bytes);
}

inline int
CompareTextCollation(const char *a,
                     uint32_t alen,
                     const char *b,
                     uint32_t blen,
                     uint32_t collation_oid)
{
	const auto fn = GetExecHostTypeOps().compare_text_collation;
	if (fn == nullptr)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: ExecHostTypeOps::compare_text_collation is not registered");
	return fn(a, alen, b, blen, collation_oid);
}

inline bool
WindowKeyInRangeInterval(uint32_t key_type_oid,
                         int64_t val,
                         int64_t base,
                         const uint8_t interval_bytes[16],
                         bool sub,
                         bool less)
{
	const auto fn = GetExecHostTypeOps().window_key_in_range_interval;
	if (fn == nullptr)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: ExecHostTypeOps::window_key_in_range_interval is not registered");
	return fn(key_type_oid, val, base, interval_bytes, sub, less);
}

inline void
LerpIntervalBytes(const char lo[16], const char hi[16], double prop, char out[16])
{
	const auto fn = GetExecHostTypeOps().lerp_interval_bytes;
	if (fn == nullptr)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: ExecHostTypeOps::lerp_interval_bytes is not registered");
	fn(lo, hi, prop, out);
}

inline bool
EvalVarNumericStatAgg(yaap::core::VarNumericAggOp op,
                      yaap::core::PhysicalType input_phys,
                      int16_t input_scale,
                      uint8_t input_flags,
                      const void *const *ptrs,
                      const uint32_t *lens,
                      size_t count,
                      yaap::core::CoreHostVector<char> &out_varlena_body)
{
	const auto fn = GetExecHostTypeOps().eval_varnumeric_stat_agg;
	if (fn == nullptr)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: ExecHostTypeOps::eval_varnumeric_stat_agg is not registered");
	return fn(op, input_phys, input_scale, input_flags, ptrs, lens, count, out_varlena_body);
}

inline void
AddVarNumericPayloads(const char *lhs_ptr,
                      uint32_t lhs_len,
                      const char *rhs_ptr,
                      uint32_t rhs_len,
                      yaap::core::CoreHostVector<char> &out_varlena_body)
{
	const auto fn = GetExecHostTypeOps().add_varnumeric_payloads;
	if (fn == nullptr)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: ExecHostTypeOps::add_varnumeric_payloads is not registered");
	fn(lhs_ptr, lhs_len, rhs_ptr, rhs_len, out_varlena_body);
}

inline void
DivVarNumericPayloadByCount(const char *sum_ptr,
                            uint32_t sum_len,
                            int64_t count,
                            yaap::core::CoreHostVector<char> &out_varlena_body)
{
	const auto fn = GetExecHostTypeOps().div_varnumeric_payload_by_count;
	if (fn == nullptr)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: ExecHostTypeOps::div_varnumeric_payload_by_count is not registered");
	fn(sum_ptr, sum_len, count, out_varlena_body);
}

inline bool
BuildArray1DBytes(uint32_t elem_oid,
                  int32_t elem_typmod,
                  yaap::core::PhysicalType elem_phys,
                  int16_t elem_scale,
                  uint8_t elem_flags,
                  const void *const *elem_ptrs,
                  const uint32_t *elem_lens,
                  const uint8_t *elem_nulls,
                  size_t n_elems,
                  yaap::core::CoreHostVector<char> &out_varlena_body)
{
	const auto fn = GetExecHostTypeOps().build_array_1d_bytes;
	if (fn == nullptr)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: ExecHostTypeOps::build_array_1d_bytes is not registered");
	return fn(elem_oid,
	          elem_typmod,
	          elem_phys,
	          elem_scale,
	          elem_flags,
	          elem_ptrs,
	          elem_lens,
	          elem_nulls,
	          n_elems,
	          out_varlena_body);
}

}  // namespace host_ops

}  // namespace pg_yaap

}  // extern "C++"
