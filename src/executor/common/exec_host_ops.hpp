#pragma once

/*
 * executor/common/exec_host_ops.hpp
 *
 * Host-registered type/collation/varnumeric/array runtime operations invoked
 * by executor kernels (row_store, aggregate, sort_window) without coupling
 * those modules directly to postgres/types/pg_edge_codec.hpp.
 *
 * Registered once at extension startup by the host adapter initializer.
 */

#include "postgres/types/pg_codec_spec.hpp"
#include "types/logical_type.hpp"
#include "eval/eval_batch.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pg_yaap {

struct ExecHostTypeOps {
	uint32_t (*pg_type_oid_for_logical_type)(const yaap::core::LogicalType &type) noexcept = nullptr;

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

	bool (*eval_varnumeric_stat_agg)(yaap::postgres::VarNumericAggOp op,
	                                 yaap::core::PhysicalType input_phys,
	                                 int16_t input_scale,
	                                 uint8_t input_flags,
	                                 const void *const *ptrs,
	                                 const uint32_t *lens,
	                                 size_t count,
	                                 std::vector<char> &out_varlena_body) = nullptr;

	void (*add_varnumeric_payloads)(const char *lhs_ptr,
	                                uint32_t lhs_len,
	                                const char *rhs_ptr,
	                                uint32_t rhs_len,
	                                std::vector<char> &out_varlena_body) = nullptr;

	void (*div_varnumeric_payload_by_count)(const char *sum_ptr,
	                                        uint32_t sum_len,
	                                        int64_t count,
	                                        std::vector<char> &out_varlena_body) = nullptr;

	bool (*build_array_1d_bytes)(uint32_t elem_oid,
	                             int32_t elem_typmod,
	                             yaap::core::PhysicalType elem_phys,
	                             int16_t elem_scale,
	                             uint8_t elem_flags,
	                             const void *const *elem_ptrs,
	                             const uint32_t *elem_lens,
	                             const uint8_t *elem_nulls,
	                             size_t n_elems,
	                             std::vector<char> &out_varlena_body) = nullptr;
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

inline uint32_t
PgTypeOidForLogicalType(const yaap::core::LogicalType &type) noexcept
{
	const auto fn = GetExecHostTypeOps().pg_type_oid_for_logical_type;
	return fn != nullptr ? fn(type) : 0u;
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
EvalVarNumericStatAgg(yaap::postgres::VarNumericAggOp op,
                      yaap::core::PhysicalType input_phys,
                      int16_t input_scale,
                      uint8_t input_flags,
                      const void *const *ptrs,
                      const uint32_t *lens,
                      size_t count,
                      std::vector<char> &out_varlena_body)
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
                      std::vector<char> &out_varlena_body)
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
                            std::vector<char> &out_varlena_body)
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
                  std::vector<char> &out_varlena_body)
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
