extern "C" {
#include "postgres.h"
#include "fmgr.h"
#include "utils/elog.h"
#include "postgres/compat/pg_compat.h"
}

#include "common/exec_host_ops.hpp"
#include "host_adapter_init.h"
#include "operators/scan/edge_scan_factory.hpp"
#include "operators/sink/edge_sink_factory.hpp"
#include "optimizer/trace_logger.hpp"
#include "pg_exec_host_runtime.hpp"
#include "postgres/catalog/pg_access_path.hpp"
#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/pg_scalar_function.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "runtime/operator_factory.hpp"

#include <cstring>
#include <vector>

namespace {

static_assert(sizeof(Oid) == sizeof(uint32_t), "ExecHostTypeOps assumes 32-bit Oid");

void
HostTraceLog(const char *msg) noexcept
{
	if (!pg_yaap_debug_hooks_enabled() || msg == nullptr)
		return;
	try
	{
		yaap::postgres::InvokePgKernelCall([msg]() {
			elog(DEBUG2, "%s", msg);
		});
	}
	catch (...)
	{
	}
}

void
HostExecTraceLog(const char *msg) noexcept
{
	if (msg == nullptr)
		return;
	const int elevel = pg_yaap_debug_path_enabled() ? DEBUG1 : DEBUG2;
	yaap::postgres::InvokePgCleanupNoThrow([elevel, msg]() {
		elog(elevel, "%s", msg);
	});
}

bool
HostTraceEnabled()
{
	return pg_yaap_debug_hooks_enabled();
}

uint32_t
HostElementOidForArrayOid(uint32_t array_oid)
{
	return static_cast<uint32_t>(
		yaap::postgres::PgEdgeCodec::PgElementOidForArrayOid(static_cast<Oid>(array_oid)));
}

yaap::core::LogicalType
HostBindLogicalTypeFallback(uint32_t type_oid,
                            int32_t typmod,
                            yaap::core::PhysicalType storage_phys,
                            bool is_single_byte_char,
                            bool is_decimal) noexcept
{
	return yaap::postgres::PgEdgeCodec::TryBindLogicalTypeFallback(
		static_cast<Oid>(type_oid), typmod, storage_phys, is_single_byte_char, is_decimal);
}

bool
HostUnpackIndexKeyBinding(const void *host_key_binding,
                          pg_yaap::HostIndexKeyBindingInfo &out_info) noexcept
{
	const auto *kb = yaap::postgres::ExtractPgIndexKeyBinding(host_key_binding);
	if (kb == nullptr)
		return false;
	out_info = pg_yaap::HostIndexKeyBindingInfo{};
	out_info.strategy_num = kb->strategy_num;
	out_info.subtype_oid = kb->subtype_oid;
	out_info.collation_oid = kb->collation_oid;
	out_info.op_func_oid = kb->op_func_oid;
	out_info.rhs_type_oid = kb->rhs_type_oid;
	out_info.rhs_typmod = kb->rhs_typmod;
	out_info.rhs_typlen = kb->rhs_typlen;
	out_info.rhs_typbyval = kb->rhs_typbyval;
	out_info.rhs_typalign = kb->rhs_typalign;
	out_info.array_type_oid = kb->array_type_oid;
	return true;
}

bool
HostEncodeIndexKeyConst(const yaap::core::Value &val,
                        uint32_t rhs_type_oid,
                        int32_t rhs_typmod,
                        int16_t typlen,
                        bool typbyval,
                        const yaap::core::TypeRegistry &reg,
                        bool &out_isnull,
                        uint64_t &out_inline_datum,
                        yaap::core::CoreHostVector<uint8_t> &out_raw_bytes)
{
	out_isnull = false;
	out_inline_datum = 0;
	out_raw_bytes.clear();

	Datum d = 0;
	bool isnull = false;
	const uint8_t *raw_ptr = nullptr;
	size_t raw_len = 0;
	struct varlena *detoasted_to_free = nullptr;
	const bool ok = yaap::postgres::InvokePgKernelCall([&]() -> bool {
		if (!yaap::postgres::PgEdgeCodec::ValueToDatum(
				val, static_cast<Oid>(rhs_type_oid), rhs_typmod, reg, d, isnull))
			return false;
		if (isnull || typbyval)
			return true;
		const char *ptr = reinterpret_cast<const char *>(DatumGetPointer(d));
		if (ptr == nullptr)
			return false;
		if (typlen > 0)
		{
			raw_ptr = reinterpret_cast<const uint8_t *>(ptr);
			raw_len = static_cast<size_t>(typlen);
			return true;
		}
		if (typlen == -1)
		{
			const struct varlena *vl = reinterpret_cast<const struct varlena *>(ptr);
			struct varlena *detoasted = VARATT_IS_EXTERNAL(vl)
				? pg_detoast_datum(const_cast<struct varlena *>(vl))
				: const_cast<struct varlena *>(vl);
			if (detoasted != vl)
				detoasted_to_free = detoasted;
			raw_ptr = reinterpret_cast<const uint8_t *>(detoasted);
			raw_len = VARSIZE_ANY(detoasted);
			return true;
		}
		if (typlen == -2)
		{
			raw_ptr = reinterpret_cast<const uint8_t *>(ptr);
			raw_len = std::strlen(ptr) + 1;
			return true;
		}
		return false;
	});
	yaap::postgres::ScopedPallocPtr<struct varlena> detoast_guard(detoasted_to_free);
	if (!ok)
		return false;
	if (!isnull && !typbyval && raw_ptr != nullptr && raw_len > 0)
		out_raw_bytes.assign(raw_ptr, raw_ptr + raw_len);
	out_isnull = isnull;
	if (!isnull && typbyval)
		out_inline_datum = static_cast<uint64_t>(d);
	return true;
}

int
HostCompareTextCollation(const char *a,
                         uint32_t alen,
                         const char *b,
                         uint32_t blen,
                         uint32_t collation_oid)
{
	return yaap::postgres::PgEdgeCodec::CompareTextCollation(
		a, alen, b, blen, static_cast<Oid>(collation_oid));
}

bool
HostWindowKeyInRangeInterval(uint32_t key_type_oid,
                             int64_t val,
                             int64_t base,
                             const uint8_t interval_bytes[16],
                             bool sub,
                             bool less)
{
	return yaap::postgres::PgEdgeCodec::WindowKeyInRangeInterval(
		static_cast<Oid>(key_type_oid), val, base, interval_bytes, sub, less);
}

bool
HostEvalVarNumericStatAgg(pg_yaap::VarNumericAggOp op,
                          yaap::core::PhysicalType input_phys,
                          int16_t input_scale,
                          uint8_t input_flags,
                          const void *const *ptrs,
                          const uint32_t *lens,
                          size_t count,
                          yaap::core::CoreHostVector<char> &out_varlena_body)
{
	return yaap::postgres::PgEdgeCodec::EvalVarNumericStatAgg(
		op, input_phys, input_scale, input_flags, ptrs, lens, count, out_varlena_body);
}

void
HostAddVarNumericPayloads(const char *lhs_ptr,
                          uint32_t lhs_len,
                          const char *rhs_ptr,
                          uint32_t rhs_len,
                          yaap::core::CoreHostVector<char> &out_varlena_body)
{
	yaap::postgres::PgEdgeCodec::AddVarNumericPayloads(
		lhs_ptr, lhs_len, rhs_ptr, rhs_len, out_varlena_body);
}

void
HostDivVarNumericPayloadByCount(const char *sum_ptr,
                                uint32_t sum_len,
                                int64_t count,
                                yaap::core::CoreHostVector<char> &out_varlena_body)
{
	yaap::postgres::PgEdgeCodec::DivVarNumericPayloadByCount(
		sum_ptr, sum_len, count, out_varlena_body);
}

bool
HostBuildArray1DBytes(uint32_t elem_oid,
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
	return yaap::postgres::PgEdgeCodec::BuildArray1DBytes(
		static_cast<Oid>(elem_oid),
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

}  // namespace

extern "C" void
pg_yaap_init_host_adapter(void)
{
	static const yaap::postgres::PgHostRuntimeBridge bridge;
	yaap::postgres::RegisterPgChunkAllocator();
	yaap::postgres::RegisterPgExecHostRuntime();
	yaap::core::RegisterHostRuntimeBridge(&bridge);
	yaap::SetOptimizerTraceLogger(HostTraceLog, HostTraceEnabled);

	pg_yaap::ExecHostTypeOps host_ops{};
	host_ops.trace_log = HostExecTraceLog;
	host_ops.build_column_codec_spec = yaap::postgres::BuildColumnCodecSpec;
	host_ops.element_oid_for_array_oid = HostElementOidForArrayOid;
	host_ops.bind_logical_type_fallback = HostBindLogicalTypeFallback;
	host_ops.unpack_index_key_binding = HostUnpackIndexKeyBinding;
	host_ops.encode_index_key_const = HostEncodeIndexKeyConst;
	host_ops.compare_text_collation = HostCompareTextCollation;
	host_ops.window_key_in_range_interval = HostWindowKeyInRangeInterval;
	host_ops.lerp_interval_bytes = yaap::postgres::PgEdgeCodec::LerpIntervalBytes;
	host_ops.eval_varnumeric_stat_agg = HostEvalVarNumericStatAgg;
	host_ops.add_varnumeric_payloads = HostAddVarNumericPayloads;
	host_ops.div_varnumeric_payload_by_count = HostDivVarNumericPayloadByCount;
	host_ops.build_array_1d_bytes = HostBuildArray1DBytes;
	pg_yaap::RegisterExecHostTypeOps(host_ops);

	pg_yaap::pipeline::EdgeOperatorFactoryOps edge_factory_ops{};
	pg_yaap::pipeline::PopulatePgEdgeScanFactoryOps(edge_factory_ops);
	pg_yaap::pipeline::PopulatePgEdgeSinkFactoryOps(edge_factory_ops);
	pg_yaap::pipeline::RegisterEdgeOperatorFactoryOps(edge_factory_ops);
}
