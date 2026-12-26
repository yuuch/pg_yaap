extern "C" {
#include "postgres.h"
#include "fmgr.h"
#include "utils/elog.h"
#include "varatt.h"
}

#include "common/exec_host_ops.hpp"
#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/pg_scalar_function.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "host_adapter_init.h"
#include "optimizer/trace_logger.hpp"

#include <cstring>
#include <vector>

namespace {

static_assert(sizeof(Oid) == sizeof(uint32_t), "ExecHostTypeOps assumes 32-bit Oid");

void
HostTraceLog(const char *msg) noexcept
{
	if (!pg_yaap_trace_hooks || msg == nullptr)
		return;
	try
	{
		yaap::postgres::InvokePgKernelCall([msg]() {
			elog(LOG, "%s", msg);
		});
	}
	catch (...)
	{
	}
}

bool
HostTraceEnabled()
{
	return pg_yaap_trace_hooks;
}

uint32_t
HostPgTypeOidForLogicalType(const yaap::core::LogicalType &type) noexcept
{
	return static_cast<uint32_t>(yaap::postgres::PgEdgeCodec::PgTypeOidForLogicalType(type));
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
			out_raw_bytes.assign(reinterpret_cast<const uint8_t *>(ptr),
			                     reinterpret_cast<const uint8_t *>(ptr) + typlen);
			return true;
		}
		if (typlen == -1)
		{
			const struct varlena *vl = reinterpret_cast<const struct varlena *>(ptr);
			struct varlena *detoasted = VARATT_IS_EXTERNAL(vl)
				? pg_detoast_datum(const_cast<struct varlena *>(vl))
				: const_cast<struct varlena *>(vl);
			const size_t vlen = VARSIZE_ANY(detoasted);
			out_raw_bytes.assign(reinterpret_cast<const uint8_t *>(detoasted),
			                     reinterpret_cast<const uint8_t *>(detoasted) + vlen);
			if (detoasted != vl)
				pfree(detoasted);
			return true;
		}
		if (typlen == -2)
		{
			const size_t slen = std::strlen(ptr) + 1;
			out_raw_bytes.assign(reinterpret_cast<const uint8_t *>(ptr),
			                     reinterpret_cast<const uint8_t *>(ptr) + slen);
			return true;
		}
		return false;
	});
	if (!ok)
		return false;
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
HostEvalVarNumericStatAgg(yaap::core::VarNumericAggOp op,
                          yaap::core::PhysicalType input_phys,
                          int16_t input_scale,
                          uint8_t input_flags,
                          const void *const *ptrs,
                          const uint32_t *lens,
                          size_t count,
                          yaap::core::CoreHostVector<char> &out_varlena_body)
{
	std::vector<char> tmp;
	if (!yaap::postgres::PgEdgeCodec::EvalVarNumericStatAgg(
			op, input_phys, input_scale, input_flags, ptrs, lens, count, tmp))
		return false;
	out_varlena_body.assign(tmp.begin(), tmp.end());
	return true;
}

void
HostAddVarNumericPayloads(const char *lhs_ptr,
                          uint32_t lhs_len,
                          const char *rhs_ptr,
                          uint32_t rhs_len,
                          yaap::core::CoreHostVector<char> &out_varlena_body)
{
	std::vector<char> tmp;
	yaap::postgres::PgEdgeCodec::AddVarNumericPayloads(lhs_ptr, lhs_len, rhs_ptr, rhs_len, tmp);
	out_varlena_body.assign(tmp.begin(), tmp.end());
}

void
HostDivVarNumericPayloadByCount(const char *sum_ptr,
                                uint32_t sum_len,
                                int64_t count,
                                yaap::core::CoreHostVector<char> &out_varlena_body)
{
	std::vector<char> tmp;
	yaap::postgres::PgEdgeCodec::DivVarNumericPayloadByCount(sum_ptr, sum_len, count, tmp);
	out_varlena_body.assign(tmp.begin(), tmp.end());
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
	std::vector<char> tmp;
	if (!yaap::postgres::PgEdgeCodec::BuildArray1DBytes(
			static_cast<Oid>(elem_oid),
			elem_typmod,
			elem_phys,
			elem_scale,
			elem_flags,
			elem_ptrs,
			elem_lens,
			elem_nulls,
			n_elems,
			tmp))
		return false;
	out_varlena_body.assign(tmp.begin(), tmp.end());
	return true;
}

}  // namespace

extern "C" void
pg_yaap_init_host_adapter(void)
{
	static const yaap::postgres::PgHostRuntimeBridge bridge;
	yaap::postgres::RegisterPgChunkAllocator();
	yaap::core::RegisterHostRuntimeBridge(&bridge);
	yaap::SetOptimizerTraceLogger(HostTraceLog, HostTraceEnabled);

	pg_yaap::ExecHostTypeOps host_ops{};
	host_ops.trace_log = HostTraceLog;
	host_ops.build_column_codec_spec = yaap::postgres::BuildColumnCodecSpec;
	host_ops.pg_type_oid_for_logical_type = HostPgTypeOidForLogicalType;
	host_ops.element_oid_for_array_oid = HostElementOidForArrayOid;
	host_ops.bind_logical_type_fallback = HostBindLogicalTypeFallback;
	host_ops.encode_index_key_const = HostEncodeIndexKeyConst;
	host_ops.compare_text_collation = HostCompareTextCollation;
	host_ops.window_key_in_range_interval = HostWindowKeyInRangeInterval;
	host_ops.lerp_interval_bytes = yaap::postgres::PgEdgeCodec::LerpIntervalBytes;
	host_ops.eval_varnumeric_stat_agg = HostEvalVarNumericStatAgg;
	host_ops.add_varnumeric_payloads = HostAddVarNumericPayloads;
	host_ops.div_varnumeric_payload_by_count = HostDivVarNumericPayloadByCount;
	host_ops.build_array_1d_bytes = HostBuildArray1DBytes;
	pg_yaap::RegisterExecHostTypeOps(host_ops);
}
