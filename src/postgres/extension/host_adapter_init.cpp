extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include "common/exec_host_ops.hpp"
#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/pg_scalar_function.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "host_adapter_init.h"
#include "optimizer/trace_logger.hpp"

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
HostBuildArray1DBytes(uint32_t elem_oid,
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
	yaap::core::RegisterHostRuntimeBridge(&bridge);
	yaap::SetOptimizerTraceLogger(HostTraceLog, HostTraceEnabled);

	pg_yaap::ExecHostTypeOps host_ops{};
	host_ops.pg_type_oid_for_logical_type = HostPgTypeOidForLogicalType;
	host_ops.compare_text_collation = HostCompareTextCollation;
	host_ops.window_key_in_range_interval = HostWindowKeyInRangeInterval;
	host_ops.lerp_interval_bytes = yaap::postgres::PgEdgeCodec::LerpIntervalBytes;
	host_ops.eval_varnumeric_stat_agg = yaap::postgres::PgEdgeCodec::EvalVarNumericStatAgg;
	host_ops.add_varnumeric_payloads = yaap::postgres::PgEdgeCodec::AddVarNumericPayloads;
	host_ops.div_varnumeric_payload_by_count = yaap::postgres::PgEdgeCodec::DivVarNumericPayloadByCount;
	host_ops.build_array_1d_bytes = HostBuildArray1DBytes;
	pg_yaap::RegisterExecHostTypeOps(host_ops);
}
