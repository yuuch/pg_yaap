extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/functions/pg_scalar_function.hpp"
#include "host_adapter_init.h"
#include "optimizer/trace_logger.hpp"

namespace {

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

}  // namespace

extern "C" void
pg_yaap_init_host_adapter(void)
{
	static const yaap::postgres::PgHostRuntimeBridge bridge;
	yaap::postgres::RegisterPgChunkAllocator();
	yaap::core::RegisterHostRuntimeBridge(&bridge);
	yaap::SetOptimizerTraceLogger(HostTraceLog, HostTraceEnabled);
}
