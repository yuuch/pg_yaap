#include "expression/eval_batch.hpp"
#include "expression/host_runtime_bridge.hpp"

namespace yaap::core {

[[noreturn]] void
ThrowCoreEvalError(CoreErrorCode code, const char *msg, int host_sqlstate)
{
	throw CoreEvalError(code, msg, host_sqlstate);
}

namespace {
const HostRuntimeBridge *g_host_runtime_bridge = nullptr;
}  // namespace

void
RegisterHostRuntimeBridge(const HostRuntimeBridge *bridge) noexcept
{
	g_host_runtime_bridge = bridge;
}

const HostRuntimeBridge *
GetHostRuntimeBridge() noexcept
{
	return g_host_runtime_bridge;
}

}  // namespace yaap::core
