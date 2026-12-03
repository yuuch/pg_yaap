#include "expression/host_runtime_bridge.hpp"

namespace yaap::core {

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
