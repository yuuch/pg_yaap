#include "expression/eval_batch.hpp"
#include "expression/host_runtime_bridge.hpp"

#include <algorithm>
#include <cstring>

namespace yaap::core {

int
HostRuntimeBridge::CompareTextCollation(const char *a,
										uint32_t alen,
										const char *b,
										uint32_t blen,
										uint32_t collation_tag) const
{
	(void) collation_tag;
	const uint32_t min_len = std::min(alen, blen);
	const int cmp = min_len > 0 ? std::memcmp(a, b, min_len) : 0;
	if (cmp != 0)
		return cmp < 0 ? -1 : 1;
	if (alen == blen)
		return 0;
	return alen < blen ? -1 : 1;
}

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
