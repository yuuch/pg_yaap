#include "eval/eval_batch.hpp"
#include "functions/host_runtime_bridge.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace yaap::core {

int
HostRuntimeBridge::CompareTextCollation(const char *a,
										uint32_t alen,
										const char *b,
										uint32_t blen,
										uint32_t collation_tag) const
{
	if (collation_tag != 0)
		throw CoreEvalError(CoreErrorCode::INTERNAL,
							"host runtime bridge missing non-C collation comparison implementation");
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
std::atomic<const HostRuntimeBridge *> g_host_runtime_bridge{nullptr};
}  // namespace

void
RegisterHostRuntimeBridge(const HostRuntimeBridge *bridge) noexcept
{
	g_host_runtime_bridge.store(bridge, std::memory_order_release);
}

const HostRuntimeBridge *
GetHostRuntimeBridge() noexcept
{
	return g_host_runtime_bridge.load(std::memory_order_acquire);
}

}  // namespace yaap::core
