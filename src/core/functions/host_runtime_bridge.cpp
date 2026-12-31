#include "eval/eval_batch.hpp"
#include "functions/host_runtime_bridge.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <new>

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

bool
HostRuntimeBridge::RunSandboxedConstantEval(
	const std::function<bool(void *bind_memory_ctx, void *scratch_memory_ctx)> &fn,
	bool *out_numeric_overflow) const
{
	if (out_numeric_overflow != nullptr)
		*out_numeric_overflow = false;
	if (!fn)
		return false;
	try
	{
		return fn(nullptr, nullptr);
	}
	catch (const CoreEvalError &e)
	{
		if (out_numeric_overflow != nullptr &&
			e.code() == CoreErrorCode::NUMERIC_OUT_OF_RANGE)
		{
			*out_numeric_overflow = true;
		}
		return false;
	}
	catch (const std::bad_alloc &)
	{
		throw;
	}
	catch (const std::exception &)
	{
		return false;
	}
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
