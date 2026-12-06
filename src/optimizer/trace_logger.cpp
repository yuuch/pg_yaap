#include "optimizer/trace_logger.hpp"

#include <atomic>

namespace yaap {

namespace {
std::atomic<OptimizerTraceLogFn> g_trace_log_fn{nullptr};
std::atomic<OptimizerTraceEnabledFn> g_trace_enabled_fn{nullptr};
}  // namespace

void
SetOptimizerTraceLogger(OptimizerTraceLogFn log_fn, OptimizerTraceEnabledFn enabled_fn) noexcept
{
	g_trace_log_fn.store(log_fn, std::memory_order_release);
	g_trace_enabled_fn.store(enabled_fn, std::memory_order_release);
}

bool
OptimizerTraceEnabled() noexcept
{
	const auto enabled = g_trace_enabled_fn.load(std::memory_order_acquire);
	return enabled != nullptr && enabled();
}

void
OptimizerTraceLog(const std::string &msg) noexcept
{
	const auto enabled = g_trace_enabled_fn.load(std::memory_order_acquire);
	const auto logger = g_trace_log_fn.load(std::memory_order_acquire);
	if (logger != nullptr && (enabled == nullptr || enabled()))
		logger(msg.c_str());
}

}  // namespace yaap
