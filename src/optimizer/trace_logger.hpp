#pragma once

#include <string>

namespace yaap {

using OptimizerTraceLogFn = void (*)(const char *msg);
using OptimizerTraceEnabledFn = bool (*)();

void SetOptimizerTraceLogger(OptimizerTraceLogFn log_fn, OptimizerTraceEnabledFn enabled_fn) noexcept;
bool OptimizerTraceEnabled() noexcept;
void OptimizerTraceLog(const std::string &msg) noexcept;

}  // namespace yaap
