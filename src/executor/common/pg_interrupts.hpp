#pragma once

#include "common/exec_host_runtime.hpp"

namespace pg_yaap {

inline void
HoldInterrupts() noexcept
{
	YaapHoldInterrupts();
}

inline void
ResumeInterrupts() noexcept
{
	YaapResumeInterrupts();
}

}  // namespace pg_yaap
