#pragma once

#ifdef __cplusplus
extern "C" {
#endif
#include "miscadmin.h"
#ifdef __cplusplus
}
#endif

namespace pg_yaap {

/*
 * PostgreSQL 18's HOLD_INTERRUPTS() / RESUME_INTERRUPTS() expand to ++ / --
 * on volatile uint32 InterruptHoldoffCount, triggering -Wdeprecated-volatile
 * in C++20. Using explicit read-modify-write keeps -Werror=deprecated-volatile
 * active for all pg_yaap C++ code without touching PostgreSQL headers.
 */
inline void
HoldInterrupts() noexcept
{
	InterruptHoldoffCount = InterruptHoldoffCount + 1u;
}

inline void
ResumeInterrupts() noexcept
{
	Assert(InterruptHoldoffCount > 0);
	InterruptHoldoffCount = InterruptHoldoffCount - 1u;
}

}  // namespace pg_yaap
