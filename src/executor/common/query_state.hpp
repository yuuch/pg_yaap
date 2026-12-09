#pragma once

/*
 * common/query_state.hpp — C++ alias for the single C/C++ PgYaapQueryState
 * layout defined in common/query_state.h, plus MemoryContext-backed holder
 * for query-scoped FrozenCompiledPlan handoff between initialize and execute.
 */

#include <utility>

#include "common/memory.hpp"
#include "common/query_state.h"
#include "plan/compiled_plan_arena.hpp"

namespace pg_yaap {

using ::PgYaapPlanMode;
using ::PgYaapQueryState;

struct QueryCompiledPlanHolder final : public PgMemoryContextObject {
	yaap::core::FrozenCompiledPlan plan;

	explicit QueryCompiledPlanHolder(yaap::core::FrozenCompiledPlan &&in_plan) noexcept
		: plan(std::move(in_plan)) {}
};

}  /* namespace pg_yaap */
