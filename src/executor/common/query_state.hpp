#pragma once

/*
 * common/query_state.hpp — C++ alias for the single C/C++ PgYaapQueryState
 * layout defined in common/query_state.h.
 */

#include "common/query_state.h"

namespace pg_yaap {

using ::PgYaapPlanMode;
using ::PgYaapQueryState;

}  /* namespace pg_yaap */
