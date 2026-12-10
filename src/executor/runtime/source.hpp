#pragma once

/*
 * runtime/source.hpp
 *
 * Source state base types for the unified ExecOperator pipeline runtime.
 */

#include "common/memory.hpp"

namespace pg_yaap {
namespace pipeline {

class GlobalSourceState : public virtual PgMemoryContextObject {
public:
	virtual ~GlobalSourceState() = default;
};

class LocalSourceState : public virtual PgMemoryContextObject {
public:
	virtual ~LocalSourceState() = default;
};

struct OperatorSourceInput {
	GlobalSourceState &global_state;
	LocalSourceState  &local_state;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
