#pragma once

/*
 * runtime/operator.hpp
 *
 * Per-task and query-shared intermediate operator state base types for the
 * unified ExecOperator pipeline runtime.
 */

#include "common/memory.hpp"

namespace pg_yaap {
namespace pipeline {

class OperatorState : public virtual PgMemoryContextObject {
public:
	virtual ~OperatorState() = default;
};

/*
 * GlobalOperatorState — query-scoped state shared across tasks running the
 * same intermediate ExecOperator instance.
 */
class GlobalOperatorState : public virtual PgMemoryContextObject {
public:
	virtual ~GlobalOperatorState() = default;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
