#pragma once

/*
 * runtime/sink.hpp
 *
 * Sink state and stage-plan types for the unified ExecOperator pipeline runtime.
 */

#include <cstdint>

#include "common/memory.hpp"

namespace pg_yaap {
namespace pipeline {

class GlobalSinkState : public virtual PgMemoryContextObject {
public:
	virtual ~GlobalSinkState() = default;
};

class LocalSinkState : public virtual PgMemoryContextObject {
public:
	virtual ~LocalSinkState() = default;

	/*
	 * Optional zero-copy access to a DSA-published partial owned by another
	 * worker. Default returns nullptr; concrete sinks override only when the
	 * partial layout is safe to read in place.
	 */
	virtual void *unsafe_borrow_partial(int /*worker_index*/) { return nullptr; }
};

struct OperatorSinkInput {
	GlobalSinkState &global_state;
	LocalSinkState  &local_state;
};

struct OperatorSinkCombineInput {
	LocalSinkState  *local_state;
	GlobalSinkState &global_state;
	uint32_t         partition_id = UINT32_MAX;
};

/* Leader-side stage expansion. Every task consumes shared state and may be
 * claimed by any executor. A zero-task stage is already finished by RUN-local
 * publication. */
struct SinkTaskPlan {
	uint32_t task_count;
	uint32_t worker_count;
	bool partitioned;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
