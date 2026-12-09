#pragma once

#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

class DsmTaskQueue;
struct EventShmState;
struct Pipeline;
template <class T> class PipelineDsmLookup;

/* Each worker can publish ready work and advance the shared graph. A short
 * scheduling pass has one owner, including operator activation and cleanup.
 * The owner never waits for queue space or runs a pipeline task in the pass. */
class TaskScheduler {
public:
	static void BuildEvents(const void *plan_image_base,
	                        uint32_t plan_image_bytes,
	                        ExecCtx &ctx);

	TaskScheduler(ExecCtx &ctx, DsmTaskQueue &queue,
	              const PipelineDsmLookup<Pipeline> &pipelines);

	bool Advance();
	void CompleteTask(EventId id);

private:
	bool Activate(EventId id);
	bool AdvanceRunStage(EventId id);
	void FinishEvent(EventId id);
	bool DispatchReadyTasks();

	ExecCtx &ctx_;
	DsmTaskQueue &queue_;
	const PipelineDsmLookup<Pipeline> &pipelines_;
	EventShmState *events_;
	const EventId *successors_;
	const EventId *drain_order_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
