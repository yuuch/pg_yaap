#pragma once

#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

class DsmTaskQueue;
class ExecOperator;
struct EventShmState;
struct MetaPipelineShmState;
struct Pipeline;
template <class T> class PipelineDsmLookup;

/* Each worker can publish ready work and advance the shared explicit Event DAG.
 * A short scheduling pass has one owner (scheduler_busy == 1) doing lightweight
 * metadata transitions and TaskDescriptor enqueueing only — never waiting on
 * queue space, spill I/O, repartitioning, or executing heavy operator work. */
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
	bool IsMetaPipelineSaturated(uint32_t meta_pipeline_id) const noexcept;
	ExecOperator *ResolveEventOperator(Pipeline &pipeline, const EventShmState &event) const;
	bool AdvanceOperatorWorkWave(EventId id);
	bool AdvanceSourceWave(EventId id);
	bool Activate(EventId id);
	void FinishEvent(EventId id);
	bool DispatchReadyTasks();

	ExecCtx &ctx_;
	DsmTaskQueue &queue_;
	const PipelineDsmLookup<Pipeline> &pipelines_;
	MetaPipelineShmState *meta_pipelines_;
	EventShmState *events_;
	const EventId *successors_;
	const EventId *drain_order_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
