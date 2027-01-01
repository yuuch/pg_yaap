#pragma once

#include <cstddef>
#include <cstdint>
#include <sys/types.h>

#include "common/yaap_atomics.hpp"
#include "runtime/plan/event_spec.hpp"

namespace pg_yaap {
namespace pipeline {

/* Wake target process safely via ExecHostRuntimeOps::wake_process_by_pid(pid). */
void WakeProcessByPid(pid_t pid);

/* A published task belongs to the shared ready queue, not to an executor.
 * task_index identifies its logical work/result index; any idle process may
 * claim the descriptor and execute the complete task. No C++ pointer is shared. */
struct TaskDescriptor {
	uint32_t pipeline_id;
	uint32_t event_id;
	uint32_t partition_id;
	uint32_t task_index;
	uint16_t stage_op_idx;
	uint16_t generation;
	uint8_t  action;       /* EventAction */
	uint8_t  op_work_kind; /* operator-owned work tag for OPERATOR_WORK */
	uint8_t  stage_role;   /* EventStageRole */
	uint8_t  flags;
};
static_assert(sizeof(TaskDescriptor) == 24, "TaskDescriptor must stay POD/24B");

struct DsmTaskQueueCell {
	YaapAtomicU64  sequence;
	TaskDescriptor desc;
};

/* One global bounded ready queue. Workers publish and claim tasks. Per-cell sequence publication/reclamation
 * and cursor CAS make a claim exclusive without binding tasks to process IDs. */
class DsmTaskQueue {
public:
	/* workers only sizes the wake registry.
	 * Capacity applies to the entire queue, independently of executor count. */
	static size_t EstimateSize(uint32_t capacity, uint32_t workers = 1);
	static DsmTaskQueue *InitInPlace(void *buffer, uint32_t capacity, uint32_t workers = 1);
	static DsmTaskQueue *AttachInPlace(void *buffer);

	bool TryPush(const TaskDescriptor &desc, bool notify = true);
	bool TryPop(TaskDescriptor *out);
	bool HasPendingTasks() const;

	/* Register ready worker PIDs before publishing tasks.
	 * There is no task-index-to-PID mapping. */
	void RegisterWorkerPids(const pid_t *pids, uint32_t count);
	void EnableSleepTracking();
	void SetWorkerSleeping(uint32_t worker_index, bool sleeping);
	void WakeRegisteredWorkers();
	void WakeIdleWorkers(uint32_t max_to_wake);
	uint32_t Capacity() const { return capacity_; }

private:
	uint32_t      capacity_;
	uint32_t      workers_;
	uint32_t      worker_pid_count_;
	YaapAtomicU32 sleep_tracking_enabled_;
	YaapAtomicU32 sleeping_count_;
	YaapAtomicU32 wake_cursor_;
	YaapAtomicU64 enqueue_pos_;
	YaapAtomicU64 dequeue_pos_;

	pid_t *WorkerPids();
	YaapAtomicU32 *WorkerSleepingFlags();
	DsmTaskQueueCell *Cells();
};

}  // namespace pipeline
}  // namespace pg_yaap
