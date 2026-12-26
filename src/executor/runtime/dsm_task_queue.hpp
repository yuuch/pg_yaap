#pragma once

#include <cstddef>
#include <cstdint>

#include "postgres/compat/pg_yaap_postgres.h"

extern "C" {
#include "port/atomics.h"
#include <sys/types.h>
}

struct PGPROC;

namespace pg_yaap {
namespace pipeline {

/* Wake target process in O(1) without ProcArrayLock when cached_proc still matches
 * pid (falling back to BackendPidGetProc only if uncached or mismatched). */
void WakeProcessCached(pid_t pid, struct PGPROC *cached_proc);

/* Generic EventAction shared by EventSpec, EventShmState, and TaskDescriptor.
 * Keep this set small and operator-agnostic; algorithm-internal phases belong
 * to operator state, never to the global scheduler action enum. */
enum class EventAction : uint8_t {
    PIPELINE_RUN  = 1,
    OPERATOR_WORK = 2,
    SINK_COMBINE  = 3,
    SINK_FINALIZE = 4,
    BARRIER       = 5,
};

enum class EventStageRole : uint8_t {
    SOURCE = 0,
    MID_OP = 1,
    SINK   = 2,
};

inline constexpr const char *
EventActionName(EventAction action) noexcept
{
    switch (action) {
        case EventAction::PIPELINE_RUN:  return "RUN";
        case EventAction::OPERATOR_WORK: return "OP_WORK";
        case EventAction::SINK_COMBINE:  return "COMBINE";
        case EventAction::SINK_FINALIZE: return "FINALIZE";
        case EventAction::BARRIER:       return "BARRIER";
    }
    return "TASK";
}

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
    pg_atomic_uint64 sequence;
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

    /* Register ready worker PIDs (and cache fixed-shmem PGPROC* pointers once)
     * before publishing tasks. There is no task-index-to-PID mapping. */
    void RegisterWorkerPids(const pid_t *pids, uint32 count);
    void EnableSleepTracking();
    void SetWorkerSleeping(uint32_t worker_index, bool sleeping);
    void WakeRegisteredWorkers();
    void WakeIdleWorkers(uint32_t max_to_wake);
    uint32_t Capacity() const { return capacity_; }
    uint32_t WorkerCount() const { return workers_; }

private:
    uint32_t capacity_;
    uint32_t workers_;
    uint32_t worker_pid_count_;
    pg_atomic_uint32 sleep_tracking_enabled_;
    pg_atomic_uint32 sleeping_count_;
    pg_atomic_uint32 wake_cursor_;
    pg_atomic_uint64 enqueue_pos_;
    pg_atomic_uint64 dequeue_pos_;

    pid_t *WorkerPids();
    struct PGPROC **WorkerProcs();
    pg_atomic_uint32 *WorkerSleepingFlags();
    DsmTaskQueueCell *Cells();
};

} // namespace pipeline
} // namespace pg_yaap
