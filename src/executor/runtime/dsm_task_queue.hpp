#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include <sys/types.h>
}

struct PGPROC;

namespace pg_yaap {
namespace pipeline {

/* Wake target process in O(1) without ProcArrayLock when cached_proc still matches
 * pid (falling back to BackendPidGetProc only if uncached or mismatched). */
void WakeProcessCached(pid_t pid, struct PGPROC *cached_proc);

enum class TaskKind : uint8_t { RUN = 1, COMBINE = 2, FINALIZE = 3 };

enum class RunSubKind : uint8_t {
    STREAM_SOURCE = 0,
    OP_PREPARE = 1,
    OP_DRAIN = 2,
};

/* A published task belongs to the shared ready queue, not to an executor.
 * task_index identifies its logical partial/result slot; any idle process may
 * claim the descriptor and execute the complete task. No C++ pointer is shared. */
struct TaskDescriptor {
    uint32_t pipeline_id;
    uint32_t event_id;
    uint32_t partition_id;
    uint32_t task_index;
    uint8_t kind;
    uint8_t sub_kind;
    uint8_t stage_op;
    uint8_t pad_;
};
static_assert(sizeof(TaskDescriptor) == 20, "TaskDescriptor must stay POD/20B");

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
