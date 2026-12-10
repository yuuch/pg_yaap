#include "runtime/dsm_task_queue.hpp"

extern "C" {
#include "storage/latch.h"
#include "storage/proc.h"
#include "storage/procarray.h"
}

#include <algorithm>

namespace pg_yaap {
namespace pipeline {

void WakeProcessCached(pid_t pid, PGPROC *cached_proc)
{
    if (pid == 0)
        return;
    /* PGPROC array lives in Postmaster fixed main shared memory inherited at
     * identical virtual addresses by leader and all BackgroundWorkers. Verify
     * cached_proc->pid == pid to guard against slot recycling if a worker died. */
    if (cached_proc != nullptr && cached_proc->pid == pid) {
        SetLatch(&cached_proc->procLatch);
        return;
    }
    PGPROC *proc = BackendPidGetProc(pid);
    if (proc != nullptr)
        SetLatch(&proc->procLatch);
}

size_t DsmTaskQueue::EstimateSize(uint32_t capacity, uint32_t workers)
{
    Assert(capacity >= 2 && (capacity & (capacity - 1)) == 0);
    return MAXALIGN(sizeof(DsmTaskQueue)) +
        MAXALIGN(sizeof(pid_t) * static_cast<size_t>(workers)) +
        MAXALIGN(sizeof(PGPROC *) * static_cast<size_t>(workers)) +
        MAXALIGN(sizeof(pg_atomic_uint32) * static_cast<size_t>(workers)) +
        sizeof(DsmTaskQueueCell) * capacity;
}

pid_t *DsmTaskQueue::WorkerPids()
{
    return reinterpret_cast<pid_t *>(
        reinterpret_cast<char *>(this) + MAXALIGN(sizeof(DsmTaskQueue)));
}

PGPROC **DsmTaskQueue::WorkerProcs()
{
    return reinterpret_cast<PGPROC **>(
        reinterpret_cast<char *>(WorkerPids()) +
        MAXALIGN(sizeof(pid_t) * static_cast<size_t>(workers_)));
}

pg_atomic_uint32 *DsmTaskQueue::WorkerSleepingFlags()
{
    return reinterpret_cast<pg_atomic_uint32 *>(
        reinterpret_cast<char *>(WorkerProcs()) +
        MAXALIGN(sizeof(PGPROC *) * static_cast<size_t>(workers_)));
}

DsmTaskQueueCell *DsmTaskQueue::Cells()
{
    return reinterpret_cast<DsmTaskQueueCell *>(
        reinterpret_cast<char *>(WorkerSleepingFlags()) +
        MAXALIGN(sizeof(pg_atomic_uint32) * static_cast<size_t>(workers_)));
}

DsmTaskQueue *DsmTaskQueue::InitInPlace(void *buffer, uint32_t capacity, uint32_t workers)
{
    Assert(buffer != nullptr);
    Assert(capacity >= 2 && (capacity & (capacity - 1)) == 0);
    auto *q = static_cast<DsmTaskQueue *>(buffer);
    q->capacity_ = capacity;
    q->workers_ = workers;
    q->worker_pid_count_ = 0;
    pg_atomic_init_u32(&q->sleep_tracking_enabled_, 0);
    pg_atomic_init_u32(&q->sleeping_count_, 0);
    pg_atomic_init_u32(&q->wake_cursor_, 0);
    pg_atomic_init_u64(&q->enqueue_pos_, 0);
    pg_atomic_init_u64(&q->dequeue_pos_, 0);
    for (uint32_t i = 0; i < capacity; ++i)
        pg_atomic_init_u64(&q->Cells()[i].sequence, i);
    for (uint32_t i = 0; i < workers; ++i) {
        q->WorkerPids()[i] = 0;
        q->WorkerProcs()[i] = nullptr;
        pg_atomic_init_u32(&q->WorkerSleepingFlags()[i], 0);
    }
    return q;
}

DsmTaskQueue *DsmTaskQueue::AttachInPlace(void *buffer)
{
    Assert(buffer != nullptr);
    auto *q = static_cast<DsmTaskQueue *>(buffer);
    Assert(q->capacity_ >= 2 && (q->capacity_ & (q->capacity_ - 1)) == 0);
    return q;
}

void DsmTaskQueue::RegisterWorkerPids(const pid_t *pids, uint32 count)
{
    Assert(count > 0 && count <= workers_);
    worker_pid_count_ = count;
    for (uint32_t i = 0; i < count; ++i) {
        WorkerPids()[i] = pids[i];
        WorkerProcs()[i] = (pids[i] != 0) ? BackendPidGetProc(pids[i]) : nullptr;
    }
}

void DsmTaskQueue::EnableSleepTracking()
{
    pg_atomic_write_membarrier_u32(&sleep_tracking_enabled_, 1);
}

void DsmTaskQueue::SetWorkerSleeping(uint32_t worker_index, bool sleeping)
{
    if (worker_index >= workers_)
        return;
    pg_atomic_uint32 &flag = WorkerSleepingFlags()[worker_index];
    if (sleeping) {
        uint32_t expected = 0;
        if (pg_atomic_compare_exchange_u32(&flag, &expected, 1))
            pg_atomic_fetch_add_u32(&sleeping_count_, 1);
        /* Full StoreLoad barrier so any caller recheck of queue/scheduler state
         * observes publications that preceded a concurrent WakeIdleWorkers(). */
        pg_memory_barrier();
    } else {
        uint32_t expected = 1;
        if (pg_atomic_compare_exchange_u32(&flag, &expected, 0))
            pg_atomic_fetch_sub_u32(&sleeping_count_, 1);
    }
}

void DsmTaskQueue::WakeRegisteredWorkers()
{
    for (uint32_t i = 0; i < worker_pid_count_; ++i)
        WakeProcessCached(WorkerPids()[i], WorkerProcs()[i]);
}

void DsmTaskQueue::WakeIdleWorkers(uint32_t max_to_wake)
{
    if (max_to_wake == 0 || worker_pid_count_ == 0)
        return;
    pg_memory_barrier();
    if (pg_atomic_read_u32(&sleep_tracking_enabled_) == 0) {
        const uint32_t limit = std::min(max_to_wake, worker_pid_count_);
        const uint32_t start = pg_atomic_fetch_add_u32(&wake_cursor_, limit);
        for (uint32_t i = 0; i < limit; ++i) {
            const uint32_t idx = (start + i) % worker_pid_count_;
            WakeProcessCached(WorkerPids()[idx], WorkerProcs()[idx]);
        }
        return;
    }
    if (pg_atomic_read_u32(&sleeping_count_) == 0)
        return;
    const uint32_t start = pg_atomic_fetch_add_u32(&wake_cursor_, 1);
    uint32_t woken = 0;
    for (uint32_t step = 0; step < worker_pid_count_ && woken < max_to_wake; ++step) {
        if (pg_atomic_read_u32(&sleeping_count_) == 0)
            break;
        const uint32_t idx = (start + step) % worker_pid_count_;
        uint32_t expected = 1;
        if (pg_atomic_compare_exchange_u32(&WorkerSleepingFlags()[idx], &expected, 0)) {
            pg_atomic_fetch_sub_u32(&sleeping_count_, 1);
            WakeProcessCached(WorkerPids()[idx], WorkerProcs()[idx]);
            ++woken;
        }
    }
}

bool DsmTaskQueue::HasPendingTasks() const
{
    const uint64_t enq = pg_atomic_read_membarrier_u64(
        const_cast<pg_atomic_uint64 *>(&enqueue_pos_));
    const uint64_t deq = pg_atomic_read_membarrier_u64(
        const_cast<pg_atomic_uint64 *>(&dequeue_pos_));
    return static_cast<int64_t>(enq - deq) > 0;
}

bool DsmTaskQueue::TryPush(const TaskDescriptor &desc, bool notify)
{
    uint64_t pos = pg_atomic_read_u64(&enqueue_pos_);
    for (;;) {
        DsmTaskQueueCell &cell = Cells()[pos & (capacity_ - 1)];
        const uint64_t sequence = pg_atomic_read_membarrier_u64(&cell.sequence);
        const int64_t difference = static_cast<int64_t>(sequence - pos);
        if (difference == 0) {
            if (pg_atomic_compare_exchange_u64(&enqueue_pos_, &pos, pos + 1)) {
                cell.desc = desc;
                /* Publish only after the complete non-atomic descriptor.
                 * Ordinary pg_atomic_write_u64 has no release semantics. */
                pg_atomic_write_membarrier_u64(&cell.sequence, pos + 1);
                // Every idle executor is eligible; task_index is not affinity.
                if (notify)
                    WakeRegisteredWorkers();
                return true;
            }
        } else if (difference < 0) {
            return false;
        } else {
            pos = pg_atomic_read_u64(&enqueue_pos_);
        }
    }
}

bool DsmTaskQueue::TryPop(TaskDescriptor *out)
{
    Assert(out != nullptr);
    uint64_t pos = pg_atomic_read_u64(&dequeue_pos_);
    for (;;) {
        DsmTaskQueueCell &cell = Cells()[pos & (capacity_ - 1)];
        const uint64_t sequence = pg_atomic_read_membarrier_u64(&cell.sequence);
        const int64_t difference = static_cast<int64_t>(sequence - (pos + 1));
        if (difference == 0) {
            if (pg_atomic_compare_exchange_u64(&dequeue_pos_, &pos, pos + 1)) {
                *out = cell.desc;
                /* Reclaim after every descriptor read, so a producer cannot
                 * overwrite a slot while its consumer still copies it. */
                pg_atomic_write_membarrier_u64(&cell.sequence, pos + capacity_);
                return true;
            }
        } else if (difference < 0) {
            return false;
        } else {
            pos = pg_atomic_read_u64(&dequeue_pos_);
        }
    }
}

} // namespace pipeline
} // namespace pg_yaap
