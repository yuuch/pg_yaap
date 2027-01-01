#include "runtime/dsm_task_queue.hpp"

#include "common/exec_host_runtime.hpp"

#include <algorithm>

namespace pg_yaap {
namespace pipeline {

void
WakeProcessByPid(pid_t pid)
{
	if (pid <= 0)
		return;
	GetExecHostRuntimeOps().wake_process_by_pid(pid);
}

size_t
DsmTaskQueue::EstimateSize(uint32_t capacity, uint32_t workers)
{
	YAAP_ASSERT(capacity >= 2 && (capacity & (capacity - 1)) == 0);
	return YaapAlignToMax(sizeof(DsmTaskQueue)) +
		YaapAlignToMax(sizeof(pid_t) * static_cast<size_t>(workers)) +
		YaapAlignToMax(sizeof(YaapAtomicU32) * static_cast<size_t>(workers)) +
		sizeof(DsmTaskQueueCell) * capacity;
}

pid_t *
DsmTaskQueue::WorkerPids()
{
	return reinterpret_cast<pid_t *>(
		reinterpret_cast<char *>(this) + YaapAlignToMax(sizeof(DsmTaskQueue)));
}

YaapAtomicU32 *
DsmTaskQueue::WorkerSleepingFlags()
{
	return reinterpret_cast<YaapAtomicU32 *>(
		reinterpret_cast<char *>(WorkerPids()) +
		YaapAlignToMax(sizeof(pid_t) * static_cast<size_t>(workers_)));
}

DsmTaskQueueCell *
DsmTaskQueue::Cells()
{
	return reinterpret_cast<DsmTaskQueueCell *>(
		reinterpret_cast<char *>(WorkerSleepingFlags()) +
		YaapAlignToMax(sizeof(YaapAtomicU32) * static_cast<size_t>(workers_)));
}

DsmTaskQueue *
DsmTaskQueue::InitInPlace(void *buffer, uint32_t capacity, uint32_t workers)
{
	YAAP_ASSERT(buffer != nullptr);
	YAAP_ASSERT(capacity >= 2 && (capacity & (capacity - 1)) == 0);
	auto *q = static_cast<DsmTaskQueue *>(buffer);
	q->capacity_ = capacity;
	q->workers_ = workers;
	q->worker_pid_count_ = 0;
	YaapAtomicInit(&q->sleep_tracking_enabled_, 0);
	YaapAtomicInit(&q->sleeping_count_, 0);
	YaapAtomicInit(&q->wake_cursor_, 0);
	YaapAtomicInit(&q->enqueue_pos_, 0);
	YaapAtomicInit(&q->dequeue_pos_, 0);
	for (uint32_t i = 0; i < capacity; ++i)
		YaapAtomicInit(&q->Cells()[i].sequence, i);
	for (uint32_t i = 0; i < workers; ++i)
	{
		q->WorkerPids()[i] = 0;
		YaapAtomicInit(&q->WorkerSleepingFlags()[i], 0);
	}
	return q;
}

DsmTaskQueue *
DsmTaskQueue::AttachInPlace(void *buffer)
{
	YAAP_ASSERT(buffer != nullptr);
	auto *q = static_cast<DsmTaskQueue *>(buffer);
	YAAP_ASSERT(q->capacity_ >= 2 && (q->capacity_ & (q->capacity_ - 1)) == 0);
	return q;
}

void
DsmTaskQueue::RegisterWorkerPids(const pid_t *pids, uint32_t count)
{
	YAAP_ASSERT(count > 0 && count <= workers_);
	worker_pid_count_ = count;
	for (uint32_t i = 0; i < count; ++i)
		WorkerPids()[i] = pids[i];
}

void
DsmTaskQueue::EnableSleepTracking()
{
	YaapAtomicWriteMembarrier(&sleep_tracking_enabled_, 1);
}

void
DsmTaskQueue::SetWorkerSleeping(uint32_t worker_index, bool sleeping)
{
	if (worker_index >= workers_)
		return;
	YaapAtomicU32 &flag = WorkerSleepingFlags()[worker_index];
	if (sleeping)
	{
		uint32_t expected = 0;
		if (YaapAtomicCompareExchange(&flag, &expected, 1))
			YaapAtomicFetchAdd(&sleeping_count_, 1);
		/* Full StoreLoad barrier so any caller recheck of queue/scheduler state
		 * observes publications that preceded a concurrent WakeIdleWorkers(). */
		YaapMemoryBarrier();
	}
	else
	{
		uint32_t expected = 1;
		if (YaapAtomicCompareExchange(&flag, &expected, 0))
			YaapAtomicFetchSub(&sleeping_count_, 1);
	}
}

void
DsmTaskQueue::WakeRegisteredWorkers()
{
	for (uint32_t i = 0; i < worker_pid_count_; ++i)
		WakeProcessByPid(WorkerPids()[i]);
}

void
DsmTaskQueue::WakeIdleWorkers(uint32_t max_to_wake)
{
	if (max_to_wake == 0 || worker_pid_count_ == 0)
		return;
	YaapMemoryBarrier();
	if (YaapAtomicRead(&sleep_tracking_enabled_) == 0)
	{
		const uint32_t limit = std::min(max_to_wake, worker_pid_count_);
		const uint32_t start = YaapAtomicFetchAdd(&wake_cursor_, limit);
		for (uint32_t i = 0; i < limit; ++i)
		{
			const uint32_t idx = (start + i) % worker_pid_count_;
			WakeProcessByPid(WorkerPids()[idx]);
		}
		return;
	}
	if (YaapAtomicRead(&sleeping_count_) == 0)
		return;
	const uint32_t start = YaapAtomicFetchAdd(&wake_cursor_, 1);
	uint32_t woken = 0;
	for (uint32_t step = 0; step < worker_pid_count_ && woken < max_to_wake; ++step)
	{
		if (YaapAtomicRead(&sleeping_count_) == 0)
			break;
		const uint32_t idx = (start + step) % worker_pid_count_;
		uint32_t expected = 1;
		if (YaapAtomicCompareExchange(&WorkerSleepingFlags()[idx], &expected, 0))
		{
			YaapAtomicFetchSub(&sleeping_count_, 1);
			WakeProcessByPid(WorkerPids()[idx]);
			++woken;
		}
	}
}

bool
DsmTaskQueue::HasPendingTasks() const
{
	const uint64_t enq = YaapAtomicReadMembarrier(&enqueue_pos_);
	const uint64_t deq = YaapAtomicReadMembarrier(&dequeue_pos_);
	return static_cast<int64_t>(enq - deq) > 0;
}

bool
DsmTaskQueue::TryPush(const TaskDescriptor &desc, bool notify)
{
	uint64_t pos = YaapAtomicRead(&enqueue_pos_);
	for (;;)
	{
		DsmTaskQueueCell &cell = Cells()[pos & (capacity_ - 1)];
		const uint64_t sequence = YaapAtomicReadMembarrier(&cell.sequence);
		const int64_t difference = static_cast<int64_t>(sequence - pos);
		if (difference == 0)
		{
			if (YaapAtomicCompareExchange(&enqueue_pos_, &pos, pos + 1))
			{
				cell.desc = desc;
				/* Publish only after the complete non-atomic descriptor. */
				YaapAtomicWriteMembarrier(&cell.sequence, pos + 1);
				if (notify)
					WakeRegisteredWorkers();
				return true;
			}
		}
		else if (difference < 0)
		{
			return false;
		}
		else
		{
			pos = YaapAtomicRead(&enqueue_pos_);
		}
	}
}

bool
DsmTaskQueue::TryPop(TaskDescriptor *out)
{
	YAAP_ASSERT(out != nullptr);
	uint64_t pos = YaapAtomicRead(&dequeue_pos_);
	for (;;)
	{
		DsmTaskQueueCell &cell = Cells()[pos & (capacity_ - 1)];
		const uint64_t sequence = YaapAtomicReadMembarrier(&cell.sequence);
		const int64_t difference = static_cast<int64_t>(sequence - (pos + 1));
		if (difference == 0)
		{
			if (YaapAtomicCompareExchange(&dequeue_pos_, &pos, pos + 1))
			{
				*out = cell.desc;
				/* Reclaim after every descriptor read, so a producer cannot
				 * overwrite a slot while its consumer still copies it. */
				YaapAtomicWriteMembarrier(&cell.sequence, pos + capacity_);
				return true;
			}
		}
		else if (difference < 0)
		{
			return false;
		}
		else
		{
			pos = YaapAtomicRead(&dequeue_pos_);
		}
	}
}

}  // namespace pipeline
}  // namespace pg_yaap
