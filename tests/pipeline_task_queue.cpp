/* Exercise the production global DSM queue with lock-free shared-memory atomics
 * and forked consumer processes without any PostgreSQL headers or libraries. */
#include "common/exec_host_runtime.hpp"
#include "runtime/dsm_task_queue.hpp"

#include <cassert>
#include <cstdlib>
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

using pg_yaap::YaapAlignToMax;
using pg_yaap::YaapAtomicCompareExchange;
using pg_yaap::YaapAtomicFetchAdd;
using pg_yaap::YaapAtomicInit;
using pg_yaap::YaapAtomicRead;
using pg_yaap::YaapAtomicReadMembarrier;
using pg_yaap::YaapAtomicU32;
using pg_yaap::YaapAtomicU64;
using pg_yaap::YaapAtomicWriteMembarrier;
using namespace pg_yaap::pipeline;

static bool process_alive[3] = {true, true, true};
static int wake_count[3];
static YaapAtomicU32 *g_shared_latches = nullptr;

static void
MockWakeProcessByPid(pid_t pid) noexcept
{
	if (pid >= 11 && pid <= 13 && process_alive[pid - 11])
	{
		const int idx = static_cast<int>(pid - 11);
		++wake_count[idx];
		if (g_shared_latches != nullptr)
			YaapAtomicWriteMembarrier(&g_shared_latches[idx], 1);
	}
}

static TaskDescriptor
descriptor(uint32_t slot, uint32_t n)
{
	TaskDescriptor d{};
	d.task_index = slot;
	d.pipeline_id = n;
	d.event_id = n ^ 0xa5a5a5a5u;
	d.partition_id = ~n;
	d.action = static_cast<uint8_t>(EventAction::PIPELINE_RUN);
	return d;
}

static void
wait_ok(pid_t child)
{
	int status;
	assert(waitpid(child, &status, 0) == child);
	assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

int
main()
{
	alarm(30);
	{
		pg_yaap::ExecHostRuntimeOps ops{};
		ops.wake_process_by_pid = MockWakeProcessByPid;
		pg_yaap::RegisterExecHostRuntimeOps(ops);
	}
	const size_t bytes = DsmTaskQueue::EstimateSize(2, 2);
	void *mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
	                 MAP_SHARED | MAP_ANON, -1, 0);
	assert(mem != MAP_FAILED);
	auto *q = DsmTaskQueue::InitInPlace(mem, 2, 2);
	TaskDescriptor out{};
	const pid_t pids[] = {11, 12};
	q->RegisterWorkerPids(pids, 2);
	assert(q->TryPush(descriptor(9000, 9)));
	assert(wake_count[0] == 1 && wake_count[1] == 1 && wake_count[2] == 0);
	process_alive[0] = false;
	WakeProcessByPid(0);
	WakeProcessByPid(11);
	WakeProcessByPid(9999);
	assert(wake_count[0] == 1 && wake_count[1] == 1 && wake_count[2] == 0);
	q->WakeRegisteredWorkers();
	assert(wake_count[0] == 1 && wake_count[1] == 2 && wake_count[2] == 0);
	process_alive[0] = true;
	assert(q->TryPop(&out) && out.pipeline_id == 9 && out.task_index == 9000);
	assert(wake_count[0] == 1 && wake_count[1] == 2 && wake_count[2] == 0);
	const pid_t no_pids[] = {0, 0};
	q->RegisterWorkerPids(no_pids, 2);

	assert(!q->TryPop(&out));
	assert(q->TryPush(descriptor(0, 1)));
	assert(q->TryPush(descriptor(127, 2)));
	assert(!q->TryPush(descriptor(9, 3)));
	pid_t idle_consumer = fork();
	assert(idle_consumer >= 0);
	if (idle_consumer == 0)
	{
		auto *attached = DsmTaskQueue::AttachInPlace(mem);
		assert(attached->TryPop(&out) && out.pipeline_id == 1 && out.task_index == 0);
		assert(attached->TryPop(&out) && out.pipeline_id == 2 && out.task_index == 127);
		assert(!attached->TryPop(&out));
		_exit(0);
	}
	wait_ok(idle_consumer);
	assert(q->TryPush(descriptor(99, 3)));
	assert(q->TryPop(&out) && out.pipeline_id == 3);

	constexpr uint32_t count = 600000;
	struct Stats {
		YaapAtomicU32 consumed;
		YaapAtomicU64 checksum;
	};
	const size_t stats_bytes = YaapAlignToMax(sizeof(Stats)) + sizeof(YaapAtomicU32) * count;
	auto *stats = static_cast<Stats *>(mmap(nullptr, stats_bytes,
	                                        PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0));
	assert(stats != MAP_FAILED);
	auto *seen = reinterpret_cast<YaapAtomicU32 *>(
		reinterpret_cast<char *>(stats) + YaapAlignToMax(sizeof(Stats)));
	YaapAtomicInit(&stats->consumed, 0);
	YaapAtomicInit(&stats->checksum, 0);
	for (uint32_t i = 0; i < count; ++i)
		YaapAtomicInit(&seen[i], 0);

	pid_t children[3];
	for (int consumer = 0; consumer < 3; ++consumer)
	{
		children[consumer] = fork();
		assert(children[consumer] >= 0);
		if (children[consumer] == 0)
		{
			auto *attached = DsmTaskQueue::AttachInPlace(mem);
			for (;;)
			{
				while (!attached->TryPop(&out))
					sched_yield();
				if (out.pipeline_id == UINT32_MAX)
					break;
				const uint32_t i = out.pipeline_id;
				assert(i < count && out.task_index == i % 257);
				assert(out.event_id == (i ^ 0xa5a5a5a5u));
				assert(out.partition_id == ~i && out.action == uint8_t(EventAction::PIPELINE_RUN));
				uint32_t expected = 0;
				assert(YaapAtomicCompareExchange(&seen[i], &expected, 1));
				YaapAtomicFetchAdd(&stats->consumed, 1);
				YaapAtomicFetchAdd(&stats->checksum, i);
			}
			_exit(0);
		}
	}
	for (uint32_t i = 0; i < count; ++i)
		while (!q->TryPush(descriptor(i % 257, i)))
			sched_yield();
	for (int i = 0; i < 3; ++i)
		while (!q->TryPush(descriptor(0, UINT32_MAX)))
			sched_yield();
	for (pid_t child : children)
		wait_ok(child);
	assert(YaapAtomicRead(&stats->consumed) == count);
	assert(YaapAtomicRead(&stats->checksum) == static_cast<uint64_t>(count) * (count - 1) / 2);
	for (uint32_t i = 0; i < count; ++i)
		assert(YaapAtomicRead(&seen[i]) == 1);
	assert(munmap(stats, stats_bytes) == 0);
	assert(munmap(mem, bytes) == 0);

	const size_t many_bytes = DsmTaskQueue::EstimateSize(2, 128);
	mem = mmap(nullptr, many_bytes, PROT_READ | PROT_WRITE,
	           MAP_SHARED | MAP_ANON, -1, 0);
	assert(mem != MAP_FAILED);
	q = DsmTaskQueue::InitInPlace(mem, 2, 128);
	pid_t many_pids[128]{};
	many_pids[127] = 13;
	const int before_wake = wake_count[2];
	q->RegisterWorkerPids(many_pids, 128);
	assert(q->TryPush(descriptor(1000000, 1)));
	assert(wake_count[2] == before_wake + 1);
	assert(q->TryPop(&out) && out.pipeline_id == 1 && out.task_index == 1000000);
	assert(wake_count[2] == before_wake + 1);

	q->EnableSleepTracking();
	const pid_t track_pids[] = {11, 12, 13};
	q->RegisterWorkerPids(track_pids, 3);
	const int w0 = wake_count[0], w1 = wake_count[1], w2 = wake_count[2];
	assert(q->TryPush(descriptor(1, 42), false));
	q->WakeIdleWorkers(3);
	assert(wake_count[0] == w0 && wake_count[1] == w1 && wake_count[2] == w2);
	q->SetWorkerSleeping(1, true);
	q->SetWorkerSleeping(2, true);
	q->WakeIdleWorkers(1);
	assert(wake_count[0] == w0);
	assert((wake_count[1] - w1) + (wake_count[2] - w2) == 1);
	q->WakeIdleWorkers(4);
	assert(wake_count[1] == w1 + 1 && wake_count[2] == w2 + 1);
	assert(q->TryPop(&out) && out.pipeline_id == 42);

	assert(munmap(mem, many_bytes) == 0);

	constexpr uint32_t race_count = 30000;
	struct RaceShared {
		YaapAtomicU32 latches[3];
		YaapAtomicU32 consumed;
		YaapAtomicU64 checksum;
	};
	const size_t q_race_bytes = DsmTaskQueue::EstimateSize(64, 3);
	const size_t race_total_bytes = YaapAlignToMax(q_race_bytes) +
		YaapAlignToMax(sizeof(RaceShared)) +
		sizeof(YaapAtomicU32) * race_count;
	void *race_mem = mmap(nullptr, race_total_bytes, PROT_READ | PROT_WRITE,
	                      MAP_SHARED | MAP_ANON, -1, 0);
	assert(race_mem != MAP_FAILED);
	auto *q_race = DsmTaskQueue::InitInPlace(race_mem, 64, 3);
	auto *race_shared = reinterpret_cast<RaceShared *>(
		static_cast<char *>(race_mem) + YaapAlignToMax(q_race_bytes));
	auto *seen_race = reinterpret_cast<YaapAtomicU32 *>(
		reinterpret_cast<char *>(race_shared) + YaapAlignToMax(sizeof(RaceShared)));
	for (int i = 0; i < 3; ++i)
		YaapAtomicInit(&race_shared->latches[i], 0);
	YaapAtomicInit(&race_shared->consumed, 0);
	YaapAtomicInit(&race_shared->checksum, 0);
	for (uint32_t i = 0; i < race_count; ++i)
		YaapAtomicInit(&seen_race[i], 0);

	g_shared_latches = race_shared->latches;
	const pid_t race_pids[] = {11, 12, 13};
	q_race->RegisterWorkerPids(race_pids, 3);
	q_race->EnableSleepTracking();

	pid_t race_kids[3];
	for (int consumer = 0; consumer < 3; ++consumer)
	{
		race_kids[consumer] = fork();
		assert(race_kids[consumer] >= 0);
		if (race_kids[consumer] == 0)
		{
			auto *attached = DsmTaskQueue::AttachInPlace(race_mem);
			TaskDescriptor popped{};
			for (;;)
			{
				YaapAtomicWriteMembarrier(&race_shared->latches[consumer], 0);
				if (attached->TryPop(&popped))
				{
					if (popped.pipeline_id == UINT32_MAX)
					{
						attached->WakeRegisteredWorkers();
						break;
					}
					const uint32_t id = popped.pipeline_id;
					assert(id < race_count);
					uint32_t exp = 0;
					assert(YaapAtomicCompareExchange(&seen_race[id], &exp, 1));
					YaapAtomicFetchAdd(&race_shared->checksum, id);
					YaapAtomicFetchAdd(&race_shared->consumed, 1);
					continue;
				}
				attached->SetWorkerSleeping(static_cast<uint32_t>(consumer), true);
				if (attached->HasPendingTasks())
				{
					attached->SetWorkerSleeping(static_cast<uint32_t>(consumer), false);
					continue;
				}
				while (YaapAtomicReadMembarrier(&race_shared->latches[consumer]) == 0)
					sched_yield();
				attached->SetWorkerSleeping(static_cast<uint32_t>(consumer), false);
			}
			_exit(0);
		}
	}

	for (uint32_t i = 0; i < race_count; ++i)
	{
		if ((i & 3u) == 0)
		{
			while (YaapAtomicRead(&race_shared->consumed) < i)
				sched_yield();
		}
		while (!q_race->TryPush(descriptor(i & 63u, i), false))
			sched_yield();
		q_race->WakeIdleWorkers(1);
	}
	while (YaapAtomicRead(&race_shared->consumed) < race_count)
		sched_yield();
	for (int i = 0; i < 3; ++i)
	{
		while (!q_race->TryPush(descriptor(0, UINT32_MAX), false))
			sched_yield();
		q_race->WakeRegisteredWorkers();
	}
	for (pid_t kid : race_kids)
		wait_ok(kid);
	g_shared_latches = nullptr;

	assert(YaapAtomicRead(&race_shared->consumed) == race_count);
	assert(YaapAtomicRead(&race_shared->checksum) ==
	       static_cast<uint64_t>(race_count) * (race_count - 1) / 2);
	assert(munmap(race_mem, race_total_bytes) == 0);
	return 0;
}
