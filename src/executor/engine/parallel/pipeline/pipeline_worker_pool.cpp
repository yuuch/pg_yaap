#include "parallel/pipeline/pipeline_worker_pool.hpp"

extern "C" {
#include "miscadmin.h"
#include "storage/dsm_registry.h"
#include "storage/ipc.h"
#include "storage/latch.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "utils/elog.h"
#include "utils/wait_event.h"
}

#include <cstdio>
#include <cstring>
#include <signal.h>

namespace pg_yaap {
namespace pipeline {

namespace {

void
InitYaapWorkerPoolShared(void *ptr)
{
	auto *pool = static_cast<YaapWorkerPoolShared *>(ptr);
	std::memset(pool, 0, sizeof(YaapWorkerPoolShared));
	pool->magic = YAAP_WORKER_POOL_MAGIC;
	SpinLockInit(&pool->mutex);
	pg_atomic_init_u64(&pool->next_epoch, 0);
	for (uint32_t i = 0; i < MAX_YAAP_POOL_SLOTS; ++i)
	{
		pg_atomic_init_u32(&pool->slots[i].state, YAAP_POOL_EMPTY);
		pg_atomic_init_u64(&pool->slots[i].done_epoch, 0);
		pg_atomic_init_u32(&pool->slots[i].terminate_flag, 0);
	}
}

void
ClearSlotLocked(YaapWorkerPoolSlot &slot)
{
	pg_atomic_write_u32(&slot.state, YAAP_POOL_EMPTY);
	slot.db_oid = InvalidOid;
	slot.library_path[0] = '\0';
	slot.worker_pid = 0;
	slot.leader_pid = 0;
	slot.query_dsm_handle = DSM_HANDLE_INVALID;
	slot.query_worker_index = 0;
	slot.dispatch_epoch = 0;
	pg_atomic_write_u32(&slot.terminate_flag, 0);
}

void
ReapDeadSlotsLocked(YaapWorkerPoolShared *pool)
{
	for (uint32_t i = 0; i < MAX_YAAP_POOL_SLOTS; ++i)
	{
		YaapWorkerPoolSlot &slot = pool->slots[i];
		const uint32_t st = pg_atomic_read_u32(&slot.state);
		if (st == YAAP_POOL_EMPTY || st == YAAP_POOL_STARTING)
			continue;
		if (slot.worker_pid <= 0 || BackendPidGetProc(slot.worker_pid) == nullptr)
			ClearSlotLocked(slot);
	}
}

}  /* namespace */

YaapWorkerPoolShared *
GetYaapWorkerPoolShared()
{
	bool found = false;
	auto *pool = static_cast<YaapWorkerPoolShared *>(
		GetNamedDSMSegment("pg_yaap_worker_pool_v1",
						   sizeof(YaapWorkerPoolShared),
						   InitYaapWorkerPoolShared,
						   &found));
	return pool;
}

void
AcquirePooledWorkers(Oid db_oid,
					 const char *library_path,
					 int requested_workers,
					 dsm_handle query_dsm_handle,
					 pid_t leader_pid,
					 std::vector<YaapPoolWorkerLease> &out_leases)
{
	out_leases.clear();
	if (requested_workers <= 0)
		return;

	YaapWorkerPoolShared *pool = GetYaapWorkerPoolShared();
	if (pool == nullptr)
		return;

	const char *lib = (library_path != nullptr && library_path[0] != '\0')
		? library_path
		: "pg_yaap";

	std::vector<pid_t> mismatched_idle_pids;
	std::vector<YaapPoolWorkerLease> idle_leases;
	std::vector<YaapPoolWorkerLease> spawn_leases;
	idle_leases.reserve(static_cast<size_t>(requested_workers));
	spawn_leases.reserve(static_cast<size_t>(requested_workers));

	SpinLockAcquire(&pool->mutex);
	ReapDeadSlotsLocked(pool);

	int next_worker_idx = 0;

	/* First pass: grab live IDLE workers for the exact same (db_oid, lib). */
	for (uint32_t i = 0; i < MAX_YAAP_POOL_SLOTS && next_worker_idx < requested_workers; ++i)
	{
		YaapWorkerPoolSlot &slot = pool->slots[i];
		if (pg_atomic_read_u32(&slot.state) != YAAP_POOL_IDLE)
			continue;
		if (pg_atomic_read_u32(&slot.terminate_flag) != 0)
			continue;
		if (slot.db_oid != db_oid || std::strcmp(slot.library_path, lib) != 0)
			continue;
		if (slot.worker_pid <= 0 || BackendPidGetProc(slot.worker_pid) == nullptr)
		{
			ClearSlotLocked(slot);
			continue;
		}

		const uint64_t epoch = pg_atomic_fetch_add_u64(&pool->next_epoch, 1) + 1;
		const int32_t widx = next_worker_idx++;
		slot.leader_pid = leader_pid;
		slot.query_dsm_handle = query_dsm_handle;
		slot.query_worker_index = widx;
		slot.dispatch_epoch = epoch;
		pg_write_barrier();
		pg_atomic_write_u32(&slot.state, YAAP_POOL_ASSIGNED);

		YaapPoolWorkerLease lease{};
		lease.slot_id = i;
		lease.generation = slot.generation;
		lease.worker_index = widx;
		lease.epoch = epoch;
		lease.pid = slot.worker_pid;
		lease.from_spawn = false;
		idle_leases.push_back(lease);
	}

	/* Second pass: reserve EMPTY slots for new pool workers if more are needed. */
	for (uint32_t i = 0; i < MAX_YAAP_POOL_SLOTS && next_worker_idx < requested_workers; ++i)
	{
		YaapWorkerPoolSlot &slot = pool->slots[i];
		if (pg_atomic_read_u32(&slot.state) != YAAP_POOL_EMPTY)
			continue;

		const uint64_t epoch = pg_atomic_fetch_add_u64(&pool->next_epoch, 1) + 1;
		const int32_t widx = next_worker_idx++;
		slot.generation += 1;
		slot.db_oid = db_oid;
		strlcpy(slot.library_path, lib, sizeof(slot.library_path));
		slot.worker_pid = 0;
		slot.leader_pid = leader_pid;
		slot.query_dsm_handle = query_dsm_handle;
		slot.query_worker_index = widx;
		slot.dispatch_epoch = epoch;
		pg_atomic_write_u64(&slot.done_epoch, epoch - 1);
		pg_atomic_write_u32(&slot.terminate_flag, 0);
		pg_write_barrier();
		pg_atomic_write_u32(&slot.state, YAAP_POOL_STARTING);

		YaapPoolWorkerLease lease{};
		lease.slot_id = i;
		lease.generation = slot.generation;
		lease.worker_index = widx;
		lease.epoch = epoch;
		lease.pid = 0;
		lease.from_spawn = true;
		spawn_leases.push_back(lease);
	}

	/* If slots are tight due to idle workers on other DBs/libraries, signal those
	 * idle workers to exit cleanly. */
	if (next_worker_idx < requested_workers)
	{
		for (uint32_t i = 0; i < MAX_YAAP_POOL_SLOTS; ++i)
		{
			YaapWorkerPoolSlot &slot = pool->slots[i];
			if (pg_atomic_read_u32(&slot.state) == YAAP_POOL_IDLE &&
				(slot.db_oid != db_oid || std::strcmp(slot.library_path, lib) != 0))
			{
				pg_atomic_write_u32(&slot.terminate_flag, 1);
				if (slot.worker_pid > 0)
					mismatched_idle_pids.push_back(slot.worker_pid);
			}
		}
	}

	SpinLockRelease(&pool->mutex);

	/* Wake mismatched idle workers so they retire promptly if needed next time. */
	for (pid_t pid : mismatched_idle_pids)
	{
		PGPROC *proc = BackendPidGetProc(pid);
		if (proc != nullptr)
			SetLatch(&proc->procLatch);
	}

	/* Wake reused idle workers immediately! */
	for (const YaapPoolWorkerLease &lease : idle_leases)
	{
		PGPROC *proc = BackendPidGetProc(lease.pid);
		if (proc != nullptr)
			SetLatch(&proc->procLatch);
		out_leases.push_back(lease);
	}

	/* Spawn any remaining workers outside the spinlock. */
	for (size_t sidx = 0; sidx < spawn_leases.size(); ++sidx)
	{
		YaapPoolWorkerLease lease = spawn_leases[sidx];
		BackgroundWorker bgw{};
		bgw.bgw_flags = BGWORKER_SHMEM_ACCESS | BGWORKER_BACKEND_DATABASE_CONNECTION;
		bgw.bgw_start_time = BgWorkerStart_RecoveryFinished;
		bgw.bgw_restart_time = BGW_NEVER_RESTART;
		std::snprintf(bgw.bgw_library_name, MAXPGPATH, "%s", lib);
		std::snprintf(bgw.bgw_function_name, BGW_MAXLEN, "pg_yaap_pool_worker_main");
		std::snprintf(bgw.bgw_name, BGW_MAXLEN, "pg_yaap pool worker %u", lease.slot_id);
		std::snprintf(bgw.bgw_type, BGW_MAXLEN, "pg_yaap worker");
		bgw.bgw_main_arg = UInt32GetDatum(lease.slot_id);
		bgw.bgw_notify_pid = leader_pid;

		if (!RegisterDynamicBackgroundWorker(&bgw, &lease.handle))
		{
			/* Release this and all unsubmitted reserved STARTING slots back to EMPTY. */
			SpinLockAcquire(&pool->mutex);
			for (size_t rem = sidx; rem < spawn_leases.size(); ++rem)
			{
				YaapWorkerPoolSlot &slot = pool->slots[spawn_leases[rem].slot_id];
				if (slot.generation == spawn_leases[rem].generation &&
					pg_atomic_read_u32(&slot.state) == YAAP_POOL_STARTING)
					ClearSlotLocked(slot);
			}
			SpinLockRelease(&pool->mutex);
			break;
		}
		out_leases.push_back(lease);
	}
}

bool
IsPooledWorkerSlotLive(YaapWorkerPoolShared *pool, const YaapPoolWorkerLease &lease)
{
	if (pool == nullptr || lease.slot_id >= MAX_YAAP_POOL_SLOTS)
		return false;

	if (lease.from_spawn && lease.handle != nullptr)
	{
		pid_t pid = 0;
		const BgwHandleStatus st = GetBackgroundWorkerPid(lease.handle, &pid);
		if (st == BGWH_STOPPED || st == BGWH_POSTMASTER_DIED)
			return false;
	}

	const YaapWorkerPoolSlot &slot = pool->slots[lease.slot_id];
	if (slot.generation != lease.generation)
		return false;
	const uint32_t st = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&slot.state));
	if (st == YAAP_POOL_EMPTY)
		return false;
	if (!lease.from_spawn && lease.pid > 0 && BackendPidGetProc(lease.pid) == nullptr)
		return false;
	return true;
}

void
WakePooledWorkers(YaapWorkerPoolShared *pool,
				  const std::vector<YaapPoolWorkerLease> &leases)
{
	if (pool == nullptr)
		return;
	for (const YaapPoolWorkerLease &lease : leases)
	{
		pid_t pid = lease.pid;
		if (pid <= 0 && lease.slot_id < MAX_YAAP_POOL_SLOTS)
			pid = pool->slots[lease.slot_id].worker_pid;
		if (pid > 0)
		{
			PGPROC *proc = BackendPidGetProc(pid);
			if (proc != nullptr)
				SetLatch(&proc->procLatch);
		}
	}
}

void
WaitPooledWorkersDone(YaapWorkerPoolShared *pool,
					  const std::vector<YaapPoolWorkerLease> &leases,
					  bool terminate_workers,
					  uint32 wait_event_id)
{
	if (pool == nullptr || leases.empty())
		return;

	if (terminate_workers)
	{
		SpinLockAcquire(&pool->mutex);
		for (const YaapPoolWorkerLease &lease : leases)
		{
			if (lease.slot_id >= MAX_YAAP_POOL_SLOTS)
				continue;
			YaapWorkerPoolSlot &slot = pool->slots[lease.slot_id];
			if (slot.generation == lease.generation)
				pg_atomic_write_u32(&slot.terminate_flag, 1);
		}
		SpinLockRelease(&pool->mutex);
	}

	WakePooledWorkers(pool, leases);

	for (const YaapPoolWorkerLease &lease : leases)
	{
		if (lease.slot_id >= MAX_YAAP_POOL_SLOTS)
			continue;
		YaapWorkerPoolSlot &slot = pool->slots[lease.slot_id];
		long waited_ms = 0;
		bool sent_sig = false;
		for (;;)
		{
			const bool wrong_gen = (slot.generation != lease.generation);
			const uint32_t st = pg_atomic_read_u32(&slot.state);
			const uint64_t done = pg_atomic_read_u64(&slot.done_epoch);
			if (wrong_gen || st == YAAP_POOL_EMPTY || done >= lease.epoch)
				break;

			if (!terminate_workers && !lease.from_spawn && lease.pid > 0 &&
				BackendPidGetProc(lease.pid) == nullptr)
				break;

			if (lease.from_spawn && lease.handle != nullptr)
			{
				pid_t pid = 0;
				BgwHandleStatus bstat = GetBackgroundWorkerPid(lease.handle, &pid);
				if (bstat == BGWH_STOPPED || bstat == BGWH_POSTMASTER_DIED)
				{
					SpinLockAcquire(&pool->mutex);
					if (slot.generation == lease.generation &&
						pg_atomic_read_u32(&slot.state) == YAAP_POOL_STARTING)
						ClearSlotLocked(slot);
					SpinLockRelease(&pool->mutex);
					break;
				}
				if (terminate_workers && waited_ms >= 250 && bstat == BGWH_STARTED)
				{
					TerminateBackgroundWorker(lease.handle);
					WaitForBackgroundWorkerShutdown(lease.handle);
					SpinLockAcquire(&pool->mutex);
					if (slot.generation == lease.generation)
						ClearSlotLocked(slot);
					SpinLockRelease(&pool->mutex);
					break;
				}
			}
			else if (terminate_workers && waited_ms >= 250)
			{
				if (lease.pid <= 0 || BackendPidGetProc(lease.pid) == nullptr)
					break;
				if (!sent_sig)
				{
					(void) kill(lease.pid, SIGTERM);
					sent_sig = true;
				}
			}

			int rc = WaitLatch(MyLatch,
							   WL_LATCH_SET | WL_POSTMASTER_DEATH | WL_TIMEOUT,
							   10,
							   wait_event_id);
			ResetLatch(MyLatch);
			if (rc & WL_POSTMASTER_DEATH)
				break;
			waited_ms += 10;
			WakePooledWorkers(pool, leases);
		}
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
