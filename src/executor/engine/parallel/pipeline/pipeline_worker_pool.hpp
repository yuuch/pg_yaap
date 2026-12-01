#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "postmaster/bgworker.h"
#include "storage/dsm.h"
#include "storage/spin.h"
#include <sys/types.h>
}

#include <cstdint>
#include <vector>

namespace pg_yaap {
namespace pipeline {

static constexpr uint32_t MAX_YAAP_POOL_SLOTS = 64;
static constexpr uint32_t YAAP_WORKER_POOL_MAGIC = 0x59504F4Cu; /* 'YPOL' */

enum YaapPoolSlotState : uint32_t {
	YAAP_POOL_EMPTY    = 0,
	YAAP_POOL_STARTING = 1,
	YAAP_POOL_IDLE     = 2,
	YAAP_POOL_ASSIGNED = 3,
	YAAP_POOL_RUNNING  = 4,
};

struct YaapWorkerPoolSlot {
	pg_atomic_uint32 state;
	uint32_t         generation;
	Oid              db_oid;
	char             library_path[MAXPGPATH];
	pid_t            worker_pid;
	pid_t            leader_pid;
	dsm_handle       query_dsm_handle;
	int32_t          query_worker_index;
	uint64_t         dispatch_epoch;
	pg_atomic_uint64 done_epoch;
	pg_atomic_uint32 terminate_flag;
};

struct YaapWorkerPoolShared {
	uint32_t           magic;
	slock_t            mutex;
	pg_atomic_uint64   next_epoch;
	YaapWorkerPoolSlot slots[MAX_YAAP_POOL_SLOTS];
};

struct YaapPoolWorkerLease {
	uint32_t                slot_id = 0;
	uint32_t                generation = 0;
	int32_t                 worker_index = 0;
	uint64_t                epoch = 0;
	pid_t                   pid = 0;
	bool                    from_spawn = false;
	BackgroundWorkerHandle *handle = nullptr;
};

YaapWorkerPoolShared *GetYaapWorkerPoolShared();

void AcquirePooledWorkers(Oid db_oid,
						  const char *library_path,
						  int requested_workers,
						  dsm_handle query_dsm_handle,
						  pid_t leader_pid,
						  std::vector<YaapPoolWorkerLease> &out_leases);

bool IsPooledWorkerSlotLive(YaapWorkerPoolShared *pool, const YaapPoolWorkerLease &lease);

void WakePooledWorkers(YaapWorkerPoolShared *pool,
					   const std::vector<YaapPoolWorkerLease> &leases);

void WaitPooledWorkersDone(YaapWorkerPoolShared *pool,
						   const std::vector<YaapPoolWorkerLease> &leases,
						   bool terminate_workers,
						   uint32 wait_event_id);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
