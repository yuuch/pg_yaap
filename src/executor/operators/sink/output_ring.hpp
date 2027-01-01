#pragma once

/*
 * operators/sink/output_ring.hpp
 *
 * Bounded multi-producer / single-consumer DSA ring buffer protocol
 * (`OutputSharedPayload`) between background worker OutputSink tasks and the
 * leader's `LeaderOutputSession`.
 */

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <cstdint>

#include "common/pipeline_types.hpp"
#include "common/trace_probe.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/plan/operator_descriptor.hpp"
#include "runtime/sink.hpp"

namespace pg_yaap::pipeline {

inline constexpr uint32_t kMaxOutputRingSlots = 32;
inline constexpr uint32_t kOutputRingSlotRowCapacity = 2048;

struct OutputSharedPayload {
	LWLock           mutex;
	uint32_t         slot_count;
	uint32_t         default_heap_capacity;
	uint32_t         free_count;
	uint32_t         ready_head;
	uint32_t         ready_tail;
	uint32_t         ready_count;
	YaapAtomicU32 waiting_workers;
	uint8_t          ring_needed;
	uint8_t          ring_initialized;
	uint8_t          _pad0[2];
	YaapAtomicU32 ready_slots_approx;
	YaapAtomicU32 receiver_done;
	dsa_pointer      slot_tdcs[kMaxOutputRingSlots];
	uint32_t         free_stack[kMaxOutputRingSlots];
	uint32_t         ready_ring[kMaxOutputRingSlots];
};

class OutputGlobalState final : public GlobalSinkState {
public:
	const SchemaDescriptor *input_schema = nullptr;
	const TupleDataLayout  *layout = nullptr;
	dsa_pointer             layout_dp = InvalidDsaPointer;
	OutputSharedPayload    *shared_payload = nullptr;
	dsa_pointer             shared_payload_dp = InvalidDsaPointer;
};

class OutputLocalState final : public LocalSinkState {
public:
	~OutputLocalState() noexcept override;

	OutputSharedPayload *shared_payload = nullptr;
	uint32_t             leased_slot = UINT32_MAX;
	TupleDataCollection *leased_tdc = nullptr;
	bool                 leased_oversized = false;
};

inline TupleDataCollection *
ResolveOutputRingTdc(dsa_area *dsa, dsa_pointer tdc_dp) noexcept
{
	if (!DsaPointerIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp));
}

inline void
ResetOutputRingSlotTdc(TupleDataCollection *tdc) noexcept
{
	YaapAtomicWrite(&tdc->row_count, 0);
	YaapAtomicWrite(&tdc->heap_used, 0);
	YaapAtomicWrite(&tdc->scan_cursor, 0);
	tdc->finalized = false;
}

void InitializeOutputRingLocked(ExecCtx &ctx,
                                OutputSharedPayload *payload,
                                const TupleDataLayout *layout,
                                dsa_pointer layout_dp);

bool AcquireOutputRingFreeSlot(ExecCtx &ctx,
                               OutputSharedPayload *payload,
                               OutputLocalState &local);

bool PublishOutputRingLeasedSlot(ExecCtx &ctx,
                                 OutputSharedPayload *payload,
                                 OutputLocalState &local);

void DiscardOutputRingLeasedSlot(OutputLocalState &local) noexcept;

void ReleaseOutputRingSlots(ExecCtx &ctx,
                            OutputSharedPayload *payload);

inline void
YaapLWLockAcquireTraced(LWLock *lock,
                        LWLockMode mode,
                        YaapTraceLockSite site)
{
	if (YAAP_LIKELY(!YaapTraceIsDetailEnabled()))
	{
		yaap::postgres::InvokePgKernelCall([&]() { LWLockAcquire(lock, mode); });
		return;
	}
	if (yaap::postgres::InvokePgKernelCall([&]() { return LWLockConditionalAcquire(lock, mode); }))
		return;
	YaapTraceWaitScope wait_scope = YaapTraceWaitBegin(
		YaapTraceCategory::SYNC,
		YaapTraceWaitKind::LWLOCK_CONTENDED,
		static_cast<uint64_t>(site));
	try
	{
		yaap::postgres::InvokePgKernelCall([&]() { LWLockAcquire(lock, mode); });
	}
	catch (...)
	{
		YaapTraceWaitEnd(&wait_scope);
		throw;
	}
	YaapTraceWaitEnd(&wait_scope);
}

}  // namespace pg_yaap::pipeline
