#pragma once

extern "C" {
#include "postgres.h"
#include "access/tupdesc.h"
#include "executor/execdesc.h"
#include "executor/executor.h"
#include "executor/tstoreReceiver.h"
#include "tcop/dest.h"
#include "utils/dsa.h"
#include "utils/snapshot.h"
}

#include "runtime/pipeline_descriptor.hpp"
#include "runtime/physical_operator.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace yaap::postgres {
struct PgColumnCodecSpec;
}

namespace pg_yaap {
namespace pipeline {

class DsmTaskQueue;
struct OpDescriptor;
struct OutputSharedPayload;
struct PipelineSharedControl;
struct SchemaDescriptor;

/*
 * LeaderOutputSession:
 *   Leader-only controller for streaming OutputSink execution. Runs
 *   DestReceiver::rStartup before parallel mode starts, emits Leader chunks
 *   directly without intermediate TDC buffering, drains completed worker ring
 *   slots incrementally during execution and after worker shutdown, and runs
 *   DestReceiver::rShutdown after ExitParallelMode() on normal completion only.
 */
class LeaderOutputSession {
public:
	LeaderOutputSession() = default;
	~LeaderOutputSession();

	LeaderOutputSession(const LeaderOutputSession &) = delete;
	LeaderOutputSession &operator=(const LeaderOutputSession &) = delete;

	void Init(ExecCtx ctx,
	          QueryDesc *query_desc,
	          PipelineSharedControl *control,
	          DsmTaskQueue *queue,
	          uint32_t output_run_event_id,
	          bool ring_needed,
	          dsa_pointer input_schema_dp,
	          dsa_pointer layout_dp,
	          dsa_pointer shared_payload_dp);

	/* Invoke DestReceiver::rStartup before EnterParallelMode(). */
	void Startup();

	/* Update whether worker ring buffers are needed after parallel launch. */
	void SetRingNeeded(bool ring_needed);

	/* Zero-copy fast path when Leader executes OutputSink::SinkChunk. */
	bool EmitChunkDirect(PipelineChunk &in);

	/* Drain any ready ring slots published by background workers. Returns false
	 * when DestReceiver::receiveSlot requests early termination. */
	bool DrainReadyRingSlots();

	/* Invoke DestReceiver::rShutdown after ExitParallelMode() on success. */
	void Shutdown();

	/* Release local contexts/slots on error unwind without rShutdown. */
	void CleanupOnError();

	bool receiver_done() const { return receiver_done_; }
	bool started() const { return started_; }

private:
	void SignalReceiverDoneLocked();
	void SignalReceiverDone();
	bool EmitChunkDirectInternal(PipelineChunk &in);
	bool DrainOneSlot(TupleDataCollection *store);
	bool DrainReadyRingSlotsInternal();
	void ReleaseSlotAndRowContext();

	ExecCtx                         ctx_{};
	QueryDesc                      *query_desc_ = nullptr;
	DestReceiver                   *dest_ = nullptr;
	TupleDesc                       tupdesc_ = nullptr;
	int                             operation_ = 0;
	Snapshot                        snapshot_ = nullptr;
	PipelineSharedControl          *control_ = nullptr;
	DsmTaskQueue                   *queue_ = nullptr;
	uint32_t                        output_run_event_id_ = 0;
	dsa_pointer                     input_schema_dp_ = InvalidDsaPointer;
	dsa_pointer                     layout_dp_ = InvalidDsaPointer;
	dsa_pointer                     shared_payload_dp_ = InvalidDsaPointer;
	const SchemaDescriptor         *schema_ = nullptr;
	const TupleDataLayout          *layout_ = nullptr;
	OutputSharedPayload            *shared_payload_ = nullptr;
	yaap::postgres::PgColumnCodecSpec *out_specs_ = nullptr;
	int16_t                        *out_scales_ = nullptr;
	uint16_t                        emit_natts_ = 0;
	TupleTableSlot                 *slot_ = nullptr;
	MemoryContext                   receiver_mcxt_ = nullptr;
	MemoryContext                   row_context_ = nullptr;
	bool                            initialized_ = false;
	bool                            started_ = false;
	bool                            finished_ = false;
	bool                            cleaned_up_ = false;
	bool                            receiver_done_ = false;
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
	uint32_t             leased_slot = UINT32_MAX;
	TupleDataCollection *leased_tdc = nullptr;
	bool                 leased_oversized = false;
};

class OutputSink final : public PhysicalOperator {
public:
	OutputSink(dsa_pointer input_schema_dp,
	           dsa_pointer layout_dp,
	           dsa_pointer shared_payload_dp,
	           OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::OUTPUT)
		, input_schema_dp_(input_schema_dp)
		, layout_dp_(layout_dp)
		, shared_payload_dp_(shared_payload_dp)
		, desc_(desc)
	{}

	bool IsSink() const override { return true; }
	bool IsPipelineBreaker() const override { return false; }
	bool AcceptsEncodedVectors() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	dsa_pointer   input_schema_dp() const { return input_schema_dp_; }
	dsa_pointer   layout_dp() const { return layout_dp_; }
	dsa_pointer   shared_payload_dp() const { return shared_payload_dp_; }
	OpDescriptor *desc() const { return desc_; }
	const PgVector<OpDescriptor *> &descs() const { return desc_list_; }
	void AttachDescriptor(OpDescriptor *desc) { desc_ = desc; desc_list_.push_back(desc); }

	void BindLeaderOutputSession(LeaderOutputSession *session) override
	{
		leader_session_ = session;
	}

	void InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState> GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>  GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                   SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType            FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkCombineResultType            Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	bool                             CombineIsTrivial() const override { return true; }
	SinkTaskPlan                     GetFinalizeTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const override
	{
		(void) ctx;
		(void) run_tasks;
		return {0, 0, false};
	}
	bool                             IsSinkSaturated(ExecCtx &ctx) const override;
	void                             ReleaseAtQueryEnd(ExecCtx &ctx) override;

private:
	dsa_pointer          input_schema_dp_;
	dsa_pointer          layout_dp_;
	dsa_pointer          shared_payload_dp_;
	OpDescriptor        *desc_;
	PgVector<OpDescriptor *> desc_list_;
	LeaderOutputSession *leader_session_ = nullptr;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
