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

#include "operators/sink/output_ring.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/leader_output_session.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace pg_yaap {
struct ColumnCodecSpec;
namespace pipeline {

class DsmTaskQueue;
struct OpDescriptor;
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
class LeaderOutputSession final : public AbstractLeaderOutputSession {
public:
	LeaderOutputSession() = default;
	~LeaderOutputSession() override;

	LeaderOutputSession(const LeaderOutputSession &) = delete;
	LeaderOutputSession &operator=(const LeaderOutputSession &) = delete;

	void Init(ExecCtx ctx,
	          QueryDesc *query_desc,
	          PipelineSharedControl *control,
	          DsmTaskQueue *queue,
	          uint32_t output_meta_pipeline_id,
	          bool ring_needed,
	          const SchemaDescriptor *input_schema,
	          const TupleDataLayout *layout,
	          YaapShmemPtr layout_dp,
	          YaapShmemPtr shared_payload_dp) override;

	void Startup() override;
	void SetRingNeeded(bool ring_needed) override;
	bool EmitChunkDirect(PipelineChunk &in);
	bool DrainReadyRingSlots() override;
	void Shutdown() override;
	void CleanupOnError() override;

	bool receiver_done() const { return receiver_done_; }
	bool started() const override { return phase_ >= Phase::STARTED; }

private:
	void SignalReceiverDoneLocked();
	void SignalReceiverDone();
	bool EmitChunkDirectInternal(PipelineChunk &in, uint16_t start_row, uint16_t *out_next_row, bool *out_interrupted);
	bool DrainOneSlot(TupleDataCollection *store, uint32_t start_row, uint32_t *out_next_row, bool *out_interrupted);
	bool DrainReadyRingSlotsInternal();
	void ReleaseSlotAndRowContext();

	ExecCtx                            ctx_{};
	QueryDesc                         *query_desc_ = nullptr;
	DestReceiver                      *dest_ = nullptr;
	TupleDesc                          tupdesc_ = nullptr;
	int                                operation_ = 0;
	Snapshot                           snapshot_ = nullptr;
	PipelineSharedControl             *control_ = nullptr;
	DsmTaskQueue                      *queue_ = nullptr;
	uint32_t                           output_meta_pipeline_id_ = 0;
	dsa_pointer                        layout_dp_ = InvalidDsaPointer;
	dsa_pointer                        shared_payload_dp_ = InvalidDsaPointer;
	const SchemaDescriptor            *schema_ = nullptr;
	const TupleDataLayout             *layout_ = nullptr;
	OutputSharedPayload               *shared_payload_ = nullptr;
	pg_yaap::ColumnCodecSpec          *out_specs_ = nullptr;
	int16_t                           *out_scales_ = nullptr;
	uint16_t                           emit_natts_ = 0;
	TupleTableSlot                    *slot_ = nullptr;
	MemoryContext                      receiver_mcxt_ = nullptr;
	yaap::postgres::ScopedMemoryContext row_context_;
	enum class Phase : uint8_t {
		UNINITIALIZED = 0,
		INITIALIZED   = 1,
		STARTED       = 2,
		FINISHED      = 3,
		CLEANED_UP    = 4,
	};
	Phase                              phase_ = Phase::UNINITIALIZED;
	bool                               receiver_done_ = false;
};

class OutputSink final : public ExecOperator {
public:
	OutputSink(const SchemaDescriptor *input_schema,
	           const TupleDataLayout *layout,
	           YaapShmemPtr layout_dp,
	           YaapShmemPtr shared_payload_dp)
		: ExecOperator(ExecOperatorType::OUTPUT)
		, input_schema_(input_schema)
		, layout_(layout)
		, layout_dp_(layout_dp)
		, shared_payload_dp_(shared_payload_dp)
	{}

	bool IsSink() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	const SchemaDescriptor *input_schema() const { return input_schema_; }
	const TupleDataLayout  *layout() const { return layout_; }
	dsa_pointer             layout_dp() const { return layout_dp_; }
	dsa_pointer             shared_payload_dp() const { return shared_payload_dp_; }

	void BindLeaderOutputSession(AbstractLeaderOutputSession *session) override
	{
		leader_session_ = static_cast<LeaderOutputSession *>(session);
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
	const SchemaDescriptor *input_schema_ = nullptr;
	const TupleDataLayout  *layout_ = nullptr;
	dsa_pointer             layout_dp_;
	dsa_pointer             shared_payload_dp_;

	LeaderOutputSession    *leader_session_ = nullptr;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
