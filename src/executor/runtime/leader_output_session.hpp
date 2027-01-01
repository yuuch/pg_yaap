#pragma once

/*
 * runtime/leader_output_session.hpp
 *
 * Abstract leader-side streaming output controller interface so
 * runtime/pipeline_leader.cpp remains completely decoupled from
 * operators/sink/output_sink.hpp.
 */

#include <cstdint>

#include "common/exec_host_runtime.hpp"
#include "common/memory.hpp"
#include "common/pipeline_types.hpp"

struct QueryDesc;

namespace pg_yaap::pipeline {

class DsmTaskQueue;
struct PipelineSharedControl;
struct SchemaDescriptor;
struct TupleDataLayout;

class AbstractLeaderOutputSession : public PgMemoryContextObject {
public:
	virtual ~AbstractLeaderOutputSession() = default;

	virtual void Init(ExecCtx ctx,
	                  ::QueryDesc *query_desc,
	                  PipelineSharedControl *control,
	                  DsmTaskQueue *queue,
	                  uint32_t output_meta_pipeline_id,
	                  bool ring_needed,
	                  const SchemaDescriptor *input_schema,
	                  const TupleDataLayout *layout,
	                  YaapShmemPtr layout_dp,
	                  YaapShmemPtr shared_payload_dp) = 0;

	virtual void Startup() = 0;
	virtual void SetRingNeeded(bool ring_needed) = 0;
	virtual bool DrainReadyRingSlots() = 0;
	virtual void Shutdown() = 0;
	virtual void CleanupOnError() = 0;
	virtual bool started() const = 0;
};

}  // namespace pg_yaap::pipeline
