#pragma once

/*
 * runtime/plan/compiled_plan_header.hpp
 *
 * Host-neutral 64B-aligned immutable header at byte offset 0 of every
 * CompiledPlanImage.
 */

#include <cstdint>

#include "plan/compiled_plan_arena.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/plan/event_spec.hpp"
#include "runtime/plan/operator_descriptor.hpp"
#include "runtime/plan/pipeline_spec.hpp"
#include "runtime/plan/runtime_filter_spec.hpp"

namespace pg_yaap::pipeline {

inline constexpr uint32_t kCompiledPlanBinaryAbiTag =
	static_cast<uint32_t>((sizeof(TdcColumnDesc) << 21) ^
	                      (sizeof(OpDescriptor) << 16) ^
	                      (sizeof(PipelineSpec) << 10) ^
	                      (sizeof(MetaPipelineSpec) << 6) ^
	                      (sizeof(EventSpec) << 3) ^
	                      (sizeof(SharedChannelSpec) << 1) ^
	                      sizeof(RuntimeFilterSpec));

/* 64B-aligned immutable header at byte offset 0 of every CompiledPlanImage. */
struct alignas(64) CompiledPlanHeader {
	uint32_t                                magic;
	uint32_t                                binary_abi_tag;
	uint32_t                                total_bytes;
	uint32_t                                max_alignment;
	uint32_t                                num_pipelines;
	uint32_t                                num_meta_pipelines;
	uint32_t                                num_events;
	uint32_t                                num_operators;
	uint32_t                                num_stages;
	uint32_t                                num_shared_channels;
	uint32_t                                num_runtime_filters;
	uint32_t                                _hdr_pad0;
	yaap::core::RelSlice<PipelineSpec>      pipelines;
	yaap::core::RelSlice<MetaPipelineSpec>  meta_pipelines;
	yaap::core::RelSlice<EventSpec>         events;
	yaap::core::RelSlice<OpDescriptor>      stages;
	yaap::core::RelSlice<SharedChannelSpec> channels;
	yaap::core::RelSlice<RuntimeFilterSpec> runtime_filters;
};

}  // namespace pg_yaap::pipeline
