#pragma once

/*
 * compiler/pipeline_graph_builder.hpp
 *
 * Direct pipeline graph builder that lowers optimizer::PhysicalOperator trees
 * straight into CompiledPlanArena (FrozenCompiledPlan) without constructing
 * any intermediate executor::PhysicalOperator tree or allocating compile-time
 * DSA memory.
 */

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "plan/compiled_plan_arena.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap::compiler_detail {

inline constexpr uint32_t kInvalidDraftPipeline = UINT32_MAX;

struct DraftPipeline {
	bool                                    has_source = false;
	bool                                    has_sink   = false;
	pipeline::OpDescriptor                  source{};
	std::vector<pipeline::OpDescriptor>     ops;
	pipeline::OpDescriptor                  sink{};
	std::vector<uint32_t>                   depends_on;

	/* Tracks a UNION ALL materialize source so a directly-above PhysicalWindow
	 * can fuse its branch sinks without an intermediate materialize pass. */
	bool                                    is_direct_union_materialize = false;
	yaap::core::RelOffset                   union_output_layout_off{};
	pipeline::SharedChannelId               union_channel_id = pipeline::kInvalidRuntimeId;
};

class PipelineGraphBuilder {
public:
	explicit PipelineGraphBuilder(
		yaap::core::ChunkMemoryResource res = yaap::core::ChunkMemoryResource::Default())
		: arena_(yaap::core::kMaxCompiledPlanBytes, res)
	{
		(void) arena_.ReserveHeader<pipeline::CompiledPlanHeader>();
	}

	yaap::core::CompiledPlanArenaBuilder &arena() noexcept { return arena_; }

	pipeline::OperatorId AllocOperatorId() noexcept
	{
		return next_operator_id_++;
	}

	pipeline::SharedChannelId AllocChannel(
		pipeline::OperatorId owner_op_id,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE,
		uint32_t param_u32_0 = 0,
		uint32_t param_u32_1 = 0,
		yaap::core::RelOffset layout_rel_off = {},
		uint64_t external_key = 0)
	{
		const pipeline::SharedChannelId cid =
			static_cast<pipeline::SharedChannelId>(channels_.size());
		pipeline::SharedChannelSpec spec{};
		spec.owner_operator_id = owner_op_id;
		spec.producer_stage_id = pipeline::kInvalidRuntimeId;
		spec.last_consumer_stage_id = pipeline::kInvalidRuntimeId;
		spec.consumer_count = 0;
		spec.payload_kind = payload_kind;
		spec.layout_rel_off = layout_rel_off;
		spec.param_u32_0 = param_u32_0;
		spec.param_u32_1 = param_u32_1;
		spec.external_key = external_key;
		channels_.push_back(spec);
		return cid;
	}

	void RetireChannel(pipeline::SharedChannelId cid) noexcept
	{
		if (cid < channels_.size())
		{
			channels_[cid].payload_kind = pipeline::SharedPayloadKind::NONE;
			channels_[cid].consumer_count = 0;
		}
	}

	uint16_t AddRuntimeFilter(yaap::core::PhysicalType key_phys, uint64_t estimated_rows)
	{
		if (runtime_filters_.size() >= std::numeric_limits<uint16_t>::max())
			return std::numeric_limits<uint16_t>::max();
		const uint16_t id = static_cast<uint16_t>(runtime_filters_.size());
		pipeline::RuntimeFilterSpec spec{};
		spec.key_phys = key_phys;
		spec.estimated_rows = estimated_rows;
		runtime_filters_.push_back(spec);
		return id;
	}

	uint32_t CreatePipeline()
	{
		const uint32_t id = static_cast<uint32_t>(pipelines_.size());
		pipelines_.emplace_back();
		return id;
	}

	DraftPipeline &Pipeline(uint32_t pid)
	{
		Assert(pid < pipelines_.size());
		return pipelines_[pid];
	}

	const DraftPipeline &Pipeline(uint32_t pid) const
	{
		Assert(pid < pipelines_.size());
		return pipelines_[pid];
	}

	void AddDependency(uint32_t consumer_pid, uint32_t producer_pid)
	{
		Assert(consumer_pid < pipelines_.size() && producer_pid < pipelines_.size());
		pipelines_[consumer_pid].depends_on.push_back(producer_pid);
	}

	uint32_t EmitLeafSource(
		pipeline::OpDescriptor desc,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE,
		uint32_t param_u32_0 = 0)
	{
		desc.operator_id = AllocOperatorId();
		desc.shared_channel_id = AllocChannel(desc.operator_id, payload_kind, param_u32_0);
		desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
		const uint32_t pid = CreatePipeline();
		pipelines_[pid].source = desc;
		pipelines_[pid].has_source = true;
		return pid;
	}

	uint32_t EmitSourcePrebuilt(const pipeline::OpDescriptor &desc)
	{
		const uint32_t pid = CreatePipeline();
		pipelines_[pid].source = desc;
		pipelines_[pid].has_source = true;
		return pid;
	}

	void AppendMidOp(
		uint32_t pid,
		pipeline::OpDescriptor desc,
		bool needs_channel = false,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE)
	{
		Assert(pid < pipelines_.size() && !pipelines_[pid].has_sink);
		desc.operator_id = AllocOperatorId();
		desc.shared_channel_id = needs_channel
			? AllocChannel(desc.operator_id, payload_kind)
			: pipeline::kInvalidRuntimeId;
		desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
		pipelines_[pid].ops.push_back(desc);
	}

	void AppendMidOpPrebuilt(uint32_t pid, const pipeline::OpDescriptor &desc)
	{
		Assert(pid < pipelines_.size() && !pipelines_[pid].has_sink);
		pipelines_[pid].ops.push_back(desc);
	}

	void SetSink(
		uint32_t pid,
		pipeline::OpDescriptor desc,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE)
	{
		Assert(pid < pipelines_.size() && !pipelines_[pid].has_sink);
		desc.operator_id = AllocOperatorId();
		desc.shared_channel_id = AllocChannel(desc.operator_id, payload_kind);
		desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
		pipelines_[pid].sink = desc;
		pipelines_[pid].has_sink = true;
	}

	void SetSinkPrebuilt(uint32_t pid, const pipeline::OpDescriptor &desc)
	{
		Assert(pid < pipelines_.size() && !pipelines_[pid].has_sink);
		pipelines_[pid].sink = desc;
		pipelines_[pid].has_sink = true;
	}

	uint32_t EmitPipelineBreaker(
		uint32_t producer_pid,
		pipeline::OpDescriptor desc,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE,
		uint32_t param_u32_0 = 0,
		uint32_t param_u32_1 = 0,
		yaap::core::RelOffset layout_rel_off = {})
	{
		Assert(producer_pid < pipelines_.size() && !pipelines_[producer_pid].has_sink);
		desc.operator_id = AllocOperatorId();
		desc.shared_channel_id = AllocChannel(
			desc.operator_id, payload_kind, param_u32_0, param_u32_1, layout_rel_off);
		desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
		pipelines_[producer_pid].sink = desc;
		pipelines_[producer_pid].has_sink = true;

		const uint32_t consumer_pid = CreatePipeline();
		pipelines_[consumer_pid].source = desc;
		pipelines_[consumer_pid].has_source = true;
		pipelines_[consumer_pid].depends_on.push_back(producer_pid);
		return consumer_pid;
	}

	yaap::core::FrozenCompiledPlan Finalize(uint32_t root_pipeline_id)
	{
		if (root_pipeline_id >= pipelines_.size())
			return yaap::core::FrozenCompiledPlan{};

		std::vector<int32_t> draft_to_final(pipelines_.size(), -1);
		std::vector<uint32_t> final_order;
		final_order.reserve(pipelines_.size());

		auto visit = [&](auto &self, uint32_t draft_id) -> void {
			if (draft_id >= pipelines_.size() || draft_to_final[draft_id] >= 0)
				return;
			const int32_t assigned = static_cast<int32_t>(final_order.size());
			draft_to_final[draft_id] = assigned;
			final_order.push_back(draft_id);
			for (uint32_t dep : pipelines_[draft_id].depends_on)
				self(self, dep);
		};
		visit(visit, root_pipeline_id);

		const size_t pipeline_count = final_order.size();
		if (pipeline_count == 0)
			return yaap::core::FrozenCompiledPlan{};

		uint32_t total_stages = 0;
		for (uint32_t draft_id : final_order)
		{
			const DraftPipeline &dp = pipelines_[draft_id];
			if (!dp.has_source || !dp.has_sink)
				elog(ERROR, "pg_yaap: PipelineGraphBuilder draft pipeline %u missing source or sink",
				     draft_id);
			total_stages += static_cast<uint32_t>(2u + dp.ops.size());
		}

		const auto pipelines_slice = arena_.AllocateSlice<pipeline::PipelineSpec>(pipeline_count);
		const auto stages_slice = arena_.AllocateSlice<pipeline::OpDescriptor>(total_stages);
		const auto channels_slice = arena_.AllocateSlice<pipeline::SharedChannelSpec>(channels_.size());
		const auto rfs_slice = arena_.AllocateSlice<pipeline::RuntimeFilterSpec>(runtime_filters_.size());

		pipeline::StageId next_stage_id = 0;
		auto emit_stage = [&](pipeline::OpDescriptor desc,
		                      bool is_source_stage,
		                      bool is_sink_stage) {
			const pipeline::StageId sid = next_stage_id++;
			desc.stage_id = sid;
			if (desc.kind == pipeline::OpKind::HASH_JOIN_PROBE)
			{
				if (desc.shared_channel_id < channels_.size())
					channels_[desc.shared_channel_id].last_consumer_stage_id = sid;
				if (desc.secondary_channel_id < channels_.size())
				{
					auto &sec = channels_[desc.secondary_channel_id];
					if (sec.producer_stage_id == pipeline::kInvalidRuntimeId)
						sec.producer_stage_id = sid;
					sec.last_consumer_stage_id = sid;
				}
			}
			else if (desc.shared_channel_id < channels_.size())
			{
				auto &ch = channels_[desc.shared_channel_id];
				if (is_sink_stage || ch.producer_stage_id == pipeline::kInvalidRuntimeId)
					ch.producer_stage_id = sid;
				if (!is_sink_stage)
					ch.last_consumer_stage_id = sid;
			}

			if (is_source_stage &&
			    desc.kind == pipeline::OpKind::MATERIALIZE &&
			    desc.shared_channel_id < channels_.size())
			{
				channels_[desc.shared_channel_id].consumer_count += 1;
			}

			arena_.MutableSlicePtr(stages_slice)[sid] = desc;
		};

		for (size_t fp_idx = 0; fp_idx < pipeline_count; ++fp_idx)
		{
			const DraftPipeline &dp = pipelines_[final_order[fp_idx]];
			const uint32_t stage_offset = next_stage_id;
			emit_stage(dp.source, true, false);
			for (const pipeline::OpDescriptor &mid : dp.ops)
				emit_stage(mid, false, false);
			emit_stage(dp.sink, false, true);
			const uint32_t stage_count = next_stage_id - stage_offset;

			std::vector<uint32_t> remapped_deps;
			remapped_deps.reserve(dp.depends_on.size());
			for (uint32_t dep : dp.depends_on)
			{
				Assert(dep < draft_to_final.size() && draft_to_final[dep] >= 0);
				remapped_deps.push_back(static_cast<uint32_t>(draft_to_final[dep]));
			}
			const auto deps_slice = arena_.AppendSlice(remapped_deps.data(), remapped_deps.size());

			pipeline::PipelineSpec pspec{};
			pspec.pipeline_id = static_cast<int32_t>(fp_idx);
			pspec.stage_offset = stage_offset;
			pspec.stage_count = stage_count;
			pspec._pad0 = 0;
			pspec.depends_on = deps_slice;
			arena_.MutableSlicePtr(pipelines_slice)[fp_idx] = pspec;
		}

		if (!channels_.empty())
			std::memcpy(arena_.MutableSlicePtr(channels_slice),
			            channels_.data(),
			            channels_.size() * sizeof(pipeline::SharedChannelSpec));
		if (!runtime_filters_.empty())
			std::memcpy(arena_.MutableSlicePtr(rfs_slice),
			            runtime_filters_.data(),
			            runtime_filters_.size() * sizeof(pipeline::RuntimeFilterSpec));

		const uint32_t final_total_bytes = static_cast<uint32_t>(
			yaap::core::AlignedByteBuffer::AlignUp(
				arena_.CurrentBytes(), yaap::core::kCompiledPlanAlignment));
		auto *hdr = arena_.MutableHeader<pipeline::CompiledPlanHeader>();
		hdr->magic = yaap::core::kCompiledPlanMagic;
		hdr->binary_abi_tag = pipeline::kCompiledPlanBinaryAbiTag;
		hdr->total_bytes = final_total_bytes;
		hdr->max_alignment = static_cast<uint32_t>(yaap::core::kCompiledPlanAlignment);
		hdr->num_pipelines = static_cast<uint32_t>(pipeline_count);
		hdr->num_operators = next_operator_id_;
		hdr->num_stages = total_stages;
		hdr->num_shared_channels = static_cast<uint32_t>(channels_.size());
		hdr->num_runtime_filters = static_cast<uint32_t>(runtime_filters_.size());
		hdr->_hdr_pad0 = 0;
		hdr->pipelines = pipelines_slice;
		hdr->stages = stages_slice;
		hdr->channels = channels_slice;
		hdr->runtime_filters = rfs_slice;

		return arena_.Freeze();
	}

private:
	yaap::core::CompiledPlanArenaBuilder    arena_;
	std::vector<DraftPipeline>              pipelines_;
	std::vector<pipeline::SharedChannelSpec> channels_;
	std::vector<pipeline::RuntimeFilterSpec> runtime_filters_;
	pipeline::OperatorId                    next_operator_id_ = 0;
};

} /* namespace pg_yaap::compiler_detail */
