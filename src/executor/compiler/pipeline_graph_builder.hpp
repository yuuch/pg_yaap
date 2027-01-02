#pragma once

/*
 * compiler/pipeline_graph_builder.hpp
 *
 * DuckDB-style MetaPipeline + Pipeline + Explicit Event Graph compiler that
 * lowers optimizer::PhysicalOperator trees straight into CompiledPlanArena
 * (FrozenCompiledPlan) without constructing intermediate executor operator
 * trees or allocating compile-time DSA memory.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "expression/expression.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "runtime/plan/compiled_plan_header.hpp"

namespace pg_yaap::compiler_detail {

inline constexpr uint32_t kInvalidDraftPipeline = UINT32_MAX;

struct DraftPipeline {
	bool                                    has_source       = false;
	bool                                    has_sink         = false;
	bool                                    has_source_table = false;
	uint32_t                                draft_meta_id    = UINT32_MAX;
	uint32_t                                max_workers      = 0;
	uint8_t                                 flags            = 0;
	yaap::TableIndex                        source_table_index{};
	pipeline::OpDescriptor                  source{};
	std::vector<pipeline::OpDescriptor>     ops;
	pipeline::OpDescriptor                  sink{};
	std::vector<uint32_t>                   depends_on;
	std::vector<uint32_t>                   gate_channels;
};

struct DraftMetaPipeline {
	std::vector<uint32_t> pipelines;
};

class PipelineGraphBuilder {
public:
	explicit PipelineGraphBuilder(
		yaap::core::ChunkMemoryResource res = yaap::core::ChunkMemoryResource::Default())
		: arena_(yaap::core::kMaxCompiledPlanBytes, res)
	{
		(void) arena_.ReserveHeader<pipeline::CompiledPlanHeader>();
	}

	inline void RequirePipelineId(uint32_t pid, const char *fn) const
	{
		if (pid >= pipelines_.size()) [[unlikely]]
			throw std::logic_error(std::string("PipelineGraphBuilder::") + fn +
			                       ": pipeline id out of range");
	}

	inline void RequireMetaPipelineId(uint32_t meta_id, const char *fn) const
	{
		if (meta_id >= meta_pipelines_.size()) [[unlikely]]
			throw std::logic_error(std::string("PipelineGraphBuilder::") + fn +
			                       ": meta pipeline id out of range");
	}

	yaap::core::CompiledPlanArenaBuilder &arena() noexcept { return arena_; }

	pipeline::OperatorId AllocOperatorId() noexcept
	{
		return next_operator_id_++;
	}

	pipeline::SharedChannelId AllocChannel(
		pipeline::OperatorId owner_op_id,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE,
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
		spec.external_key = external_key;
		channels_.push_back(spec);
		return cid;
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
		const uint32_t meta_id = static_cast<uint32_t>(meta_pipelines_.size());
		meta_pipelines_.emplace_back();
		const uint32_t pid = static_cast<uint32_t>(pipelines_.size());
		pipelines_.emplace_back();
		pipelines_[pid].draft_meta_id = meta_id;
		meta_pipelines_[meta_id].pipelines.push_back(pid);
		return pid;
	}

	/* Create a DuckDB-style child source pipeline (e.g. HASH_JOIN_SOURCE) inside
	 * the same MetaPipeline as `base_pid`. It automatically depends on all prior
	 * pipelines in this MetaPipeline and inherits all subsequent mid-ops and the
	 * shared MetaPipeline sink. */
	uint32_t CreateChildSourcePipeline(uint32_t base_pid,
	                                   const pipeline::OpDescriptor &source_desc)
	{
		RequirePipelineId(base_pid, "CreateChildSourcePipeline");
		const uint32_t meta_id = pipelines_[base_pid].draft_meta_id;
		RequireMetaPipelineId(meta_id, "CreateChildSourcePipeline");
		auto &meta = meta_pipelines_[meta_id];

		const uint32_t child_pid = static_cast<uint32_t>(pipelines_.size());
		pipelines_.emplace_back();
		DraftPipeline &child = pipelines_[child_pid];
		child.draft_meta_id = meta_id;
		child.source = source_desc;
		child.has_source = true;
		child.depends_on.reserve(meta.pipelines.size());
		for (uint32_t prior_pid : meta.pipelines)
			child.depends_on.push_back(prior_pid);
		const bool scans_build_results =
			source_desc.kind == pipeline::OpKind::HASH_JOIN_SOURCE &&
			pipeline::HashJoinScansBuildResults(source_desc.body.hash_join.join_mode);
		if (!scans_build_results && !meta.pipelines.empty())
		{
			/* A channel gates `child` iff it gates EVERY upstream feeder pipeline
			 * in this MetaPipeline (e.g. across merged UNION ALL probe branches). */
			child.gate_channels = pipelines_[meta.pipelines[0]].gate_channels;
			for (size_t i = 1; i < meta.pipelines.size() && !child.gate_channels.empty(); ++i)
			{
				const auto &other_gc = pipelines_[meta.pipelines[i]].gate_channels;
				child.gate_channels.erase(
					std::remove_if(
						child.gate_channels.begin(),
						child.gate_channels.end(),
						[&](uint32_t cid) {
							return std::find(other_gc.begin(), other_gc.end(), cid) ==
							       other_gc.end();
						}),
					child.gate_channels.end());
			}
		}
		meta.pipelines.push_back(child_pid);
		return child_pid;
	}

	/* Merge multiple producer MetaPipelines (such as UNION ALL branches sharing
	 * one downstream sink) into the first branch's MetaPipeline. Existing
	 * per-pipeline `depends_on` edges are intentionally preserved as-is so
	 * independent branches (e.g. `(a JOIN b) UNION ALL c`) do not inherit each
	 * other's build dependencies and can run concurrently. */
	void MergeMetaPipelinesIntoFirst(const std::vector<uint32_t> &branch_pids)
	{
		if (branch_pids.size() < 2)
			return;
		RequirePipelineId(branch_pids[0], "MergeMetaPipelinesIntoFirst");
		const uint32_t dst_meta_id = pipelines_[branch_pids[0]].draft_meta_id;
		RequireMetaPipelineId(dst_meta_id, "MergeMetaPipelinesIntoFirst");
		auto &dst_meta = meta_pipelines_[dst_meta_id];

		for (size_t i = 1; i < branch_pids.size(); ++i)
		{
			RequirePipelineId(branch_pids[i], "MergeMetaPipelinesIntoFirst");
			const uint32_t src_meta_id = pipelines_[branch_pids[i]].draft_meta_id;
			if (src_meta_id == dst_meta_id || src_meta_id >= meta_pipelines_.size())
				continue;
			auto &src_meta = meta_pipelines_[src_meta_id];
			for (uint32_t member_pid : src_meta.pipelines)
			{
				pipelines_[member_pid].draft_meta_id = dst_meta_id;
				dst_meta.pipelines.push_back(member_pid);
			}
			src_meta.pipelines.clear();
		}
	}

	const std::vector<uint32_t> &MetaPipelineMembers(uint32_t pid) const
	{
		RequirePipelineId(pid, "MetaPipelineMembers");
		const uint32_t meta_id = pipelines_[pid].draft_meta_id;
		RequireMetaPipelineId(meta_id, "MetaPipelineMembers");
		return meta_pipelines_[meta_id].pipelines;
	}

	/* Return true if `from_pid`'s MetaPipeline already equals or transitively
	 * depends on `target_pid`'s MetaPipeline (used to guard optional cross-branch
	 * gating edges against introducing MetaPipeline dependency cycles). */
	bool DependsOnMeta(uint32_t from_pid, uint32_t target_pid) const
	{
		if (from_pid >= pipelines_.size() || target_pid >= pipelines_.size())
			return false;
		const uint32_t start_meta = pipelines_[from_pid].draft_meta_id;
		const uint32_t goal_meta = pipelines_[target_pid].draft_meta_id;
		if (start_meta == goal_meta)
			return true;
		std::vector<uint8_t> visited(meta_pipelines_.size(), 0);
		std::vector<uint32_t> stack;
		if (start_meta < meta_pipelines_.size())
		{
			visited[start_meta] = 1;
			stack.push_back(start_meta);
		}
		while (!stack.empty())
		{
			const uint32_t cur_meta = stack.back();
			stack.pop_back();
			for (uint32_t member_pid : meta_pipelines_[cur_meta].pipelines)
			{
				for (uint32_t dep_pid : pipelines_[member_pid].depends_on)
				{
					if (dep_pid >= pipelines_.size())
						continue;
					const uint32_t next_meta = pipelines_[dep_pid].draft_meta_id;
					if (next_meta == goal_meta)
						return true;
					if (next_meta < meta_pipelines_.size() && !visited[next_meta])
					{
						visited[next_meta] = 1;
						stack.push_back(next_meta);
					}
				}
			}
		}
		return false;
	}

	uint32_t NumPipelines() const noexcept
	{
		return static_cast<uint32_t>(pipelines_.size());
	}

	DraftPipeline &Pipeline(uint32_t pid)
	{
		RequirePipelineId(pid, "Pipeline");
		return pipelines_[pid];
	}

	const DraftPipeline &Pipeline(uint32_t pid) const
	{
		RequirePipelineId(pid, "Pipeline");
		return pipelines_[pid];
	}

	/* Record a dependency from `consumer_pid` on `producer_pid`. When both
	 * belong to the same MetaPipeline, the edge is added only to `consumer_pid`
	 * (intra-MetaPipeline ordering, e.g. HASH_JOIN_SOURCE after probe). Across
	 * distinct MetaPipelines, every current member of `consumer_pid`'s
	 * MetaPipeline depends on `producer_pid`'s MetaPipeline completion event;
	 * callers that later merge independent branches via
	 * `MergeMetaPipelinesIntoFirst` retain each branch's original dependencies. */
	void AddDependency(uint32_t consumer_pid, uint32_t producer_pid)
	{
		RequirePipelineId(consumer_pid, "AddDependency");
		RequirePipelineId(producer_pid, "AddDependency");
		const uint32_t consumer_meta = pipelines_[consumer_pid].draft_meta_id;
		const uint32_t producer_meta = pipelines_[producer_pid].draft_meta_id;
		if (consumer_meta == producer_meta)
		{
			pipelines_[consumer_pid].depends_on.push_back(producer_pid);
			return;
		}
		for (uint32_t member_pid : meta_pipelines_[consumer_meta].pipelines)
			pipelines_[member_pid].depends_on.push_back(producer_pid);
	}

	void AddGateChannel(uint32_t pid, pipeline::SharedChannelId cid)
	{
		RequirePipelineId(pid, "AddGateChannel");
		if (cid == pipeline::kInvalidRuntimeId)
			return;
		auto &gc = pipelines_[pid].gate_channels;
		if (std::find(gc.begin(), gc.end(), cid) == gc.end())
			gc.push_back(cid);
	}

	/* Caps worker parallelism for an entire MetaPipeline and optionally arms
	 * exclusive-run scheduling (kPipelineFlagExclusiveRun).  No compiler
	 * lowering arms this today; the capability and its TaskScheduler support
	 * are kept generic and are exercised by tests/pipeline_event_dag.cpp
	 * (TestPerPipelineConcurrencyCapAndExclusiveFlag). */
	void SetMetaPipelineConcurrencyCap(uint32_t pid,
	                                   uint32_t max_workers,
	                                   uint8_t flags)
	{
		RequirePipelineId(pid, "SetMetaPipelineConcurrencyCap");
		const uint32_t meta_id = pipelines_[pid].draft_meta_id;
		RequireMetaPipelineId(meta_id, "SetMetaPipelineConcurrencyCap");
		for (uint32_t member_pid : meta_pipelines_[meta_id].pipelines)
		{
			DraftPipeline &mp = pipelines_[member_pid];
			if (max_workers > 0)
			{
				mp.max_workers = mp.max_workers == 0
					? max_workers
					: std::min(mp.max_workers, max_workers);
			}
			mp.flags |= flags;
		}
	}

	uint32_t EmitLeafSource(
		pipeline::OpDescriptor desc,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE)
	{
		desc.operator_id = AllocOperatorId();
		desc.shared_channel_id = AllocChannel(desc.operator_id, payload_kind);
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
		RequirePipelineId(pid, "AppendMidOp");
		desc.operator_id = AllocOperatorId();
		desc.shared_channel_id = needs_channel
			? AllocChannel(desc.operator_id, payload_kind)
			: pipeline::kInvalidRuntimeId;
		desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
		AppendMidOpPrebuilt(pid, desc);
	}

	void AppendMidOpPrebuilt(uint32_t pid, const pipeline::OpDescriptor &desc)
	{
		RequirePipelineId(pid, "AppendMidOpPrebuilt");
		const uint32_t meta_id = pipelines_[pid].draft_meta_id;
		RequireMetaPipelineId(meta_id, "AppendMidOpPrebuilt");
		for (uint32_t member_pid : meta_pipelines_[meta_id].pipelines)
		{
			if (pipelines_[member_pid].has_sink) [[unlikely]]
				throw std::logic_error(
					"PipelineGraphBuilder::AppendMidOpPrebuilt: pipeline already has sink");
			pipelines_[member_pid].ops.push_back(desc);
		}
	}

	void SetSink(
		uint32_t pid,
		pipeline::OpDescriptor desc,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE)
	{
		RequirePipelineId(pid, "SetSink");
		desc.operator_id = AllocOperatorId();
		desc.shared_channel_id = AllocChannel(desc.operator_id, payload_kind);
		desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
		SetSinkPrebuilt(pid, desc);
	}

	void SetSinkPrebuilt(uint32_t pid, const pipeline::OpDescriptor &desc)
	{
		RequirePipelineId(pid, "SetSinkPrebuilt");
		const uint32_t meta_id = pipelines_[pid].draft_meta_id;
		RequireMetaPipelineId(meta_id, "SetSinkPrebuilt");
		for (uint32_t member_pid : meta_pipelines_[meta_id].pipelines)
		{
			if (pipelines_[member_pid].has_sink) [[unlikely]]
				throw std::logic_error(
					"PipelineGraphBuilder::SetSinkPrebuilt: pipeline already has sink");
			pipelines_[member_pid].sink = desc;
			pipelines_[member_pid].has_sink = true;
		}
	}

	uint32_t EmitPipelineBreaker(
		uint32_t producer_pid,
		pipeline::OpDescriptor desc,
		pipeline::SharedPayloadKind payload_kind = pipeline::SharedPayloadKind::NONE)
	{
		RequirePipelineId(producer_pid, "EmitPipelineBreaker");
		desc.operator_id = AllocOperatorId();
		desc.shared_channel_id = AllocChannel(desc.operator_id, payload_kind);
		desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
		SetSinkPrebuilt(producer_pid, desc);

		const uint32_t consumer_pid = CreatePipeline();
		pipelines_[consumer_pid].source = desc;
		pipelines_[consumer_pid].has_source = true;
		pipelines_[consumer_pid].depends_on.push_back(producer_pid);
		return consumer_pid;
	}

	yaap::core::FrozenCompiledPlan Finalize(uint32_t root_pipeline_id)
	{
		if (root_pipeline_id >= pipelines_.size())
			throw yaap::InternalPlanInvariantException(
				"PipelineGraphBuilder::Finalize: root_pipeline_id out of range");

		/* Coalesce any DraftMetaPipelines whose sinks share the same channel or
		 * operator_id so hand-crafted multi-producer pipelines also form one
		 * unified MetaPipeline lifecycle. */
		for (size_t i = 0; i < pipelines_.size(); ++i)
		{
			if (!pipelines_[i].has_sink)
				continue;
			const auto &si = pipelines_[i].sink;
			for (size_t j = i + 1; j < pipelines_.size(); ++j)
			{
				if (!pipelines_[j].has_sink)
					continue;
				if (pipelines_[j].draft_meta_id == pipelines_[i].draft_meta_id)
					continue;
				const auto &sj = pipelines_[j].sink;
				const bool same_channel =
					(si.shared_channel_id != pipeline::kInvalidRuntimeId &&
					 si.shared_channel_id == sj.shared_channel_id);
				const bool same_op =
					(si.operator_id != pipeline::kInvalidRuntimeId &&
					 si.operator_id == sj.operator_id);
				if (same_channel || same_op)
				{
					MergeMetaPipelinesIntoFirst(
						{static_cast<uint32_t>(i), static_cast<uint32_t>(j)});
				}
			}
		}

		std::vector<int32_t> draft_to_final_pipe(pipelines_.size(), -1);
		std::vector<int32_t> draft_to_final_meta(meta_pipelines_.size(), -1);
		std::vector<uint32_t> final_pipe_order;
		std::vector<uint32_t> final_meta_order;
		final_pipe_order.reserve(pipelines_.size());
		final_meta_order.reserve(meta_pipelines_.size());

		auto visit_meta = [&](auto &self, uint32_t draft_meta_id) -> void {
			if (draft_meta_id >= meta_pipelines_.size() ||
			    draft_to_final_meta[draft_meta_id] >= 0)
				return;
			const auto &dmeta = meta_pipelines_[draft_meta_id];
			if (dmeta.pipelines.empty())
				return;
			const int32_t assigned_meta = static_cast<int32_t>(final_meta_order.size());
			draft_to_final_meta[draft_meta_id] = assigned_meta;
			final_meta_order.push_back(draft_meta_id);

			for (uint32_t member_draft_pid : dmeta.pipelines)
			{
				if (draft_to_final_pipe[member_draft_pid] < 0)
				{
					draft_to_final_pipe[member_draft_pid] =
						static_cast<int32_t>(final_pipe_order.size());
					final_pipe_order.push_back(member_draft_pid);
				}
			}
			for (uint32_t member_draft_pid : dmeta.pipelines)
			{
				for (uint32_t dep_draft_pid : pipelines_[member_draft_pid].depends_on)
				{
					if (dep_draft_pid < pipelines_.size())
						self(self, pipelines_[dep_draft_pid].draft_meta_id);
				}
			}
		};
		visit_meta(visit_meta, pipelines_[root_pipeline_id].draft_meta_id);

		const size_t pipeline_count = final_pipe_order.size();
		const size_t meta_count = final_meta_order.size();
		if (pipeline_count == 0 || meta_count == 0)
			throw yaap::InternalPlanInvariantException(
				"PipelineGraphBuilder::Finalize: empty pipeline or meta-pipeline graph");

		uint32_t total_stages = 0;
		for (uint32_t draft_id : final_pipe_order)
		{
			const DraftPipeline &dp = pipelines_[draft_id];
			if (!dp.has_source || !dp.has_sink)
				throw yaap::InternalPlanInvariantException(
					"PipelineGraphBuilder::Finalize: pipeline missing source or sink");
			total_stages += static_cast<uint32_t>(2u + dp.ops.size());
		}

		const auto pipelines_slice = arena_.AllocateSlice<pipeline::PipelineSpec>(pipeline_count);
		const auto metas_slice = arena_.AllocateSlice<pipeline::MetaPipelineSpec>(meta_count);
		const auto stages_slice = arena_.AllocateSlice<pipeline::OpDescriptor>(total_stages);
		const auto rfs_slice = arena_.AllocateSlice<pipeline::RuntimeFilterSpec>(runtime_filters_.size());

		pipeline::StageId next_stage_id = 0;
		auto emit_stage = [&](pipeline::OpDescriptor desc,
		                      bool is_source_stage,
		                      bool is_sink_stage) {
			const pipeline::StageId sid = next_stage_id++;
			desc.stage_id = sid;
			if (desc.kind == pipeline::OpKind::HASH_JOIN_PROBE ||
			    desc.kind == pipeline::OpKind::HASH_JOIN_SOURCE)
			{
				if (desc.shared_channel_id < channels_.size())
					channels_[desc.shared_channel_id].last_consumer_stage_id = sid;
				if (desc.secondary_channel_id < channels_.size())
				{
					auto &sec = channels_[desc.secondary_channel_id];
					if (desc.kind == pipeline::OpKind::HASH_JOIN_PROBE &&
					    sec.producer_stage_id == pipeline::kInvalidRuntimeId)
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
				if (is_sink_stage && desc.kind == pipeline::OpKind::HASH_JOIN &&
				    desc.secondary_channel_id < channels_.size())
				{
					auto &sec = channels_[desc.secondary_channel_id];
					if (sec.producer_stage_id == pipeline::kInvalidRuntimeId)
						sec.producer_stage_id = sid;
				}
			}

			if (desc.shared_channel_id < channels_.size())
			{
				if (is_source_stage && desc.kind == pipeline::OpKind::MATERIALIZE)
				{
					channels_[desc.shared_channel_id].consumer_count += 1;
				}
				else if (!is_source_stage && !is_sink_stage &&
				         (desc.kind == pipeline::OpKind::HASH_JOIN ||
				          desc.kind == pipeline::OpKind::CROSS_PRODUCT ||
				          desc.kind == pipeline::OpKind::RANGE_JOIN))
				{
					channels_[desc.shared_channel_id].consumer_count += 1;
				}
				else if (is_source_stage && desc.kind == pipeline::OpKind::HASH_JOIN_SOURCE)
				{
					channels_[desc.shared_channel_id].consumer_count += 1;
				}
			}

			arena_.MutableSlicePtr(stages_slice)[sid] = desc;
		};

		std::vector<std::vector<uint32_t>> remapped_pipe_deps(pipeline_count);
		std::vector<uint32_t> pipe_final_meta(pipeline_count, 0);

		for (size_t fp_idx = 0; fp_idx < pipeline_count; ++fp_idx)
		{
			const DraftPipeline &dp = pipelines_[final_pipe_order[fp_idx]];
			const uint32_t final_meta_id =
				static_cast<uint32_t>(draft_to_final_meta[dp.draft_meta_id]);
			pipe_final_meta[fp_idx] = final_meta_id;

			const uint32_t stage_offset = next_stage_id;
			emit_stage(dp.source, true, false);
			for (const pipeline::OpDescriptor &mid : dp.ops)
				emit_stage(mid, false, false);
			emit_stage(dp.sink, false, true);
			const uint32_t stage_count = next_stage_id - stage_offset;

			auto &rdeps = remapped_pipe_deps[fp_idx];
			rdeps.reserve(dp.depends_on.size());
			for (uint32_t dep : dp.depends_on)
			{
				if (dep >= draft_to_final_pipe.size() || draft_to_final_pipe[dep] < 0)
					throw yaap::InternalPlanInvariantException(
						"PipelineGraphBuilder::Finalize: unreachable or out-of-range pipeline dependency");
				const uint32_t rdep = static_cast<uint32_t>(draft_to_final_pipe[dep]);
				if (rdep == fp_idx)
					throw yaap::InternalPlanInvariantException(
						"PipelineGraphBuilder::Finalize: self-dependency on pipeline");
				if (std::find(rdeps.begin(), rdeps.end(), rdep) == rdeps.end())
					rdeps.push_back(rdep);
			}
			const auto deps_slice = arena_.AppendSlice(rdeps.data(), rdeps.size());
			const auto gates_slice =
				arena_.AppendSlice(dp.gate_channels.data(), dp.gate_channels.size());

			pipeline::PipelineSpec pspec{};
			pspec.pipeline_id = static_cast<int32_t>(fp_idx);
			pspec.stage_offset = stage_offset;
			pspec.stage_count = stage_count;
			pspec.meta_pipeline_id = final_meta_id;
			pspec.depends_on = deps_slice;
			pspec.gate_channels = gates_slice;
			pspec.max_workers = dp.max_workers;
			pspec.flags = dp.flags;
			arena_.MutableSlicePtr(pipelines_slice)[fp_idx] = pspec;
		}

		/* Build explicit compiled Event DAG decoupled from fixed 3-events-per-pipeline. */
		struct DraftEventNode {
			pipeline::EventSpec   spec{};
			std::vector<uint32_t> succs;
		};
		std::vector<DraftEventNode> draft_events;
		draft_events.reserve(pipeline_count + meta_count * 3u);

		auto alloc_event = [&](pipeline::EventAction action,
		                       int32_t pid,
		                       uint32_t meta_id,
		                       pipeline::StageId target_stage,
		                       pipeline::OperatorId op_id,
		                       pipeline::EventStageRole role,
		                       uint16_t stage_op_idx = 0) -> uint32_t {
			const uint32_t eid = static_cast<uint32_t>(draft_events.size());
			DraftEventNode node{};
			node.spec.event_id = eid;
			node.spec.pipeline_id = pid;
			node.spec.meta_pipeline_id = meta_id;
			node.spec.target_stage_id = target_stage;
			node.spec.operator_id = op_id;
			node.spec.initial_deps = 0;
			node.spec.action = action;
			node.spec.stage_role = role;
			node.spec.stage_op_idx = stage_op_idx;
			draft_events.push_back(std::move(node));
			return eid;
		};

		std::vector<uint32_t> pipe_run_event(pipeline_count, UINT32_MAX);
		std::vector<uint32_t> meta_completion_event(meta_count, UINT32_MAX);
		std::vector<std::pair<uint32_t, uint32_t>> event_edges;

		const auto *pspecs = arena_.MutableSlicePtr(pipelines_slice);
		const auto *stspecs = arena_.MutableSlicePtr(stages_slice);

		for (size_t fm_idx = 0; fm_idx < meta_count; ++fm_idx)
		{
			const auto &dmeta = meta_pipelines_[final_meta_order[fm_idx]];
			std::vector<uint32_t> member_final_pids;
			member_final_pids.reserve(dmeta.pipelines.size());
			for (uint32_t draft_pid : dmeta.pipelines)
			{
				const uint32_t fpid = static_cast<uint32_t>(draft_to_final_pipe[draft_pid]);
				member_final_pids.push_back(fpid);
				const auto &ps = pspecs[fpid];
				const auto &src_stage = stspecs[ps.stage_offset];
				pipe_run_event[fpid] = alloc_event(
					pipeline::EventAction::PIPELINE_RUN,
					static_cast<int32_t>(fpid),
					static_cast<uint32_t>(fm_idx),
					src_stage.stage_id,
					src_stage.operator_id,
					pipeline::EventStageRole::SOURCE,
					0);
			}

			const uint32_t sink_fpid = member_final_pids.back();
			const auto &sink_ps = pspecs[sink_fpid];
			const auto &sink_stage = stspecs[sink_ps.stage_offset + sink_ps.stage_count - 1];

			const uint32_t combine_eid = alloc_event(
				pipeline::EventAction::SINK_COMBINE,
				static_cast<int32_t>(sink_fpid),
				static_cast<uint32_t>(fm_idx),
				sink_stage.stage_id,
				sink_stage.operator_id,
				pipeline::EventStageRole::SINK,
				0);
			const uint32_t finalize_eid = alloc_event(
				pipeline::EventAction::SINK_FINALIZE,
				static_cast<int32_t>(sink_fpid),
				static_cast<uint32_t>(fm_idx),
				sink_stage.stage_id,
				sink_stage.operator_id,
				pipeline::EventStageRole::SINK,
				0);

			for (uint32_t fpid : member_final_pids)
				event_edges.emplace_back(pipe_run_event[fpid], combine_eid);
			event_edges.emplace_back(combine_eid, finalize_eid);

			uint32_t completion_eid = finalize_eid;
			if (sink_stage.kind == pipeline::OpKind::HASH_JOIN &&
			    sink_stage.body.hash_join.has_partition_probe != 0)
			{
				/* Hybrid Hash Join Build Preparation runs as an explicit compiled
				 * OPERATOR_WORK event before Build MetaPipeline completion unblocks
				 * any Probe MetaPipeline. */
				const uint32_t prep_eid = alloc_event(
					pipeline::EventAction::OPERATOR_WORK,
					static_cast<int32_t>(sink_fpid),
					static_cast<uint32_t>(fm_idx),
					sink_stage.stage_id,
					sink_stage.operator_id,
					pipeline::EventStageRole::SINK,
					0);
				event_edges.emplace_back(finalize_eid, prep_eid);
				completion_eid = prep_eid;
			}
			meta_completion_event[fm_idx] = completion_eid;

			const auto member_slice =
				arena_.AppendSlice(member_final_pids.data(), member_final_pids.size());
			pipeline::MetaPipelineSpec mspec{};
			mspec.meta_pipeline_id = static_cast<uint32_t>(fm_idx);
			mspec.sink_pipeline_id = static_cast<int32_t>(sink_fpid);
			mspec.sink_channel_id = sink_stage.shared_channel_id;
			mspec.sink_operator_id = sink_stage.operator_id;
			mspec.completion_event_id = completion_eid;
			mspec._pad0 = 0;
			mspec.pipelines = member_slice;
			arena_.MutableSlicePtr(metas_slice)[fm_idx] = mspec;
		}

		for (size_t fp_idx = 0; fp_idx < pipeline_count; ++fp_idx)
		{
			const uint32_t cur_meta = pipe_final_meta[fp_idx];
			const uint32_t cur_run_eid = pipe_run_event[fp_idx];
			for (uint32_t dep_fpid : remapped_pipe_deps[fp_idx])
			{
				const uint32_t dep_meta = pipe_final_meta[dep_fpid];
				if (dep_meta == cur_meta)
					event_edges.emplace_back(pipe_run_event[dep_fpid], cur_run_eid);
				else
					event_edges.emplace_back(meta_completion_event[dep_meta], cur_run_eid);
			}
		}

		std::sort(event_edges.begin(), event_edges.end());
		event_edges.erase(std::unique(event_edges.begin(), event_edges.end()),
		                  event_edges.end());

		for (const auto &[from, to] : event_edges)
		{
			if (from == to || from >= draft_events.size() || to >= draft_events.size())
				throw yaap::InternalPlanInvariantException(
					"PipelineGraphBuilder::Finalize: invalid or self-referential event DAG edge");
			draft_events[from].succs.push_back(to);
			draft_events[to].spec.initial_deps += 1;
		}

		/* Compile-time Kahn topological check to reject cycles before freezing. */
		std::vector<uint32_t> indeg(draft_events.size());
		std::vector<uint32_t> ready;
		ready.reserve(draft_events.size());
		for (size_t i = 0; i < draft_events.size(); ++i)
		{
			indeg[i] = draft_events[i].spec.initial_deps;
			if (indeg[i] == 0)
				ready.push_back(static_cast<uint32_t>(i));
		}
		for (size_t v = 0; v < ready.size(); ++v)
		{
			for (uint32_t nxt : draft_events[ready[v]].succs)
			{
				if (--indeg[nxt] == 0)
					ready.push_back(nxt);
			}
		}
		if (ready.size() != draft_events.size())
			throw yaap::InternalPlanInvariantException(
				"PipelineGraphBuilder::Finalize: cycle detected in compiled Event DAG");

		const auto events_slice =
			arena_.AllocateSlice<pipeline::EventSpec>(draft_events.size());
		for (size_t e = 0; e < draft_events.size(); ++e)
		{
			auto &de = draft_events[e];
			de.spec.successors = arena_.AppendSlice(de.succs.data(), de.succs.size());
			arena_.MutableSlicePtr(events_slice)[e] = de.spec;
		}

		const auto channels_slice =
			arena_.AllocateSlice<pipeline::SharedChannelSpec>(channels_.size());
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
		hdr->num_meta_pipelines = static_cast<uint32_t>(meta_count);
		hdr->num_events = static_cast<uint32_t>(draft_events.size());
		hdr->num_operators = next_operator_id_;
		hdr->num_stages = total_stages;
		hdr->num_shared_channels = static_cast<uint32_t>(channels_.size());
		hdr->num_runtime_filters = static_cast<uint32_t>(runtime_filters_.size());
		hdr->_hdr_pad0 = 0;
		hdr->pipelines = pipelines_slice;
		hdr->meta_pipelines = metas_slice;
		hdr->events = events_slice;
		hdr->stages = stages_slice;
		hdr->channels = channels_slice;
		hdr->runtime_filters = rfs_slice;

		return arena_.Freeze();
	}

private:
	yaap::core::CompiledPlanArenaBuilder     arena_;
	std::vector<DraftPipeline>               pipelines_;
	std::vector<DraftMetaPipeline>           meta_pipelines_;
	std::vector<pipeline::SharedChannelSpec> channels_;
	std::vector<pipeline::RuntimeFilterSpec> runtime_filters_;
	pipeline::OperatorId                     next_operator_id_ = 0;
};

} /* namespace pg_yaap::compiler_detail */
