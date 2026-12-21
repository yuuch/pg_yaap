#include "compiler/pipeline_compiler_internal.hpp"
#include "optimizer/physical/physical_plan_printer.hpp"

namespace pg_yaap::compiler_detail {

const char *
OptimizerOpTypeName(const PhysicalOperator &op)
{
	return yaap::FormatPhysicalOperatorName(op);
}

std::string
FormatCompiledPipelineSummary(const yaap::core::FrozenCompiledPlan &plan)
{
	if (plan.empty() || plan.size() < sizeof(pipeline::CompiledPlanHeader))
		return {};

	const void *base = plan.data();
	const uint32_t bytes = plan.size();
	const auto *hdr = static_cast<const pipeline::CompiledPlanHeader *>(base);
	const pipeline::PipelineSpec *pipelines = hdr->pipelines.Resolve(base, bytes);
	const pipeline::MetaPipelineSpec *metas = hdr->meta_pipelines.Resolve(base, bytes);
	const pipeline::EventSpec *events = hdr->events.Resolve(base, bytes);
	const pipeline::OpDescriptor *stages = hdr->stages.Resolve(base, bytes);
	if (pipelines == nullptr || stages == nullptr || hdr->pipelines.count == 0)
		return {};

	std::string out;
	out += "\nCompiled Pipelines (" + std::to_string(hdr->pipelines.count) + "):";
	for (uint32_t p = 0; p < hdr->pipelines.count; ++p)
	{
		const pipeline::PipelineSpec &ps = pipelines[p];
		if (ps.stage_count == 0)
			continue;
		out += "\n  Pipeline " + std::to_string(ps.pipeline_id) +
		       " [Meta " + std::to_string(ps.meta_pipeline_id) + "]: ";
		for (uint32_t i = 0; i < ps.stage_count; ++i)
		{
			if (i > 0)
				out += " -> ";
			const pipeline::OpDescriptor &stage = stages[ps.stage_offset + i];
			if (stage.kind == pipeline::OpKind::ORDER)
			{
				const auto &ord = stage.body.order;
				if (ord.limit_with_ties)
					out += "LIMIT_WITH_TIES";
				else if (ord.has_limit || ord.limit_offset > 0 ||
				         ord.limit_param_slot != UINT16_MAX ||
				         ord.offset_param_slot != UINT16_MAX)
					out += "ORDER_LIMIT";
				else
					out += pipeline::OpKindName(stage.kind);
			}
			else
			{
				out += pipeline::OpKindName(stage.kind);
			}
		}
		if (ps.max_workers > 0)
		{
			if (ps.max_workers == 1 && (ps.flags & pipeline::kPipelineFlagUnorderedLimit) != 0)
				out += " [single-worker: unordered LIMIT]";
			else if (ps.max_workers == 1)
				out += " [single-worker]";
			else
				out += " [max_workers=" + std::to_string(ps.max_workers) + "]";
		}
	}

	if (metas != nullptr && hdr->meta_pipelines.count > 0)
	{
		out += "\nMetaPipelines (" + std::to_string(hdr->meta_pipelines.count) + "):";
		for (uint32_t m = 0; m < hdr->meta_pipelines.count; ++m)
		{
			const auto &ms = metas[m];
			out += "\n  MetaPipeline " + std::to_string(ms.meta_pipeline_id) + ": pipelines=[";
			const uint32_t *mpipes = ms.pipelines.Resolve(base, bytes);
			if (mpipes != nullptr)
			{
				for (uint32_t i = 0; i < ms.pipelines.count; ++i)
				{
					if (i > 0)
						out += ", ";
					out += std::to_string(mpipes[i]);
				}
			}
			out += "], completion_event=" + std::to_string(ms.completion_event_id);
		}
	}

	if (events != nullptr && hdr->events.count > 0)
	{
		out += "\nCompiled Event Graph (" + std::to_string(hdr->events.count) + "):";
		for (uint32_t e = 0; e < hdr->events.count; ++e)
		{
			const auto &ev = events[e];
			out += "\n  Event " + std::to_string(ev.event_id) + ": " +
			       pipeline::EventActionName(ev.action);
			if (ev.pipeline_id >= 0)
				out += "(P" + std::to_string(ev.pipeline_id) +
				       ", M" + std::to_string(ev.meta_pipeline_id) + ")";
			out += " deps=" + std::to_string(ev.initial_deps);
			const uint32_t *succs = ev.successors.Resolve(base, bytes);
			if (succs != nullptr && ev.successors.count > 0)
			{
				out += " -> [";
				for (uint32_t s = 0; s < ev.successors.count; ++s)
				{
					if (s > 0)
						out += ", ";
					out += "E" + std::to_string(succs[s]);
				}
				out += "]";
			}
		}
	}

	return out;
}

}  // namespace pg_yaap::compiler_detail
