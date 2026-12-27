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
	const auto pipelines = hdr->pipelines.ResolveSpan(base, bytes);
	const auto metas = hdr->meta_pipelines.ResolveSpan(base, bytes);
	const auto events = hdr->events.ResolveSpan(base, bytes);
	const auto stages = hdr->stages.ResolveSpan(base, bytes);
	if (pipelines.empty() || stages.empty())
		return {};

	std::string out;
	out += "\nCompiled Pipelines (" + std::to_string(pipelines.size()) + "):";
	for (const pipeline::PipelineSpec &ps : pipelines)
	{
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
				if (ord.limit_mode == pipeline::OrderLimitMode::WITH_TIES)
					out += "LIMIT_WITH_TIES";
				else if (ord.limit_mode == pipeline::OrderLimitMode::EXACT ||
				         ord.limit_offset > 0 ||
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
			if (ps.max_workers == 1)
				out += " [single-worker]";
			else
				out += " [max_workers=" + std::to_string(ps.max_workers) + "]";
		}
	}

	if (!metas.empty())
	{
		out += "\nMetaPipelines (" + std::to_string(metas.size()) + "):";
		for (const auto &ms : metas)
		{
			out += "\n  MetaPipeline " + std::to_string(ms.meta_pipeline_id) + ": pipelines=[";
			const auto mpipes = ms.pipelines.ResolveSpan(base, bytes);
			for (size_t i = 0; i < mpipes.size(); ++i)
			{
				if (i > 0)
					out += ", ";
				out += std::to_string(mpipes[i]);
			}
			out += "], completion_event=" + std::to_string(ms.completion_event_id);
		}
	}

	if (!events.empty())
	{
		out += "\nCompiled Event Graph (" + std::to_string(events.size()) + "):";
		for (const auto &ev : events)
		{
			out += "\n  Event " + std::to_string(ev.event_id) + ": " +
			       pipeline::EventActionName(ev.action);
			if (ev.pipeline_id >= 0)
				out += "(P" + std::to_string(ev.pipeline_id) +
				       ", M" + std::to_string(ev.meta_pipeline_id) + ")";
			out += " deps=" + std::to_string(ev.initial_deps);
			const auto succs = ev.successors.ResolveSpan(base, bytes);
			if (!succs.empty())
			{
				out += " -> [";
				for (size_t s = 0; s < succs.size(); ++s)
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
