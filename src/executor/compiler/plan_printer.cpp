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
		out += "\n  Pipeline " + std::to_string(ps.pipeline_id) + ": ";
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
	}
	return out;
}

}  // namespace pg_yaap::compiler_detail
