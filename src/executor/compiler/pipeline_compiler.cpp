#include "compiler/pipeline_compiler_internal.hpp"
#include "compiler/lower_recursive_cte.hpp"
#include "optimizer/physical/physical_plan_printer.hpp"

namespace pg_yaap {

using namespace compiler_detail;

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle)
{
	if (!bundle.cached_explain_text.empty())
		return bundle.cached_explain_text;
	if (bundle.physical_plan.Empty())
		return "NULL";
	std::string out;
	out += "\n";
	out += yaap::FormatPhysicalPlanTree(*bundle.physical_plan.root);
	if (!out.empty() && out.back() == '\n')
		out.pop_back();
	if (bundle.precompiled_cache != nullptr && !bundle.precompiled_cache->cached_plan.empty())
		out += compiler_detail::FormatCompiledPipelineSummary(bundle.precompiled_cache->cached_plan);
	return out;
}

bool
CanReusePrecompiledPlan(const OptimizerPlanBundle &bundle,
                        bool force_leader_only) noexcept
{
	const bool multi_worker =
		!bundle.requires_leader_only &&
		!force_leader_only &&
		pg_yaap::GetExecRuntimeConfig().parallel_max_workers > 1;
	return bundle.precompiled_cache != nullptr &&
	       !bundle.precompiled_cache->cached_plan.empty() &&
	       bundle.precompiled_cache->cached_multi_worker == multi_worker;
}

std::vector<yaap::core::RuntimeParamSpec>
GetPrecompiledParamSpecs(const OptimizerPlanBundle &bundle)
{
	if (bundle.precompiled_cache == nullptr)
		return {};
	return bundle.precompiled_cache->param_specs;
}

bool
PreCompileOptimizerPlan(OptimizerPlanBundle &bundle,
                        std::string *out_failure_reason,
                        yaap::core::ChunkMemoryResource plan_cache_res,
                        const PrunedScanPartitionMap *pruned_scan_partitions)
{
	if (out_failure_reason != nullptr)
		out_failure_reason->clear();
	if (bundle.physical_plan.Empty())
	{
		if (out_failure_reason != nullptr)
			*out_failure_reason = "physical plan is null";
		return false;
	}

	auto cache = std::make_shared<PreCompiledPlanCache>();
	RuntimeParamCollector collector;
	CollectParamsFromPlan(bundle.physical_plan.root.get(), collector);

	const bool has_recursive_cte = PlanContainsRecursiveCte(bundle);
	const bool requires_runtime_compile =
		has_recursive_cte || PlanRequiresRuntimeCompile(bundle.physical_plan.root.get());

	if (has_recursive_cte)
	{
		if (!compiler_detail::DryRunValidateRecursiveCtePlan(
				bundle, collector, out_failure_reason))
			return false;
	}
	else
	{
		if (plan_cache_res.ops == nullptr)
		{
			plan_cache_res = yaap::core::ChunkMemoryResource::FromOps(
				&yaap::core::DefaultChunkAllocatorOps(), nullptr);
		}
		compiler_detail::PipelineGraphBuilder builder(plan_cache_res);
		compiler_detail::CompiledStream root_stream;
		yaap::core::RuntimeParamBinder param_binder =
			[&](const yaap::Expression &expr,
			    uint32_t &out_slot_idx,
			    yaap::core::LogicalType &out_type) -> bool {
				return collector.Bind(expr, out_slot_idx, out_type);
			};
		const bool multi_worker =
			!bundle.requires_leader_only && pg_yaap::GetExecRuntimeConfig().parallel_max_workers > 1;
		std::string compile_reason;
		compiler_detail::LoweringContext lctx{
			bundle.physical_plan.type_registry,
			&builder,
			nullptr,
			nullptr,
			nullptr,
			nullptr,
			&param_binder,
			nullptr,
			&compile_reason,
			multi_worker,
			requires_runtime_compile ? nullptr : pruned_scan_partitions};
		yaap::core::FrozenCompiledPlan frozen;
		if (compiler_detail::CompileOptimizerNode(*bundle.physical_plan.root, lctx, root_stream) &&
		    root_stream.valid() &&
		    compiler_detail::AttachOutputSink(root_stream, lctx))
		{
			frozen = builder.Finalize(root_stream.pipeline_id);
		}
		if (frozen.empty())
		{
			if (out_failure_reason != nullptr)
			{
				*out_failure_reason = !compile_reason.empty()
					? std::move(compile_reason)
					: "plan-time pipeline lowering produced empty FrozenCompiledPlan";
			}
			return false;
		}
		if (!requires_runtime_compile)
		{
			cache->cached_plan = std::move(frozen);
			cache->cached_multi_worker = multi_worker;
		}
	}

	cache->param_specs = std::move(collector.specs);
	bundle.precompiled_cache = std::move(cache);
	if (bundle.cached_explain_text.empty())
		bundle.cached_explain_text = DescribeOptimizerPlan(bundle);
	return true;
}

yaap::core::FrozenCompiledPlan
CompileOptimizerPlan(const OptimizerPlanBundle &bundle,
                     bool force_leader_only,
                     const yaap::core::RuntimeValueResolver *runtime_resolver,
                     std::vector<yaap::core::RuntimeParamSpec> &out_param_specs,
                     std::string *out_failure_reason,
                     const PrunedScanPartitionMap *pruned_scan_partitions)
{
	return CompileOptimizerPlanWithExternalCtes(
		bundle,
		force_leader_only,
		runtime_resolver,
		nullptr,
		out_param_specs,
		out_failure_reason,
		pruned_scan_partitions);
}

yaap::core::FrozenCompiledPlan
CompileOptimizerPlanWithExternalCtes(
    const OptimizerPlanBundle &bundle,
    bool force_leader_only,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    const std::map<size_t, ExternalCteSpool> *external_ctes,
    std::vector<yaap::core::RuntimeParamSpec> &out_param_specs,
    std::string *out_failure_reason,
    const PrunedScanPartitionMap *pruned_scan_partitions)
{
	if (out_failure_reason != nullptr)
		out_failure_reason->clear();
	out_param_specs.clear();
	if (bundle.physical_plan.Empty())
	{
		if (out_failure_reason != nullptr)
			*out_failure_reason = "missing physical plan";
		return yaap::core::FrozenCompiledPlan{};
	}

	const bool multi_worker =
		!bundle.requires_leader_only &&
		!force_leader_only &&
		pg_yaap::GetExecRuntimeConfig().parallel_max_workers > 1;
	std::string local_reason;
	std::string *reason_sink = out_failure_reason != nullptr ? out_failure_reason : &local_reason;

	if (external_ctes == nullptr && CanReusePrecompiledPlan(bundle, force_leader_only))
	{
		out_param_specs = bundle.precompiled_cache->param_specs;
		return bundle.precompiled_cache->cached_plan.Clone();
	}

	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer plan matched direct pipeline compiler path");

	PipelineGraphBuilder builder;
	CompiledStream node;
	RuntimeParamCollector param_collector;
	if (bundle.precompiled_cache != nullptr)
		param_collector.specs = bundle.precompiled_cache->param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		bundle.physical_plan.type_registry,
		&builder,
		nullptr,
		nullptr,
		external_ctes,
		runtime_resolver,
		&param_binder,
		bundle.precompiled_cache.get(),
		reason_sink,
		multi_worker,
		pruned_scan_partitions};
	if (!CompileOptimizerNode(*bundle.physical_plan.root, lctx, node) || !node.valid())
	{
		lctx.Fail("root physical operator lowering produced invalid pipeline stream");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (!AttachOutputSink(node, lctx))
	{
		lctx.Fail("failed to attach root OutputSink matching target TupleDesc");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		pg_yaap::host_ops::TraceLogf(
			"pg_yaap: pipeline compiler finalized root_pid=%u cols=%zu schema=%zu",
			node.pipeline_id, node.cols.size(), node.schema.size());
	auto frozen = builder.Finalize(node.pipeline_id);
	if (frozen.empty())
	{
		lctx.Fail("PipelineGraphBuilder::Finalize failed (cycle or incomplete pipeline graph)");
		return yaap::core::FrozenCompiledPlan{};
	}
	out_param_specs = std::move(param_collector.specs);
	return frozen;
}

namespace compiler_detail {

namespace {

bool
CompileOptimizerNodeImpl(const PhysicalOperator &op,
                         LoweringContext &lctx,
                         CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		pg_yaap::host_ops::TraceLogf(
			"pg_yaap: CompileOptimizerNode op_type=%d outputs=%zu",
			static_cast<int>(op.type),
			op.outputs.size());
	switch (op.type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
			return CompileTableScanNode(static_cast<const PhysicalTableScan &>(op), lctx, out);
		case PhysicalOperatorType::HEAP_FETCH:
			return CompileHeapFetchNode(static_cast<const PhysicalHeapFetch &>(op), lctx, out);
		case PhysicalOperatorType::DUMMY_SCAN:
			return CompileDummyScanNode(static_cast<const PhysicalDummyScan &>(op), lctx, out);
		case PhysicalOperatorType::VALUES_SCAN:
			return CompileValuesScanNode(static_cast<const PhysicalValuesScan &>(op), lctx, out);

		case PhysicalOperatorType::FILTER:
		{
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			if (filter.children.size() != 1 || filter.children[0] == nullptr)
				return false;
			CompiledStream child;
			if (!CompileOptimizerNode(*filter.children[0], lctx, child) || !child.valid())
				return false;
			return ApplyCompiledFilters(std::move(child), filter.expressions, lctx, out);
		}

		case PhysicalOperatorType::PROJECTION:
			return CompileProjectionNode(static_cast<const PhysicalProjection &>(op), lctx, out);

		case PhysicalOperatorType::HASH_GROUP_BY:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileHashAggregateNode(static_cast<const PhysicalHashAggregate &>(op), lctx, out);
		}

		case PhysicalOperatorType::DISTINCT:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileDistinctNode(static_cast<const PhysicalDistinct &>(op), lctx, out);
		}

		case PhysicalOperatorType::SET_OPERATION:
			return CompileSetOperationNode(static_cast<const PhysicalSetOperation &>(op), lctx, out);

		case PhysicalOperatorType::WINDOW:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileWindowNode(static_cast<const PhysicalWindow &>(op), lctx, out);
		}

		case PhysicalOperatorType::HASH_JOIN:
			return CompileHashJoinNode(static_cast<const PhysicalHashJoin &>(op), lctx, out);

		case PhysicalOperatorType::RANGE_JOIN:
			return CompileRangeJoinNode(static_cast<const PhysicalRangeJoin &>(op), lctx, out);

		case PhysicalOperatorType::CROSS_PRODUCT:
			return CompileCrossProductNode(static_cast<const PhysicalCrossProduct &>(op), lctx, out);

		case PhysicalOperatorType::DELIM_SCAN:
			return CompileDelimScanNode(static_cast<const PhysicalDelimScan &>(op), lctx, out);

		case PhysicalOperatorType::MATERIALIZED_CTE:
			return CompileMaterializedCteNode(static_cast<const PhysicalMaterializedCTE &>(op), lctx, out);

		case PhysicalOperatorType::RECURSIVE_CTE:
		{
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
			if (rec.children.size() != 3 || rec.children[2] == nullptr ||
			    lctx.external_ctes == nullptr ||
			    lctx.external_ctes->count(rec.table_index.index) == 0)
				return false;
			return CompileOptimizerNode(*rec.children[2], lctx, out);
		}

		case PhysicalOperatorType::CTE_SCAN:
			return CompileCteScanNode(static_cast<const PhysicalCTEScan &>(op), lctx, out);

		case PhysicalOperatorType::ORDER_BY:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileOrderByNode(static_cast<const PhysicalOrderBy &>(op), lctx, out);
		}

		case PhysicalOperatorType::TOP_N:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileTopNNode(static_cast<const PhysicalTopN &>(op), lctx, out);
		}

		case PhysicalOperatorType::LIMIT:
			return CompileLimitNode(static_cast<const PhysicalLimit &>(op), lctx, out);

		case PhysicalOperatorType::EXPAND_ROWS:
			return CompileExpandRowsNode(static_cast<const PhysicalExpandRows &>(op), lctx, out);

		default:
			return false;
	}
}

}  // namespace

bool
CompileOptimizerNode(const PhysicalOperator &op,
                     LoweringContext &lctx,
                     CompiledStream &out)
{
	if (CompileOptimizerNodeImpl(op, lctx, out) && out.valid())
		return true;
	lctx.Fail(std::string("failed to lower operator ") + OptimizerOpTypeName(op));
	return false;
}

}  // namespace compiler_detail

}  // namespace pg_yaap
