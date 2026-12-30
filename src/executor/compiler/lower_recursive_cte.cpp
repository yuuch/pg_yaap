#include "compiler/lower_recursive_cte.hpp"

#include "compiler/compiled_expr_cache.hpp"
#include "compiler/pipeline_compiler_internal.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace pg_yaap {

using namespace compiler_detail;

namespace {

bool
LayoutsCompatible(const TupleDataLayoutSpec &a, const TupleDataLayoutSpec &b) noexcept
{
	if (a.columns.size() != b.columns.size() ||
	    a.aggregates.size() != b.aggregates.size() ||
	    a.row_width != b.row_width ||
	    a.validity_width != b.validity_width)
		return false;
	for (size_t i = 0; i < a.columns.size(); ++i)
	{
		const auto &ca = a.columns[i];
		const auto &cb = b.columns[i];
		if (ca.kind != cb.kind ||
		    ca.offset != cb.offset ||
		    ca.width != cb.width ||
		    ca.numeric_scale != cb.numeric_scale ||
		    ca.flags != cb.flags)
			return false;
	}
	return true;
}

bool
LayoutsExactEqual(const TupleDataLayoutSpec &a, const TupleDataLayoutSpec &b) noexcept
{
	if (!LayoutsCompatible(a, b))
		return false;
	for (size_t i = 0; i < a.columns.size(); ++i)
	{
		if (a.columns[i].src_col_idx != b.columns[i].src_col_idx)
			return false;
	}
	return true;
}

int8_t
SchemaNumericScale(const ColumnSchema &s)
{
	if (!pipeline::ColumnSchemaIsDecimal(s))
		return 0;
	if (s.logical_type.IsValid() &&
	    s.logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
		return s.logical_type.scale;
	return s.codec.scale;
}

bool
WrapBranchAsMaterializeSink(CompiledStream &br,
                            PipelineGraphBuilder &builder,
                            const std::vector<yaap::ColumnBinding> &expected_bindings,
                            const std::vector<ColumnSchema> &target_schema,
                            const TupleDataLayoutSpec &scan_layout)
{
	const size_t ncols = target_schema.size();
	if (!br.valid() || expected_bindings.size() != ncols)
		return false;

	std::vector<ColumnSchema> effective_schema;
	effective_schema.reserve(ncols);
	for (size_t c = 0; c < ncols; ++c)
	{
		BoundColumnRefExpression bound_expr(expected_bindings[c], std::string{}, std::string{});
		ColumnRef src_ref{};
		const ColumnSchema *src_col = nullptr;
		if (!LookupNamedExprInputColumn(&bound_expr, &br.outputs, br.cols, br.schema,
		                                src_ref, src_col) ||
		    src_col == nullptr)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf(
					"pg_yaap: recursive CTE branch failed to resolve binding (%zu,%zu)",
					expected_bindings[c].table_index.index,
					expected_bindings[c].column_index.index);
			return false;
		}
		effective_schema.push_back(*src_col);
	}

	yaap::core::ExprProgram cast_prog;
	uint16_t next_slot = NextFreeSlot(br.schema);

	for (size_t c = 0; c < ncols; ++c)
	{
		const ColumnSchema &src = effective_schema[c];
		const ColumnSchema &dst = target_schema[c];

		pipeline::TdcColumnKind src_kind{};
		pipeline::TdcColumnKind dst_kind{};
		if (!pipeline::compiler_layout::ColumnSchemaToTdc(src, src_kind) ||
		    !pipeline::compiler_layout::ColumnSchemaToTdc(dst, dst_kind))
			return false;

		const int8_t src_scale = SchemaNumericScale(src);
		const int8_t dst_scale = SchemaNumericScale(dst);
		const uint8_t src_flags = pipeline::compiler_layout::ColumnSchemaToTdcFlags(src);
		const uint8_t dst_flags = pipeline::compiler_layout::ColumnSchemaToTdcFlags(dst);

		if (src_kind == dst_kind && src_scale == dst_scale && src_flags == dst_flags)
			continue;

		if (next_slot >= kDataChunkMaxSlots)
			return false;

		const uint16_t dst_slot = next_slot++;
		if (!AppendColumnCastStep(src, dst, dst_slot, cast_prog))
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf(
					"pg_yaap: recursive CTE unsupported column cast phys %d -> %d on col %zu",
					static_cast<int>(src.storage_phys),
					static_cast<int>(dst.storage_phys),
					c);
			return false;
		}

		effective_schema[c] = dst;
		effective_schema[c].chunk_slot = dst_slot;
	}

	if (!cast_prog.exprs.empty())
	{
		pipeline::OpDescriptor proj_desc{};
		proj_desc.kind = pipeline::OpKind::PROJECTION;
		proj_desc.body.project.program = builder.arena().PackExprProgram(cast_prog);
		builder.AppendMidOp(br.pipeline_id, proj_desc, false);
	}

	TupleDataLayoutSpec branch_layout{};
	if (!BuildColumnOnlyLayout(effective_schema, branch_layout))
		return false;
	if (!LayoutsCompatible(branch_layout, scan_layout))
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf(
				"pg_yaap: recursive CTE branch layout mismatch (row_width %u vs %u)",
				branch_layout.row_width,
				scan_layout.row_width);
		return false;
	}

	const TupleDataLayoutSpec &chosen_layout =
		LayoutsExactEqual(branch_layout, scan_layout) ? scan_layout : branch_layout;
	const yaap::core::RelOffset layout_off = PackTupleDataLayout(builder.arena(), chosen_layout);
	if (layout_off.empty())
		return false;

	const pipeline::OperatorId sink_op_id = builder.AllocOperatorId();
	const pipeline::SharedChannelId sink_ch_id = builder.AllocChannel(
		sink_op_id,
		pipeline::SharedPayloadKind::EXTERNAL_MATERIALIZE,
		pipeline::kEpochOutputSpoolExternalKey);
	pipeline::OpDescriptor mat_sink{};
	mat_sink.kind = pipeline::OpKind::MATERIALIZE;
	mat_sink.operator_id = sink_op_id;
	mat_sink.shared_channel_id = sink_ch_id;
	mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_sink.body.materialize.layout = layout_off;
	builder.SetSinkPrebuilt(br.pipeline_id, mat_sink);
	return true;
}

bool
IsPurePassThroughProjection(const yaap::PhysicalOperator *op) noexcept
{
	if (op == nullptr || op->type != yaap::PhysicalOperatorType::PROJECTION)
		return false;
	const auto &proj = static_cast<const PhysicalProjection &>(*op);
	for (const yaap::Expression *expr : proj.select_list)
	{
		if (expr == nullptr || expr->type != yaap::ExpressionType::BOUND_COLUMN_REF)
			return false;
	}
	return true;
}

}  // namespace

bool
NodeContainsRecursiveCte(const yaap::PhysicalOperator *op) noexcept
{
	if (op == nullptr)
		return false;
	if (op->type == yaap::PhysicalOperatorType::RECURSIVE_CTE)
		return true;
	for (const auto &ch : op->children)
	{
		if (NodeContainsRecursiveCte(ch.get()))
			return true;
	}
	return false;
}

bool
PlanContainsRecursiveCte(const OptimizerPlanBundle &bundle)
{
	return NodeContainsRecursiveCte(bundle.physical_plan.root.get());
}

bool
TryExtractDirectOuterCteRowCap(const yaap::PhysicalOperator *consumer,
                               yaap::TableIndex cte_table_idx,
                               uint64_t &out_row_cap) noexcept
{
	const yaap::PhysicalOperator *cur = consumer;
	while (IsPurePassThroughProjection(cur) && cur->children.size() == 1)
		cur = cur->children[0].get();
	if (cur == nullptr || cur->type != yaap::PhysicalOperatorType::LIMIT ||
	    cur->children.size() != 1)
		return false;
	const auto &lim = static_cast<const yaap::PhysicalLimit &>(*cur);
	if (lim.with_ties || yaap::core::IsNullLimitConstantExpr(lim.limit_count))
		return false;
	uint64_t count_val = 0;
	if (!yaap::core::TryParseLimitConstantUInt64(lim.limit_count, count_val))
		return false;
	uint64_t offset_val = 0;
	if (!yaap::core::IsNullLimitConstantExpr(lim.limit_offset))
	{
		if (!yaap::core::TryParseLimitConstantUInt64(lim.limit_offset, offset_val))
			return false;
	}
	if (count_val > std::numeric_limits<uint64_t>::max() - offset_val)
		return false;

	const yaap::PhysicalOperator *below = lim.children[0].get();
	while (IsPurePassThroughProjection(below) && below->children.size() == 1)
		below = below->children[0].get();
	if (below == nullptr || below->type != yaap::PhysicalOperatorType::CTE_SCAN)
		return false;
	const auto &cte_scan = static_cast<const PhysicalCTEScan &>(*below);
	if (cte_scan.cte_index.index != cte_table_idx.index)
		return false;

	out_row_cap = count_val + offset_val;
	return true;
}

bool
BuildRecursiveCteScanSchemaAndLayout(
    const yaap::PhysicalRecursiveCTE &rec,
    const yaap::core::TypeRegistry &reg,
    std::vector<pipeline::ColumnSchema> &out_schema,
    pipeline::TupleDataLayoutSpec &out_layout)
{
	const size_t ncols = rec.output_types.size();
	if (ncols == 0 || ncols > kDataChunkMaxSlots ||
	    rec.output_bindings.size() != ncols ||
	    rec.recursive_output_bindings.size() != ncols)
		return false;

	out_schema.resize(ncols);
	for (size_t i = 0; i < ncols; ++i)
	{
		if (!MapLogicalTypeToColumnSchema(
				rec.output_types[i],
				reg,
				static_cast<uint16_t>(i),
				static_cast<int16_t>(i + 1),
				out_schema[i]))
			return false;
		out_schema[i].chunk_slot = static_cast<uint16_t>(i);
	}
	return BuildColumnOnlyLayout(out_schema, out_layout);
}

yaap::core::FrozenCompiledPlan
CompileRecursiveBranchEpochPlan(
    const yaap::PhysicalOperator &branch_op,
    const std::vector<yaap::ColumnBinding> &expected_bindings,
    const std::vector<pipeline::ColumnSchema> &target_schema,
    const pipeline::TupleDataLayoutSpec &scan_layout,
    const OptimizerPlanBundle &bundle,
    const std::map<size_t, ExternalCteSpool> &external_ctes,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    std::vector<yaap::core::RuntimeParamSpec> &inout_param_specs,
    std::string *out_failure_reason,
    const PrunedScanPartitionMap *pruned_scan_partitions)
{
	PipelineGraphBuilder builder;
	CompiledStream br;
	RuntimeParamCollector param_collector;
	param_collector.specs = inout_param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		bundle.physical_plan.type_registry,
		&builder,
		nullptr,
		nullptr,
		&external_ctes,
		runtime_resolver,
		&param_binder,
		bundle.precompiled_cache.get(),
		out_failure_reason,
		pruned_scan_partitions};
	if (!CompileOptimizerNode(branch_op, lctx, br) || !br.valid())
		return yaap::core::FrozenCompiledPlan{};
	if (!WrapBranchAsMaterializeSink(br, builder, expected_bindings, target_schema, scan_layout))
		return yaap::core::FrozenCompiledPlan{};
	auto ep_plan = builder.Finalize(br.pipeline_id);
	if (ep_plan.empty())
		return yaap::core::FrozenCompiledPlan{};
	VerifyCompiledPlanInvariants(ep_plan, target_schema.size(), /*require_output_sink=*/false);
	inout_param_specs = std::move(param_collector.specs);
	return ep_plan;
}

yaap::core::FrozenCompiledPlan
CompileExternalMaterializedCteEpochPlan(
    const yaap::PhysicalMaterializedCTE &cte,
    const OptimizerPlanBundle &bundle,
    const std::map<size_t, ExternalCteSpool> &external_ctes,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    std::vector<yaap::core::RuntimeParamSpec> &inout_param_specs,
    pipeline::TupleDataLayoutSpec &out_layout,
    std::vector<pipeline::ColumnSchema> &out_schema,
    uint32_t &out_estimated_groups,
    std::string *out_failure_reason,
    const PrunedScanPartitionMap *pruned_scan_partitions)
{
	if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.output_bindings.empty())
		return yaap::core::FrozenCompiledPlan{};

	PipelineGraphBuilder builder;
	CompiledStream producer_out;
	RuntimeParamCollector param_collector;
	param_collector.specs = inout_param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		bundle.physical_plan.type_registry,
		&builder,
		nullptr,
		nullptr,
		&external_ctes,
		runtime_resolver,
		&param_binder,
		bundle.precompiled_cache.get(),
		out_failure_reason,
		pruned_scan_partitions};
	if (!CompileOptimizerNode(*cte.children[0], lctx, producer_out) || !producer_out.valid())
		return yaap::core::FrozenCompiledPlan{};

	std::vector<ColumnRef> materialize_cols;
	out_schema.clear();
	materialize_cols.reserve(cte.output_bindings.size());
	out_schema.reserve(cte.output_bindings.size());

	for (const auto &binding : cte.output_bindings)
	{
		BoundColumnRefExpression bound_expr(binding, std::string{}, std::string{});
		ColumnRef src_ref{};
		const ColumnSchema *src_col = nullptr;
		if (!LookupNamedExprInputColumn(&bound_expr,
		                                &producer_out.outputs,
		                                producer_out.cols,
		                                producer_out.schema,
		                                src_ref,
		                                src_col) ||
		    src_col == nullptr)
			return yaap::core::FrozenCompiledPlan{};
		out_schema.push_back(*src_col);
		AppendUniqueColumnRef(src_ref, materialize_cols);
	}

	if (!BuildHashGroupLayout(materialize_cols,
	                          producer_out.cols,
	                          producer_out.schema,
	                          {}, {}, {},
	                          out_layout))
		return yaap::core::FrozenCompiledPlan{};
	pipeline::TupleDataLayoutEnableValidity(&out_layout);
	const yaap::core::RelOffset layout_off = PackTupleDataLayout(builder.arena(), out_layout);
	if (layout_off.empty())
		return yaap::core::FrozenCompiledPlan{};

	const pipeline::OperatorId sink_op_id = builder.AllocOperatorId();
	const pipeline::SharedChannelId sink_ch_id = builder.AllocChannel(
		sink_op_id,
		pipeline::SharedPayloadKind::EXTERNAL_MATERIALIZE,
		pipeline::kEpochOutputSpoolExternalKey);
	pipeline::OpDescriptor mat_sink{};
	mat_sink.kind = pipeline::OpKind::MATERIALIZE;
	mat_sink.operator_id = sink_op_id;
	mat_sink.shared_channel_id = sink_ch_id;
	mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_sink.body.materialize.layout = layout_off;
	builder.SetSinkPrebuilt(producer_out.pipeline_id, mat_sink);

	auto ep_plan = builder.Finalize(producer_out.pipeline_id);
	if (ep_plan.empty())
		return yaap::core::FrozenCompiledPlan{};
	VerifyCompiledPlanInvariants(ep_plan, materialize_cols.size(), /*require_output_sink=*/false);
	out_estimated_groups = producer_out.estimated_groups;
	inout_param_specs = std::move(param_collector.specs);
	return ep_plan;
}

namespace compiler_detail {

bool
DryRunValidateRecursiveCtePlan(const OptimizerPlanBundle &bundle,
                               RuntimeParamCollector &collector,
                               std::string *out_failure_reason)
{
	if (bundle.physical_plan.Empty())
		return false;

	auto heap_res = yaap::core::ChunkMemoryResource::FromOps(
		&yaap::core::DefaultChunkAllocatorOps(), nullptr);
	std::map<size_t, ExternalCteSpool> dry_external_ctes;
	std::string compile_err;

	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return collector.Bind(expr, out_slot_idx, out_type);
		};

	auto dry_compile_branch = [&](const yaap::PhysicalOperator &branch_op,
	                              const std::vector<yaap::ColumnBinding> &expected_bindings,
	                              const std::vector<ColumnSchema> &target_schema,
	                              const TupleDataLayoutSpec &scan_layout) -> bool {
		PipelineGraphBuilder builder(heap_res);
		CompiledStream br;
		LoweringContext lctx{
			bundle.physical_plan.type_registry,
			&builder,
			nullptr,
			nullptr,
			&dry_external_ctes,
			nullptr,
			&param_binder,
			nullptr,
			&compile_err,
			nullptr};
		if (!CompileOptimizerNode(branch_op, lctx, br) || !br.valid())
			return false;
		if (!WrapBranchAsMaterializeSink(br, builder, expected_bindings, target_schema, scan_layout))
			return false;
		auto ep_plan = builder.Finalize(br.pipeline_id);
		if (ep_plan.empty())
			return false;
		VerifyCompiledPlanInvariants(ep_plan, target_schema.size(), /*require_output_sink=*/false);
		return true;
	};

	auto dry_compile_external_mat_cte = [&](const PhysicalMaterializedCTE &cte) -> bool {
		if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.output_bindings.empty())
			return false;
		PipelineGraphBuilder builder(heap_res);
		CompiledStream producer_out;
		LoweringContext lctx{
			bundle.physical_plan.type_registry,
			&builder,
			nullptr,
			nullptr,
			&dry_external_ctes,
			nullptr,
			&param_binder,
			nullptr,
			&compile_err,
			nullptr};
		if (!CompileOptimizerNode(*cte.children[0], lctx, producer_out) || !producer_out.valid())
			return false;

		std::vector<ColumnRef> materialize_cols;
		std::vector<ColumnSchema> cte_output_schema;
		materialize_cols.reserve(cte.output_bindings.size());
		cte_output_schema.reserve(cte.output_bindings.size());
		for (const auto &binding : cte.output_bindings)
		{
			BoundColumnRefExpression bound_expr(binding, std::string{}, std::string{});
			ColumnRef src_ref{};
			const ColumnSchema *src_col = nullptr;
			if (!LookupNamedExprInputColumn(&bound_expr, &producer_out.outputs,
			                                producer_out.cols, producer_out.schema,
			                                src_ref, src_col) ||
			    src_col == nullptr)
				return false;
			cte_output_schema.push_back(*src_col);
			AppendUniqueColumnRef(src_ref, materialize_cols);
		}
		TupleDataLayoutSpec layout{};
		if (!BuildHashGroupLayout(materialize_cols, producer_out.cols, producer_out.schema,
		                          {}, {}, {}, layout))
			return false;
		pipeline::TupleDataLayoutEnableValidity(&layout);
		const yaap::core::RelOffset layout_off = PackTupleDataLayout(builder.arena(), layout);
		if (layout_off.empty())
			return false;
		const pipeline::OperatorId sink_op_id = builder.AllocOperatorId();
		const pipeline::SharedChannelId sink_ch_id = builder.AllocChannel(
			sink_op_id,
			pipeline::SharedPayloadKind::EXTERNAL_MATERIALIZE,
			pipeline::kEpochOutputSpoolExternalKey);
		pipeline::OpDescriptor mat_sink{};
		mat_sink.kind = pipeline::OpKind::MATERIALIZE;
		mat_sink.operator_id = sink_op_id;
		mat_sink.shared_channel_id = sink_ch_id;
		mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
		mat_sink.body.materialize.layout = layout_off;
		builder.SetSinkPrebuilt(producer_out.pipeline_id, mat_sink);
		auto ep_plan = builder.Finalize(producer_out.pipeline_id);
		if (ep_plan.empty())
			return false;
		VerifyCompiledPlanInvariants(
			ep_plan, materialize_cols.size(), /*require_output_sink=*/false);

		dry_external_ctes[cte.table_index.index] = ExternalCteSpool{
			layout,
			0u,
			static_cast<uint64_t>(cte.table_index.index),
			std::move(cte_output_schema),
			producer_out.estimated_groups};
		return true;
	};

	auto walk_recursive = [&](auto &self, const yaap::PhysicalOperator *op) -> bool {
		if (op == nullptr)
			return true;
		if (op->type == yaap::PhysicalOperatorType::RECURSIVE_CTE)
		{
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(*op);
			if (rec.children.size() != 3 ||
			    rec.children[0] == nullptr ||
			    rec.children[1] == nullptr ||
			    rec.children[2] == nullptr)
				return false;
			if (!self(self, rec.children[0].get()) ||
			    !self(self, rec.children[1].get()))
				return false;
			std::vector<ColumnSchema> scan_schema;
			TupleDataLayoutSpec scan_layout{};
			if (!BuildRecursiveCteScanSchemaAndLayout(
					rec, bundle.physical_plan.type_registry, scan_schema, scan_layout))
				return false;
			const uint32_t est_groups =
				static_cast<uint32_t>(std::max<size_t>(1, rec.estimated_cardinality));
			if (!dry_compile_branch(*rec.children[0], rec.output_bindings, scan_schema, scan_layout))
				return false;
			dry_external_ctes[rec.working_table_index.index] = ExternalCteSpool{
				scan_layout,
				0u,
				static_cast<uint64_t>(rec.working_table_index.index),
				scan_schema,
				est_groups};
			const bool step_ok = dry_compile_branch(
				*rec.children[1], rec.recursive_output_bindings, scan_schema, scan_layout);
			dry_external_ctes.erase(rec.working_table_index.index);
			if (!step_ok)
				return false;
			dry_external_ctes[rec.table_index.index] = ExternalCteSpool{
				scan_layout,
				0u,
				static_cast<uint64_t>(rec.table_index.index),
				std::move(scan_schema),
				est_groups};
			return self(self, rec.children[2].get());
		}
		if (op->type == yaap::PhysicalOperatorType::MATERIALIZED_CTE)
		{
			const auto &cte = static_cast<const PhysicalMaterializedCTE &>(*op);
			if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr)
				return false;
			if (!self(self, cte.children[0].get()))
				return false;
			if (NodeContainsRecursiveCte(cte.children[1].get()) &&
			    dry_external_ctes.count(cte.table_index.index) == 0)
			{
				if (!dry_compile_external_mat_cte(cte))
					return false;
			}
			return self(self, cte.children[1].get());
		}
		for (const auto &ch : op->children)
		{
			if (!self(self, ch.get()))
				return false;
		}
		return true;
	};

	if (!walk_recursive(walk_recursive, bundle.physical_plan.root.get()))
	{
		if (out_failure_reason != nullptr)
		{
			*out_failure_reason = !compile_err.empty()
				? std::move(compile_err)
				: "recursive CTE branch failed plan-time dry-run pipeline compilation";
		}
		return false;
	}

	PipelineGraphBuilder root_builder(heap_res);
	CompiledStream root_stream;
	LoweringContext root_lctx{
		bundle.physical_plan.type_registry,
		&root_builder,
		nullptr,
		nullptr,
		&dry_external_ctes,
		nullptr,
		&param_binder,
		nullptr,
		&compile_err,
		nullptr};
	yaap::core::FrozenCompiledPlan root_plan;
	if (CompileOptimizerNode(*bundle.physical_plan.root, root_lctx, root_stream) &&
	    root_stream.valid() &&
	    AttachOutputSink(root_stream, root_lctx))
	{
		root_plan = root_builder.Finalize(root_stream.pipeline_id);
	}
	if (root_plan.empty())
	{
		if (out_failure_reason != nullptr)
		{
			*out_failure_reason = !compile_err.empty()
				? std::move(compile_err)
				: "recursive CTE consumer failed plan-time dry-run pipeline compilation";
		}
		return false;
	}
	VerifyCompiledPlanInvariants(root_plan, root_stream.schema.size(), /*require_output_sink=*/true);
	return true;
}

}  // namespace compiler_detail

}  // namespace pg_yaap
