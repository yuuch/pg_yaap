#include "compiler/pipeline_compiler_internal.hpp"

#include <algorithm>

namespace pg_yaap::compiler_detail {

bool
CompileHashAggregateNode(const PhysicalHashAggregate &agg,
						 LoweringContext &lctx,
						 CompiledStream &out)
{
	if (agg.children.size() != 1 || agg.children[0] == nullptr || lctx.builder == nullptr)
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer agg rejected: invalid child/builder");
		return false;
	}
	CompiledStream child;
	if (!CompileOptimizerNode(*agg.children[0], lctx, child) || !child.valid())
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer agg rejected: child translation failed");
		return false;
	}
	AggBuildState agg_state;
	TupleDataLayoutInit(&agg_state.hash_layout);
	uint16_t next_slot = NextFreeSlot(child.schema);
	const auto &reg = lctx.type_registry;
	std::vector<ColumnRef> effective_cols = child.cols;
	std::vector<ColumnSchema> effective_schema = child.schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> effective_outputs = child.outputs;

	for (const auto &pp : agg.pre_projections)
	{
		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(pp.expr,
								  agg_state.expr_program,
								  next_slot,
								  &child.outputs,
								  child.cols,
								  child.schema,
								  &agg_state.materialized_exprs,
								  comp_res,
								  false,
								  lctx.runtime_resolver,
								  lctx.runtime_param_binder))
			return false;
		if (pp.expr != nullptr && pp.expr->type != ExpressionType::BOUND_COLUMN_REF)
		{
			agg_state.materialized_exprs.push_back(MaterializedOptExpr{
				pp.expr, comp_res.type, comp_res.phys, comp_res.numeric_scale, comp_res.slot});
		}
		ColumnSchema mapped{};
		if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
			return false;
		effective_cols.push_back(pp.binding);
		effective_schema.push_back(mapped);
		effective_outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			pp.binding, "agg_pre", "in", comp_res.type});
	}

	for (Expression *expr : agg.expressions)
	{
		const auto *bound_agg = dynamic_cast<const BoundAggregateExpression *>(expr);
		if (bound_agg == nullptr)
			return false;
		ClassifiedOptimizerAgg classified{};
		if (!ClassifyOptimizerAggregate(bound_agg,
										&effective_outputs,
										effective_cols,
										effective_schema,
										reg,
										agg_state.expr_program,
										agg_state.materialized_exprs,
										next_slot,
										classified,
										lctx.runtime_resolver,
										lctx.runtime_param_binder))
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer agg rejected: aggregate classify failed fn=%s",
					 bound_agg != nullptr ? bound_agg->function_name.c_str() : "<null>");
			return false;
		}
		agg_state.agg_input_cols.push_back(classified.input_col_idx);
		agg_state.agg_kinds.push_back(classified.kind);
		agg_state.agg_numeric_scales.push_back(classified.numeric_scale);
		agg_state.agg_out_types.push_back(classified.out_type);
		agg_state.agg_input_phys.push_back(classified.input_phys);
		agg_state.agg_output_phys.push_back(classified.output_phys);
		agg_state.agg_input_is_string.push_back(classified.input_is_string ? 1 : 0);
		agg_state.agg_input_flags.push_back(classified.input_flags);
		agg_state.agg_state_widths.push_back(classified.state_width);
		agg_state.agg_state_aligns.push_back(classified.state_align);
		agg_state.agg_hashes.push_back(classified.agg_hash);
		agg_state.agg_collations.push_back(classified.collation_oid);
		agg_state.classified_aggs.push_back(std::move(classified));
	}

	std::vector<ColumnRef> group_cols;
	group_cols.reserve(agg.groups.size());
	agg_state.group_schemas.reserve(agg.groups.size());
	for (size_t group_idx = 0; group_idx < agg.groups.size(); ++group_idx)
	{
		const auto *group_col = dynamic_cast<const BoundColumnRefExpression *>(agg.groups[group_idx]);
		if (group_col == nullptr)
			return false;
		ColumnRef input_ref{};
		const ColumnSchema *input_col = nullptr;
		if ((!LookupNamedExprInputColumn(group_col,
										 &effective_outputs,
										 effective_cols,
										 effective_schema,
										 input_ref,
										 input_col) ||
			 input_col == nullptr) &&
			(!LookupBindingColumn(group_col->binding,
								  effective_cols,
								  effective_schema,
								  input_ref,
								  input_col) ||
			 input_col == nullptr))
		{
			return false;
		}
		ColumnSchema group_schema = *input_col;
		if (group_col->return_type.IsValid() &&
			group_col->return_type.id == group_schema.logical_type.id &&
			group_col->return_type.StoragePhysicalType() == group_schema.logical_type.StoragePhysicalType())
		{
			const uint16_t preserved_single_byte = group_schema.logical_type.flags & yaap::core::kFlagBpcharSingleByte;
			group_schema.logical_type.collation_tag = group_col->return_type.collation_tag;
			group_schema.logical_type.capabilities = group_col->return_type.capabilities;
			group_schema.logical_type.flags = static_cast<uint16_t>(
				(group_col->return_type.flags & ~yaap::core::kFlagBpcharSingleByte) | preserved_single_byte);
		}
		group_cols.push_back(input_ref);
		agg_state.group_schemas.push_back(group_schema);
	}

	if (!BuildHashGroupLayout(group_cols,
							  group_cols,
							  agg_state.group_schemas,
							  agg_state.agg_input_cols,
							  agg_state.agg_kinds,
							  agg_state.agg_numeric_scales,
							  agg_state.hash_layout,
							  &agg_state.agg_state_widths,
							  &agg_state.agg_state_aligns,
							  &agg_state.agg_hashes))
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer agg rejected: BuildHashGroupLayout failed groups=%zu aggs=%zu",
				 group_cols.size(), agg_state.agg_input_cols.size());
		return false;
	}
	for (size_t i = 0; i < agg_state.classified_aggs.size() && i < agg_state.hash_layout.aggregates.size(); ++i)
	{
		const auto &c = agg_state.classified_aggs[i];
		pg_yaap::pipeline::TdcAggregateDesc &d = agg_state.hash_layout.aggregates[i];
		d.input_is_string = c.input_is_string ? 1 : 0;
		d.input_phys = yaap::core::CanonicalBankType(c.input_phys);
		d.input2_phys = yaap::core::CanonicalBankType(c.input2_phys);
		d.output_phys = yaap::core::CanonicalBankType(c.output_phys);
		d.input_flags = c.input_flags;
		d.input2_flags = c.input2_flags;
		d.collation_oid = c.collation_oid;
		d.src_col2_idx = c.src_col2_idx;
		d.filter_col_idx = c.filter_col_idx;
		d.direct_col_idx = c.direct_col_idx;
		d.direct_param_slot = c.direct_param_slot;
		d.agg_flags = c.agg_flags;
		d.list_subkind = c.list_subkind;
		d.input_numeric_scale = c.input_numeric_scale;
		d.elem_type_oid = c.elem_type_oid;
		d.elem_typmod = c.elem_typmod;
		d.const_direct_f64 = c.const_direct_f64;
		if (!c.order_keys.empty())
		{
			if (agg_state.hash_layout.agg_order_keys.size() + c.order_keys.size() > UINT16_MAX)
				return false;
			d.order_key_offset = static_cast<uint16_t>(agg_state.hash_layout.agg_order_keys.size());
			d.order_key_count = static_cast<uint16_t>(c.order_keys.size());
			for (const auto &ok : c.order_keys)
				agg_state.hash_layout.agg_order_keys.push_back(ok);
		}
		if (!c.distinct_cols.empty())
		{
			if (agg_state.hash_layout.agg_distinct_cols.size() + c.distinct_cols.size() > UINT16_MAX)
				return false;
			d.distinct_col_offset = static_cast<uint16_t>(agg_state.hash_layout.agg_distinct_cols.size());
			d.distinct_col_count = static_cast<uint16_t>(c.distinct_cols.size());
			for (const auto &dc : c.distinct_cols)
				agg_state.hash_layout.agg_distinct_cols.push_back(dc);
		}
	}
	if (agg.exec_strategy == yaap::PhysicalHashAggStrategy::PERFECT_HASH &&
	    agg.perfect_hash_capacity > 0)
	{
		agg_state.perfect_hash_capacity = agg.perfect_hash_capacity;
	}

	if (!agg_state.expr_program.exprs.empty())
	{
		pipeline::OpDescriptor proj_desc{};
		proj_desc.kind = pipeline::OpKind::PROJECTION;
		proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(agg_state.expr_program);
		lctx.builder->AppendMidOp(child.pipeline_id, proj_desc, false);
	}

	const yaap::core::RelOffset hash_layout_off = PackTupleDataLayout(lctx.builder->arena(), agg_state.hash_layout);
	if (hash_layout_off.empty())
		return false;
	for (const ColumnRef &ref : group_cols)
	{
		const ColumnSchema *col = nullptr;
		if (!LookupRawColumn(ref, effective_cols, effective_schema, col) || col == nullptr)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer agg rejected: missing group key column");
			return false;
		}
	}
	pipeline::OpDescriptor agg_desc{};
	agg_desc.kind = (agg_state.perfect_hash_capacity > 0)
		? pipeline::OpKind::PERFECT_HASH_AGGREGATE
		: pipeline::OpKind::HASH_AGGREGATE;
	pipeline::HashAggOpBody &agg_body = (agg_desc.kind == pipeline::OpKind::PERFECT_HASH_AGGREGATE)
		? agg_desc.body.perfect_hash_agg
		: agg_desc.body.hash_agg;
	agg_body.layout = hash_layout_off;
	agg_body.max_groups = std::max<uint32_t>(1024u, static_cast<uint32_t>(agg.estimated_cardinality));
	agg_body.perfect_hash_capacity = agg_state.perfect_hash_capacity;

	out.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, agg_desc);
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, agg.estimated_cardinality));
	if (!BuildOptimizerAggOutput(agg, &effective_outputs, effective_cols, effective_schema, agg_state, reg, out.cols, out.schema))
		return false;
	std::vector<ColumnRef> raw_output_cols;
	raw_output_cols.reserve(agg.outputs.size());
	for (const auto &output : agg.outputs)
		raw_output_cols.push_back(output.binding);
	if (!BuildOrderedOutputBindingsForRefs(out.cols, raw_output_cols, agg.outputs, out.outputs))
		return false;
	return true;
}

}  // namespace pg_yaap::compiler_detail
