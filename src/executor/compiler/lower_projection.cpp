#include "compiler/pipeline_compiler_internal.hpp"

namespace pg_yaap::compiler_detail {

static bool
LookupProjectionInputColumn(const BoundColumnRefExpression *expr,
							const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
							const std::vector<ColumnRef> &cols,
							const std::vector<ColumnSchema> &schema,
							ColumnRef &out_ref,
							const ColumnSchema *&out_col)
{
	if (expr == nullptr)
		return false;

	return LookupNamedExprInputColumn(expr, outputs, cols, schema, out_ref, out_col);
}

static bool
TryBuildPureProjection(const PhysicalProjection &projection,
					   const yaap::core::TypeRegistry &reg,
					   CompiledStream &child,
					   CompiledStream &out)
{
	if (projection.outputs.size() != projection.select_list.size() ||
	    projection.select_list.empty() ||
	    child.cols.size() != child.schema.size())
		return false;

	std::vector<ColumnRef> output_cols;
	std::vector<ColumnSchema> new_schema;
	std::vector<uint8_t> seen_slot(kDataChunkMaxSlots, 0);
	output_cols.reserve(projection.select_list.size());
	new_schema.reserve(projection.select_list.size());
	for (size_t idx = 0; idx < projection.select_list.size(); ++idx)
	{
		Expression *expr = projection.select_list[idx];
		const yaap::core::LogicalType *reinterpret_target = nullptr;
		while (expr != nullptr && expr->type == ExpressionType::BOUND_CAST)
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			if (!cast->bound_fn.IsNative() ||
				cast->bound_fn.native_kernel_id != yaap::core::NativeKernelId::kCastReinterpret ||
				cast->child == nullptr ||
				!cast->return_type.IsValid() ||
				!cast->child->return_type.IsValid() ||
				cast->return_type.StoragePhysicalType() != cast->child->return_type.StoragePhysicalType())
			{
				break;
			}
			if (reinterpret_target == nullptr)
				reinterpret_target = &cast->return_type;
			expr = cast->child.get();
		}
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr);
		if (col_expr == nullptr)
			return false;
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupProjectionInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, col) || col == nullptr)
			return false;
		if (col->chunk_slot >= kDataChunkMaxSlots || seen_slot[col->chunk_slot] != 0)
			return false;
		if (!col_expr->return_type.ExactEquals(col->logical_type))
			return false;
		ColumnSchema out_col = *col;
		if (reinterpret_target != nullptr)
		{
			if (reinterpret_target->StoragePhysicalType() != col->storage_phys)
				return false;
			if (!MapProjectedExprSchema(*reinterpret_target, reg, col->chunk_slot, out_col) ||
				out_col.storage_phys != col->storage_phys)
				return false;
		}
		seen_slot[col->chunk_slot] = 1;
		output_cols.push_back(projection.outputs[idx].binding);
		new_schema.push_back(out_col);
	}
	out.pipeline_id = child.pipeline_id;
	out.cols = std::move(output_cols);
	out.schema = std::move(new_schema);
	out.outputs = projection.outputs;
	out.estimated_groups = child.estimated_groups;
	return true;
}

bool
CompileProjectionFromStream(const PhysicalProjection &projection,
							LoweringContext &lctx,
							CompiledStream &child,
							CompiledStream &out,
							uint16_t min_free_slot)
{
	if (lctx.builder == nullptr || projection.select_list.size() != projection.outputs.size())
		return false;

	if (TryBuildPureProjection(projection, lctx.type_registry, child, out))
		return true;

	yaap::core::ExprProgram program;
	std::vector<ColumnSchema> out_schema;
	out_schema.reserve(projection.select_list.size());
	uint16_t next_slot = std::max<uint16_t>(NextFreeSlot(child.schema), min_free_slot);
	const auto &reg = lctx.type_registry;
	for (Expression *expr : projection.select_list)
	{
		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(expr, program, next_slot, &child.outputs,
								  child.cols, child.schema, nullptr,
								  comp_res, false, lctx.runtime_resolver, lctx.runtime_param_binder))
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			{
				if (expr->type == ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
					pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer projection missing bound col=(%zu,%zu) child_cols=%zu",
						 col_expr->binding.table_index.index,
						 col_expr->binding.column_index.index,
						 child.cols.size());
				}
				else if (expr->type == ExpressionType::BOUND_FUNCTION)
				{
					pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer projection rejected: expr compile failed fn=%s children=%zu",
						 static_cast<const BoundFunctionExpression *>(expr)->function_name.c_str(),
						 static_cast<const BoundFunctionExpression *>(expr)->children.size());
				}
				else if (expr->type == ExpressionType::BOUND_AGGREGATE)
				{
					pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer projection rejected: expr compile failed agg=%s",
						 static_cast<const BoundAggregateExpression *>(expr)->function_name.c_str());
				}
				else
				{
					pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer projection rejected: expr compile failed type=%d",
						 static_cast<int>(expr->type));
				}
			}
			return false;
		}
		ColumnSchema mapped{};
		if (expr->type == ExpressionType::BOUND_COLUMN_REF)
		{
			ColumnRef ref{};
			const ColumnSchema *source_col = nullptr;
			const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
			if (!LookupProjectionInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, source_col) ||
				source_col == nullptr)
			{
				if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
					pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer projection rejected: missing source schema for bound col=(%zu,%zu)",
						 col_expr->binding.table_index.index,
						 col_expr->binding.column_index.index);
				return false;
			}
			mapped = *source_col;
			mapped.chunk_slot = comp_res.slot;
			if (comp_res.type.IsValid() &&
				comp_res.type.id == mapped.logical_type.id &&
				comp_res.type.StoragePhysicalType() == mapped.logical_type.StoragePhysicalType())
			{
				const uint16_t preserved_single_byte = mapped.logical_type.flags & yaap::core::kFlagBpcharSingleByte;
				mapped.logical_type.collation_tag = comp_res.type.collation_tag;
				mapped.logical_type.capabilities = comp_res.type.capabilities;
				mapped.logical_type.flags = static_cast<uint16_t>(
					(comp_res.type.flags & ~yaap::core::kFlagBpcharSingleByte) | preserved_single_byte);
			}
		}
		else if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer projection rejected: schema mapping failed type=%s slot=%u scale=%d",
					 comp_res.type.ToString().c_str(), comp_res.slot, comp_res.numeric_scale);
			return false;
		}
		out_schema.push_back(mapped);
	}

	pipeline::OpDescriptor proj_desc{};
	proj_desc.kind = pipeline::OpKind::PROJECTION;
	proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(program);
	lctx.builder->AppendMidOp(child.pipeline_id, proj_desc, false);

	out.pipeline_id = child.pipeline_id;
	out.schema = std::move(out_schema);
	out.outputs = projection.outputs;
	out.cols.clear();
	out.cols.reserve(projection.outputs.size());
	for (const auto &oc : projection.outputs)
		out.cols.push_back(oc.binding);
	out.estimated_groups = child.estimated_groups;
	return true;
}

bool
CompileProjectionNode(const PhysicalProjection &projection,
					  LoweringContext &lctx,
					  CompiledStream &out)
{
	if (projection.children.size() != 1 || projection.children[0] == nullptr ||
	    lctx.builder == nullptr || projection.select_list.size() != projection.outputs.size())
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer projection rejected: invalid child/output shape");
		return false;
	}
	CompiledStream child;
	if (!CompileOptimizerNode(*projection.children[0], lctx, child) || !child.valid())
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer projection rejected: child translation failed");
		return false;
	}
	return CompileProjectionFromStream(projection, lctx, child, out, 0);
}

}  // namespace pg_yaap::compiler_detail
