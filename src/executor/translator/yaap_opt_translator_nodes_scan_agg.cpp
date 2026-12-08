#include "translator/yaap_pipeline_init_internal.hpp"
#include "postgres/binding/partition_pruner.hpp"

extern "C" {
#include "storage/lmgr.h"
}

namespace pg_yaap::optimizer_translator_detail {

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
LookupProjectionPassthroughColumn(const ColumnRef &ref,
								  const std::vector<yaap::PhysicalOperator::OutputColumn> &outputs,
								  const std::vector<ColumnRef> &cols,
								  const std::vector<ColumnSchema> &schema,
								  const ColumnSchema *&out_col,
								  const yaap::PhysicalOperator::OutputColumn *&out_output)
{
	out_col = nullptr;
	out_output = nullptr;
	for (size_t i = 0; i < cols.size() && i < schema.size(); ++i)
	{
		if (ref == cols[i])
		{
			out_col = &schema[i];
			if (i < outputs.size())
				out_output = &outputs[i];
			return true;
		}
	}
	for (size_t i = 0; i < outputs.size() && i < schema.size(); ++i)
	{
		if (ref != outputs[i].binding)
			continue;
		out_col = &schema[i];
		out_output = &outputs[i];
		return true;
	}
	return false;
}

static bool
TryBuildPureProjection(const PhysicalProjection &projection,
					   const PhysicalOperator *source_op,
					   const std::vector<Expression *> &select_list,
					   const std::vector<ColumnRef> *required_output_cols,
					   OptimizerNodeTranslation &child,
					   OptimizerNodeTranslation &out)
{
	if (select_list.size() != child.cols.size() || child.cols.size() != child.schema.size())
		return false;

	std::vector<ColumnRef> raw_output_cols;
	std::vector<ColumnSchema> new_schema;
	raw_output_cols.reserve(select_list.size());
	new_schema.reserve(select_list.size());
	for (size_t idx = 0; idx < select_list.size(); ++idx)
	{
		Expression *expr = select_list[idx];
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr);
		if (col_expr == nullptr)
			return false;
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupProjectionInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, col) || col == nullptr)
			return false;
		if (ref != child.cols[idx] ||
			col->chunk_slot != child.schema[idx].chunk_slot ||
			col->storage_phys != child.schema[idx].storage_phys ||
			pg_yaap::pipeline::ColumnSchemaIsDecimal(*col) !=
				pg_yaap::pipeline::ColumnSchemaIsDecimal(child.schema[idx]) ||
			pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*col) !=
				pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(child.schema[idx]) ||
			!col->logical_type.ExactEquals(child.schema[idx].logical_type) ||
			col->typmod != child.schema[idx].typmod)
			return false;
		raw_output_cols.push_back(ColumnRef{
			projection.table_index,
			yaap::ProjectionIndex{raw_output_cols.size()}});
		new_schema.push_back(*col);
	}
	out.op = std::move(child.op);
	out.cols = BuildParentFacingOutputCols(raw_output_cols, required_output_cols);
	out.schema = std::move(new_schema);
	out.outputs = projection.outputs;
	if (pg_yaap_trace_hooks)
	{
		elog(LOG,
			 "pg_yaap: pure projection table_index=%zu required=%zu raw=%zu out=%zu",
			 projection.table_index.index,
			 required_output_cols != nullptr ? required_output_cols->size() : 0,
			 raw_output_cols.size(),
			 out.cols.size());
		for (size_t i = 0; i < out.cols.size(); ++i)
			elog(LOG,
				 "pg_yaap: pure projection out_col[%zu]=(%zu,%zu)",
				 i,
				 out.cols[i].table_index.index,
				 out.cols[i].column_index.index);
	}
	if (pg_yaap_trace_hooks && out.outputs.size() != out.cols.size())
		elog(LOG,
			 "pg_yaap: pure projection output mismatch table_index=%zu out_cols=%zu out_outputs=%zu child_cols=%zu child_outputs=%zu",
			 projection.table_index.index,
			 out.cols.size(),
			 out.outputs.size(),
			 child.cols.size(),
			 child.outputs.size());
	out.estimated_groups = child.estimated_groups;
	return true;
}

bool
TranslateProjectionNode(const PhysicalProjection &projection,
						LoweringContext &lctx,
						const std::vector<ColumnRef> *required_output_cols,
						OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (projection.children.size() != 1 || projection.children[0] == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer projection rejected: invalid child shape");
		return false;
	}
	OptimizerNodeTranslation child;
	std::vector<ColumnRef> child_required;
	std::vector<Expression *> selected_select_list;
	std::vector<size_t> selected_select_indices;
	if (required_output_cols == nullptr || required_output_cols->empty())
	{
		for (size_t idx = 0; idx < projection.select_list.size(); ++idx)
		{
			selected_select_indices.push_back(idx);
			selected_select_list.push_back(projection.select_list[idx]);
		}
	}
	else
	{
		for (size_t idx = 0; idx < projection.select_list.size(); ++idx)
		{
			const ColumnRef projected_ref{
				projection.table_index,
				yaap::ProjectionIndex{idx}};
			for (const ColumnRef &required : *required_output_cols)
			{
				if (required == projected_ref)
				{
					selected_select_indices.push_back(idx);
					selected_select_list.push_back(projection.select_list[idx]);
					break;
				}
			}
		}
	}
	std::vector<ColumnRef> hidden_passthrough_candidates;
	if (required_output_cols != nullptr)
	{
		for (const ColumnRef &ref : *required_output_cols)
		{
			if (ref.table_index == projection.table_index &&
				ref.column_index.index < projection.select_list.size())
				continue;
			AppendUniqueColumnRef(ref, hidden_passthrough_candidates);
		}
	}
	for (Expression *expr : selected_select_list)
		CollectReferencedSourceColumns(expr, projection.children[0].get(), child_required);
	for (const ColumnRef &ref : hidden_passthrough_candidates)
		AppendUniqueColumnRef(ref, child_required);
	const std::vector<ColumnRef> *child_required_ptr =
		child_required.empty() ? nullptr : &child_required;
	if (!TranslateOptimizerNode(*projection.children[0], lctx, child_required_ptr, child) || child.op == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer projection rejected: child translation failed");
		return false;
	}
	if (pg_yaap_trace_hooks)
	{
		elog(LOG,
			 "pg_yaap: projection table_index=%zu child_type=%d select_count=%zu child_cols=%zu child_schema=%zu hidden_candidates=%zu",
			 projection.table_index.index,
			 static_cast<int>(projection.children[0]->type),
			 selected_select_list.size(),
			 child.cols.size(),
			 child.schema.size(),
			 hidden_passthrough_candidates.size());
		for (size_t i = 0; i < child.cols.size(); ++i)
			elog(LOG,
				 "pg_yaap: projection child_col[%zu]=(%zu,%zu) phys=%d slot=%u",
				 i,
				 child.cols[i].table_index.index,
				 child.cols[i].column_index.index,
				 static_cast<int>(child.schema[i].storage_phys),
				 child.schema[i].chunk_slot);
		for (size_t i = 0; i < child.outputs.size(); ++i)
			elog(LOG,
				 "pg_yaap: projection child_output[%zu] binding=(%zu,%zu) name=%s.%s",
				 i,
				 child.outputs[i].binding.table_index.index,
				 child.outputs[i].binding.column_index.index,
				 child.outputs[i].table_name.c_str(),
				 child.outputs[i].column_name.c_str());
		for (size_t i = 0; i < selected_select_list.size(); ++i)
		{
			if (selected_select_list[i] != nullptr &&
				selected_select_list[i]->type == ExpressionType::BOUND_COLUMN_REF)
			{
				const auto *col_expr =
					static_cast<const BoundColumnRefExpression *>(selected_select_list[i]);
				elog(LOG,
					 "pg_yaap: projection select[%zu] source_idx=%zu binding=(%zu,%zu)",
					 i,
					 selected_select_indices[i],
					 col_expr->binding.table_index.index,
					 col_expr->binding.column_index.index);
			}
		}
		for (size_t i = 0; i < hidden_passthrough_candidates.size(); ++i)
			elog(LOG,
				 "pg_yaap: projection hidden_candidate[%zu]=(%zu,%zu)",
				 i,
				 hidden_passthrough_candidates[i].table_index.index,
				 hidden_passthrough_candidates[i].column_index.index);
	}
	std::vector<ColumnRef> hidden_passthrough;
	if (!hidden_passthrough_candidates.empty())
	{
		for (const ColumnRef &ref : hidden_passthrough_candidates)
		{
			const ColumnSchema *col = nullptr;
			const yaap::PhysicalOperator::OutputColumn *output = nullptr;
			if (LookupProjectionPassthroughColumn(ref, child.outputs, child.cols, child.schema, col, output) &&
				col != nullptr)
				AppendUniqueColumnRef(ref, hidden_passthrough);
		}
	}

	if (hidden_passthrough.empty() &&
		selected_select_list.size() == projection.select_list.size() &&
		TryBuildPureProjection(projection, projection.children[0].get(), selected_select_list, required_output_cols, child, out))
		return true;

	yaap::core::ExprProgram program;
	std::vector<ColumnSchema> out_schema;
	uint8_t next_slot = NextFreeSlot(child.schema);
	const auto &reg = lctx.type_registry;
	for (Expression *expr : selected_select_list)
	{
		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(expr, program, next_slot, &child.outputs,
								  child.cols, child.schema, nullptr,
								  comp_res, false, lctx.runtime_resolver, lctx.runtime_param_binder))
		{
			if (pg_yaap_trace_hooks)
			{
				if (expr->type == ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
					elog(LOG,
						 "pg_yaap: optimizer projection missing bound col=(%zu,%zu) child_cols=%zu",
						 col_expr->binding.table_index.index,
						 col_expr->binding.column_index.index,
						 child.cols.size());
				}
				else if (expr->type == ExpressionType::BOUND_FUNCTION)
				{
					elog(LOG, "pg_yaap: optimizer projection rejected: expr compile failed fn=%s children=%zu",
						 static_cast<const BoundFunctionExpression *>(expr)->function_name.c_str(),
						 static_cast<const BoundFunctionExpression *>(expr)->children.size());
				}
				else if (expr->type == ExpressionType::BOUND_AGGREGATE)
				{
					elog(LOG, "pg_yaap: optimizer projection rejected: expr compile failed agg=%s",
						 static_cast<const BoundAggregateExpression *>(expr)->function_name.c_str());
				}
				else
				{
					elog(LOG, "pg_yaap: optimizer projection rejected: expr compile failed type=%d",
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
				if (pg_yaap_trace_hooks)
					elog(LOG,
						 "pg_yaap: optimizer projection rejected: missing source schema for bound col=(%zu,%zu)",
						 col_expr->binding.table_index.index,
						 col_expr->binding.column_index.index);
				return false;
			}
			mapped = *source_col;
			mapped.chunk_slot = comp_res.slot;
		}
		else if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer projection rejected: schema mapping failed type=%s slot=%u scale=%d",
					 comp_res.type.ToString().c_str(), comp_res.slot, comp_res.numeric_scale);
			return false;
		}
		out_schema.push_back(mapped);
	}

	for (const ColumnRef &ref : hidden_passthrough)
	{
		const ColumnSchema *col = nullptr;
		const yaap::PhysicalOperator::OutputColumn *output = nullptr;
		if (!LookupProjectionPassthroughColumn(ref, child.outputs, child.cols, child.schema, col, output) ||
			col == nullptr)
			return false;
		out_schema.push_back(*col);
	}

	dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(child.schema, state->runtime_dsa);
	dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(out_schema, state->runtime_dsa);
	if (!DsaPointerIsValid(input_schema_dp) || !DsaPointerIsValid(output_schema_dp))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: optimizer projection rejected: schema DSA publish failed child_schema=%zu out_schema=%zu hidden_passthrough=%zu exprs=%zu input_ok=%d output_ok=%d",
				 child.schema.size(),
				 out_schema.size(),
				 hidden_passthrough.size(),
				 selected_select_list.size(),
				 DsaPointerIsValid(input_schema_dp) ? 1 : 0,
				 DsaPointerIsValid(output_schema_dp) ? 1 : 0);
		return false;
	}

	auto project_op = std::make_unique<PipelineProjection>(
		input_schema_dp,
		output_schema_dp,
		std::move(program));
	project_op->AddChild(std::move(child.op));

	out.op = std::move(project_op);
	out.schema = std::move(out_schema);
	std::vector<ColumnRef> raw_output_cols;
	raw_output_cols.reserve(selected_select_indices.size() + hidden_passthrough.size());
	for (size_t idx : selected_select_indices)
		raw_output_cols.push_back(ColumnRef{
			projection.table_index,
			yaap::ProjectionIndex{idx}});
	for (const ColumnRef &ref : hidden_passthrough)
		raw_output_cols.push_back(ref);
	out.cols = BuildParentFacingOutputCols(raw_output_cols, required_output_cols);
	out.outputs.clear();
	out.outputs.reserve(selected_select_indices.size() + hidden_passthrough.size());
	for (size_t idx : selected_select_indices)
	{
		if (idx < projection.outputs.size())
			out.outputs.push_back(projection.outputs[idx]);
	}
	for (const ColumnRef &ref : hidden_passthrough)
	{
		const ColumnSchema *col = nullptr;
		const yaap::PhysicalOperator::OutputColumn *output = nullptr;
		if (!LookupProjectionPassthroughColumn(ref, child.outputs, child.cols, child.schema, col, output) ||
			output == nullptr)
			return false;
		out.outputs.push_back(*output);
	}
	if (pg_yaap_trace_hooks && out.outputs.size() != out.cols.size())
		elog(LOG,
			 "pg_yaap: projection output mismatch table_index=%zu out_cols=%zu out_outputs=%zu selected=%zu hidden_passthrough=%zu child_cols=%zu child_outputs=%zu",
			 projection.table_index.index,
			 out.cols.size(),
			 out.outputs.size(),
			 selected_select_indices.size(),
			 hidden_passthrough.size(),
			 child.cols.size(),
			 child.outputs.size());
	if (pg_yaap_trace_hooks)
	{
		elog(LOG,
			 "pg_yaap: projection output table_index=%zu out_cols=%zu out_schema=%zu hidden_passthrough=%zu",
			 projection.table_index.index,
			 out.cols.size(),
			 out.schema.size(),
			 hidden_passthrough.size());
		for (size_t i = 0; i < out.cols.size(); ++i)
			elog(LOG,
				 "pg_yaap: projection out_col[%zu]=(%zu,%zu)",
				 i,
				 out.cols[i].table_index.index,
				 out.cols[i].column_index.index);
	}
	out.estimated_groups = child.estimated_groups;
	return true;
}

static bool
TryBuildScanFilterProgram(const std::vector<Expression *> &filters,
						  const std::vector<yaap::PhysicalOperator::OutputColumn> &scan_outputs,
						  const std::vector<ColumnRef> &all_cols,
						  const std::vector<ColumnSchema> &ordered_cols,
						  const yaap::core::RuntimeValueResolver *runtime_resolver,
						  const yaap::core::RuntimeParamBinder *runtime_param_binder,
						  const PreCompiledPlanCache *expr_cache,
						  std::vector<FilterInputDesc> &out_inputs,
						  yaap::core::ExprProgram &out_program)
{
	out_inputs.clear();
	out_program = yaap::core::ExprProgram{};
	if (filters.empty())
		return true;

	std::vector<const BoundColumnRefExpression *> col_refs;
	for (Expression *filter : filters)
		CollectBoundColumnRefs(filter, col_refs);

	std::vector<ColumnRef> filter_cols;
	std::vector<ColumnSchema> filter_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> filter_outputs;
	std::vector<FilterInputDesc> inputs;

	auto has_binding = [&](const yaap::ColumnBinding &b) -> bool {
		for (const auto &existing : filter_outputs)
		{
			if (existing.binding.table_index.index == b.table_index.index &&
				existing.binding.column_index.index == b.column_index.index)
				return true;
		}
		return false;
	};

	for (const BoundColumnRefExpression *bref : col_refs)
	{
		if (bref == nullptr)
			continue;
		if (has_binding(bref->binding))
			continue;

		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if ((!LookupNamedExprInputColumn(bref, &scan_outputs, all_cols, ordered_cols, ref, col) || col == nullptr) &&
			(!LookupBindingColumn(bref->binding, all_cols, ordered_cols, ref, col) || col == nullptr))
			return false;

		uint16_t dst_slot = 0;
		if (!LookupOrAddScanFilterInput(*col, inputs, dst_slot))
			return false;

		ColumnSchema filter_cs = *col;
		filter_cs.chunk_slot = static_cast<uint8_t>(dst_slot);
		filter_cols.push_back(ref);
		filter_schema.push_back(filter_cs);
		filter_outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			bref->binding,
			"",
			"",
			SchemaLogicalType(*col)});
	}

	yaap::core::ExprProgram program;
	if (!CompileOptimizerFilterProgram(filters, &filter_outputs, filter_cols, filter_schema, program, runtime_resolver, runtime_param_binder, expr_cache))
		return false;

	out_inputs = std::move(inputs);
	out_program = std::move(program);
	return true;
}

bool
TranslateTableScanNode(const PhysicalTableScan &scan,
					   LoweringContext &lctx,
					   const std::vector<ColumnRef> *required_output_cols,
					   OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (state == nullptr || state->runtime_dsa == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: missing state/runtime_dsa");
		return false;
	}

	std::vector<ColumnRef> all_cols;
	if (!BuildProjectedTableColumnRefs(scan.relid,
									   scan.table_index,
									   scan.projected_columns,
									   all_cols))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: failed to enumerate projected table columns relid=%u projected=%zu",
				 scan.relid,
				 scan.projected_columns.size());
		return false;
	}

	for (Expression *filter_expr : scan.filters)
		CollectReferencedColumns(filter_expr, all_cols);
	if (required_output_cols != nullptr)
	{
		for (const ColumnRef &ref : *required_output_cols)
		{
			if (ref.table_index == scan.table_index)
				AppendUniqueColumnRef(ref, all_cols);
		}
	}

	std::vector<ColumnSchema> ordered_cols;
	if (!BuildOrderedSeqScanColumnsFromTypes(scan.column_types,
											 lctx.type_registry,
											 all_cols,
											 scan.table_index.index,
											 ordered_cols))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: BuildOrderedSeqScanColumnsFromTypes failed relid=%u", scan.relid);
		return false;
	}
	std::vector<Expression *> filters = scan.filters;

	std::vector<ColumnRef> visible_cols = all_cols;
	std::vector<ColumnSchema> visible_schema = ordered_cols;
	if (required_output_cols != nullptr && !required_output_cols->empty())
	{
		std::vector<ColumnRef> pruned_cols;
		std::vector<ColumnSchema> pruned_schema;
		pruned_cols.reserve(required_output_cols->size());
		pruned_schema.reserve(required_output_cols->size());
		for (const ColumnRef &required : *required_output_cols)
		{
			if (required.table_index != scan.table_index)
				continue;
			for (size_t i = 0; i < all_cols.size() && i < ordered_cols.size(); ++i)
			{
				if (required != all_cols[i])
					continue;
				const size_t before = pruned_cols.size();
				AppendUniqueColumnRef(all_cols[i], pruned_cols);
				if (pruned_cols.size() != before)
					pruned_schema.push_back(ordered_cols[i]);
				break;
			}
		}
		if (!pruned_cols.empty() && pruned_cols.size() == pruned_schema.size())
		{
			visible_cols = std::move(pruned_cols);
			visible_schema = std::move(pruned_schema);
		}
	}

	std::vector<FilterInputDesc> filter_inputs;
	yaap::core::ExprProgram scan_filter_program;
	std::vector<Expression *> pushable_filters;
	std::vector<Expression *> deferred_scan_filters;
	pushable_filters.reserve(filters.size());
	for (Expression *f : filters)
	{
		std::vector<FilterInputDesc> tmp_in;
		yaap::core::ExprProgram tmp_prog;
		if (TryBuildScanFilterProgram({f}, scan.outputs, all_cols, ordered_cols, lctx.runtime_resolver, lctx.runtime_param_binder, lctx.expr_cache, tmp_in, tmp_prog))
			pushable_filters.push_back(f);
		else
			deferred_scan_filters.push_back(f);
	}
	if (!pushable_filters.empty() &&
		!TryBuildScanFilterProgram(pushable_filters, scan.outputs, all_cols, ordered_cols,
								   lctx.runtime_resolver, lctx.runtime_param_binder, lctx.expr_cache, filter_inputs, scan_filter_program))
	{
		filter_inputs.clear();
		scan_filter_program = yaap::core::ExprProgram{};
		deferred_scan_filters = filters;
	}
	if (!deferred_scan_filters.empty())
	{
		/* Ensure all columns referenced by deferred filters are emitted by the scan. */
		std::vector<ColumnRef> filter_refs;
		for (Expression *filter_expr : deferred_scan_filters)
			CollectReferencedColumns(filter_expr, filter_refs);
		for (const ColumnRef &fref : filter_refs)
		{
			bool present = false;
			for (const ColumnRef &vc : visible_cols)
				if (vc == fref) { present = true; break; }
			if (present)
				continue;
			for (size_t i = 0; i < all_cols.size() && i < ordered_cols.size(); ++i)
			{
				if (all_cols[i] == fref)
				{
					visible_cols.push_back(all_cols[i]);
					visible_schema.push_back(ordered_cols[i]);
					break;
				}
			}
		}
	}

	dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(visible_schema, state->runtime_dsa);
	dsa_pointer filter_inputs_dp = BuildFilterArray(state->runtime_dsa, filter_inputs.data(), sizeof(FilterInputDesc), filter_inputs.size());
	SerializedExprProgramDesc filter_program_desc = SerializeExprProgram(scan_filter_program, state->runtime_dsa);
	if (!DsaPointerIsValid(output_schema_dp) ||
		(!scan_filter_program.exprs.empty() && !DsaPointerIsValid(filter_program_desc.expr_descs)))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: output schema/filter program publish failed");
		return false;
	}

	dsa_pointer partitions_dp = InvalidDsaPointer;
	uint32_t n_partitions = 0;
	if (scan.is_partitioned)
	{
		std::vector<yaap::PartitionLeafSpec> pruned_parts =
			yaap::postgres::PrunePartitionedTableScan(
				scan.relid,
				scan.filters,
				scan.table_index,
				lctx.type_registry,
				scan.partitions,
				lctx.runtime_resolver);
		n_partitions = static_cast<uint32_t>(pruned_parts.size());
		if (n_partitions > 0)
		{
			partitions_dp = dsa_allocate0(
				state->runtime_dsa,
				sizeof(pg_yaap::pipeline::SeqScanPartitionDesc) * n_partitions);
			auto *descs = static_cast<pg_yaap::pipeline::SeqScanPartitionDesc *>(
				dsa_get_address(state->runtime_dsa, partitions_dp));
			for (uint32_t i = 0; i < n_partitions; ++i)
			{
				const yaap::PartitionLeafSpec &leaf = pruned_parts[i];
				const Oid leaf_relid = static_cast<Oid>(leaf.relid);
				/* Acquire leaf AccessShareLock in leader before EnterParallelMode(). */
				LockRelationOid(leaf_relid, AccessShareLock);
				descs[i].relid = leaf_relid;
				descs[i].n_attno_map = static_cast<uint16_t>(leaf.parent_to_leaf_attno.size());
				if (descs[i].n_attno_map > 0)
				{
					const dsa_pointer map_dp = dsa_allocate0(
						state->runtime_dsa,
						sizeof(int16_t) * descs[i].n_attno_map);
					auto *map_dst = static_cast<int16_t *>(dsa_get_address(state->runtime_dsa, map_dp));
					std::memcpy(map_dst, leaf.parent_to_leaf_attno.data(), sizeof(int16_t) * descs[i].n_attno_map);
					descs[i].attno_map = map_dp;
				}
				else
				{
					descs[i].attno_map = InvalidDsaPointer;
				}
			}
		}
	}

	auto scan_op = std::make_unique<PipelineSeqScan>(
		scan.relid,
		InvalidDsaPointer,
		output_schema_dp,
		filter_inputs_dp,
		static_cast<uint16_t>(filter_inputs.size()),
		filter_program_desc,
		InvalidDsaPointer,
		nullptr,
		scan.is_partitioned,
		partitions_dp,
		n_partitions);
	if (scan.tablesample.method != yaap::TableSampleMethod::NONE)
	{
		const auto smode = (scan.tablesample.method == yaap::TableSampleMethod::SYSTEM)
			? pg_yaap::pipeline::TableSampleModeDesc::SYSTEM
			: pg_yaap::pipeline::TableSampleModeDesc::BERNOULLI;
		scan_op->SetTableSample(
			smode,
			scan.tablesample.sample_cutoff,
			scan.tablesample.has_repeat_seed,
			scan.tablesample.repeat_seed);
	}
	out.op = std::move(scan_op);
	out.cols = std::move(visible_cols);
	out.schema = std::move(visible_schema);
	out.outputs.clear();
	out.outputs.reserve(out.cols.size());
	for (const ColumnRef &ref : out.cols)
	{
		bool matched = false;
		for (const auto &output : scan.outputs)
		{
			if (ref == output.binding)
			{
				out.outputs.push_back(output);
				matched = true;
				break;
			}
		}
		if (matched)
			continue;
		if (ref.table_index != scan.table_index || !ref.IsValid())
			continue;
		const size_t column_idx = ref.column_index.index;
		const AttrNumber pg_attno = static_cast<AttrNumber>(column_idx + 1);
		const char *attname = get_attname(scan.relid, pg_attno, true);
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			ref,
			scan.table_name,
			attname != nullptr ? std::string(attname) : ("col" + std::to_string(pg_attno)),
			column_idx < scan.column_types.size()
				? scan.column_types[column_idx].logical_type
				: yaap::core::LogicalType::Invalid()});
	}
	out.estimated_groups = 0;
	if (!deferred_scan_filters.empty())
	{
		if (!ApplyCompiledFilters(std::move(out), deferred_scan_filters, state, out, lctx.runtime_resolver, lctx.runtime_param_binder, lctx.expr_cache))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer scan rejected: compiled filter lowering failed n_filters=%zu", deferred_scan_filters.size());
			return false;
		}
	}
	return true;
}

bool
TranslateDummyScanNode(const PhysicalDummyScan &scan,
					   LoweringContext &lctx,
					   OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (state == nullptr || state->runtime_dsa == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer dummy scan rejected: missing state/runtime_dsa");
		return false;
	}

	ColumnSchema col{};
	if (!MapProjectedExprSchema(yaap::core::LogicalType::Boolean(), lctx.type_registry, 0, col))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer dummy scan rejected: schema mapping failed");
		return false;
	}

	std::vector<ColumnSchema> schema{col};
	const dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(schema, state->runtime_dsa);
	const dsa_pointer payload_dp = dsa_allocate0(state->runtime_dsa, sizeof(pg_yaap::pipeline::DummyScanSharedPayload));
	if (!DsaPointerIsValid(output_schema_dp) || !DsaPointerIsValid(payload_dp))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer dummy scan rejected: dsa allocation failed");
		return false;
	}

	auto *payload = static_cast<pg_yaap::pipeline::DummyScanSharedPayload *>(
		dsa_get_address(state->runtime_dsa, payload_dp));
	pg_atomic_init_u32(&payload->emitted, 0);

	out.op = std::make_unique<PipelineDummyScan>(output_schema_dp, payload_dp);
	out.cols = {ColumnRef{scan.table_index, yaap::ProjectionIndex{0}}};
	out.schema = std::move(schema);
	out.outputs = scan.outputs;
	if (out.outputs.empty())
	{
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			ColumnRef{scan.table_index, yaap::ProjectionIndex{0}},
			"dummy",
			"__yaap_dummy",
			yaap::core::LogicalType::Boolean()});
	}
	out.estimated_groups = 1;
	return true;
}

static bool
CopyValuesCellToBatch(const pg_yaap::pipeline::PipelineChunk &cell_chunk,
					  uint8_t src_slot,
					  const yaap::core::LogicalType &src_type,
					  const ColumnSchema &dst_col,
					  uint8_t dst_slot,
					  pg_yaap::pipeline::PipelineChunk &dst_batch,
					  uint16_t dst_row,
					  bool &has_decimal_special)
{
	if (cell_chunk.is_null(src_slot, 0))
	{
		dst_batch.set_null(dst_slot, dst_row);
		return true;
	}

	const yaap::core::PhysicalType eff_phys =
		pg_yaap::pipeline::ColumnSchemaIsWideNumeric(dst_col)
			? yaap::core::PhysicalType::INT128
			: dst_col.storage_phys;
	const bool is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(dst_col);

	dst_batch.set_valid(dst_slot, dst_row);
	switch (eff_phys)
	{
		case yaap::core::PhysicalType::INT8:
			dst_batch.uint8_col(dst_slot)[dst_row] = cell_chunk.get_uint8(src_slot, 0);
			return true;
		case yaap::core::PhysicalType::INT16:
			dst_batch.int16_col(dst_slot)[dst_row] = cell_chunk.get_int16(src_slot, 0);
			return true;
		case yaap::core::PhysicalType::INT32:
			dst_batch.int32_col(dst_slot)[dst_row] = cell_chunk.get_int32(src_slot, 0);
			return true;
		case yaap::core::PhysicalType::UINT32:
			dst_batch.uint32_col(dst_slot)[dst_row] = cell_chunk.get_uint32(src_slot, 0);
			return true;
		case yaap::core::PhysicalType::INT64:
		{
			const int64_t v = cell_chunk.get_int64(src_slot, 0);
			dst_batch.int64_col(dst_slot)[dst_row] = v;
			if (is_dec && yaap::core::IsDecimalSpecial(v))
			{
				has_decimal_special = true;
				yaap::core::decimal_special::Note();
			}
			return true;
		}
		case yaap::core::PhysicalType::INT128:
		{
			NumericWideInt w{};
			if (src_type.StoragePhysicalType() == yaap::core::PhysicalType::INT64)
			{
				const int64_t v64 = cell_chunk.get_int64(src_slot, 0);
				w = is_dec ? yaap::core::DecimalWiden(v64) : WideIntFromInt64(v64);
			}
			else
			{
				w = cell_chunk.get_int128(src_slot, 0);
			}
			dst_batch.int128_col(dst_slot)[dst_row] = w;
			if (is_dec && yaap::core::IsDecimalSpecial(w))
			{
				has_decimal_special = true;
				yaap::core::decimal_special::Note();
			}
			return true;
		}
		case yaap::core::PhysicalType::FLOAT32:
			dst_batch.float32_col(dst_slot)[dst_row] = cell_chunk.get_float32(src_slot, 0);
			return true;
		case yaap::core::PhysicalType::FLOAT64:
			dst_batch.double_col(dst_slot)[dst_row] = cell_chunk.get_double(src_slot, 0);
			return true;
		case yaap::core::PhysicalType::STRING:
		{
			const yaap::core::VecStringRef &ref = cell_chunk.get_string_ref(src_slot, 0);
			const char *ptr = cell_chunk.get_string_ptr(src_slot, 0);
			if (ptr == nullptr && ref.len != 0)
				return false;
			dst_batch.string_col(dst_slot)[dst_row] =
				dst_batch.store_column_string_bytes(dst_slot, ptr, ref.len);
			return true;
		}
		default:
			return false;
	}
}

bool
TranslateValuesScanNode(const PhysicalValuesScan &scan,
						LoweringContext &lctx,
						const std::vector<ColumnRef> *required_output_cols,
						OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (state == nullptr || state->runtime_dsa == nullptr || state->context == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer values scan rejected: missing state/runtime_dsa/context");
		return false;
	}
	if (scan.column_types.empty())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer values scan rejected: empty column_types");
		return false;
	}

	std::vector<size_t> base_cols;
	if (scan.projected_columns.empty())
	{
		base_cols.reserve(scan.column_types.size());
		for (size_t i = 0; i < scan.column_types.size(); ++i)
			base_cols.push_back(i);
	}
	else
	{
		for (const auto &proj_idx : scan.projected_columns)
		{
			if (proj_idx.index >= scan.column_types.size())
				return false;
			if (std::find(base_cols.begin(), base_cols.end(), proj_idx.index) == base_cols.end())
				base_cols.push_back(proj_idx.index);
		}
	}
	if (base_cols.empty())
		return false;

	std::vector<size_t> active_cols;
	if (required_output_cols != nullptr && !required_output_cols->empty())
	{
		for (size_t col_idx : base_cols)
		{
			const ColumnRef ref{scan.table_index, yaap::ProjectionIndex{col_idx}};
			for (const ColumnRef &req : *required_output_cols)
			{
				if (req == ref)
				{
					active_cols.push_back(col_idx);
					break;
				}
			}
		}
	}
	if (active_cols.empty())
	{
		if (required_output_cols != nullptr && !required_output_cols->empty())
			active_cols.push_back(base_cols[0]);
		else
			active_cols = base_cols;
	}

	if (active_cols.size() > kDataChunkMaxSlots)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer values scan rejected: too many columns (%zu)", active_cols.size());
		return false;
	}

	std::vector<ColumnSchema> schema;
	std::vector<ColumnRef> cols;
	std::vector<yaap::PhysicalOperator::OutputColumn> outputs;
	schema.reserve(active_cols.size());
	cols.reserve(active_cols.size());
	outputs.reserve(active_cols.size());

	for (size_t c = 0; c < active_cols.size(); ++c)
	{
		const size_t orig_col = active_cols[c];
		const auto &lt = scan.column_types[orig_col].logical_type;
		ColumnSchema cs{};
		if (!MapProjectedExprSchema(lt, lctx.type_registry, static_cast<uint8_t>(c), cs))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer values scan rejected: MapProjectedExprSchema failed col=%zu", orig_col);
			return false;
		}
		schema.push_back(cs);
		const ColumnRef ref{scan.table_index, yaap::ProjectionIndex{orig_col}};
		cols.push_back(ref);
		std::string cname = orig_col < scan.output_names.size()
			? scan.output_names[orig_col]
			: ("column" + std::to_string(orig_col + 1));
		outputs.push_back(yaap::PhysicalOperator::OutputColumn{ref, "values", std::move(cname), lt});
	}

	TupleDataLayout layout{};
	if (!BuildColumnOnlyLayout(schema, layout))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer values scan rejected: BuildColumnOnlyLayout failed");
		return false;
	}
	const dsa_pointer layout_dp = SerializeTupleDataLayout(layout, state->runtime_dsa);
	if (!DsaPointerIsValid(layout_dp))
		return false;

	if (scan.rows.size() > std::numeric_limits<uint32_t>::max())
		return false;
	const uint32_t total_rows = static_cast<uint32_t>(scan.rows.size());
	const size_t n_cols = active_cols.size();

	ExprEvalScratchState scratch{};
	yaap::core::ExprProgram prog{};
	ExprCompileResult comp_res{};
	std::unique_ptr<pg_yaap::pipeline::PipelineChunk> cell_chunk;
	std::vector<std::unique_ptr<pg_yaap::pipeline::PipelineChunk>> batches;
	bool eval_ok = true;
	bool has_decimal_special = false;
	MemoryContext old_mcxt = CurrentMemoryContext;
	MemoryContext tmp_mcxt = AllocSetContextCreate(
		state->context, "yaap_values_eval", ALLOCSET_DEFAULT_SIZES);

	PG_TRY();
	{
		MemoryContextSwitchTo(tmp_mcxt);
		cell_chunk = std::make_unique<pg_yaap::pipeline::PipelineChunk>();
		pg_yaap::pipeline::ExecCtx eval_ctx{};
		eval_ctx.mcxt = tmp_mcxt;
		eval_ctx.dsa = state->runtime_dsa;
		eval_ctx.worker_index = 0;

		for (size_t r = 0; r < scan.rows.size(); ++r)
		{
			const auto &row_exprs = scan.rows[r];
			if (batches.empty() || batches.back()->count >= pg_yaap::PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				auto b = std::make_unique<pg_yaap::pipeline::PipelineChunk>();
				b->reset();
				batches.push_back(std::move(b));
			}
			pg_yaap::pipeline::PipelineChunk &dst_batch = *batches.back();
			const uint16_t br = dst_batch.count;

			for (size_t c = 0; c < n_cols; ++c)
			{
				const size_t orig_col = active_cols[c];
				if (orig_col >= row_exprs.size() || row_exprs[orig_col] == nullptr)
				{
					eval_ok = false;
					break;
				}
				prog = yaap::core::ExprProgram{};
				uint8_t next_slot = 0;
				if (!CompileOptimizerExpr(row_exprs[orig_col], prog, next_slot,
										  nullptr, {}, {}, nullptr, comp_res, true,
										  lctx.runtime_resolver))
				{
					eval_ok = false;
					break;
				}
				cell_chunk->reset();
				cell_chunk->count = 1;
				scratch.Init(tmp_mcxt, prog);
				pg_yaap::pipeline::EvalExprProgramExecute(eval_ctx, *cell_chunk, scratch);
				scratch.Destroy();

				if (!CopyValuesCellToBatch(*cell_chunk, comp_res.slot, comp_res.type,
										   schema[c], static_cast<uint8_t>(c),
										   dst_batch, br, has_decimal_special))
				{
					eval_ok = false;
					break;
				}
			}
			if (!eval_ok)
				break;
			dst_batch.count = static_cast<uint16_t>(br + 1);
		}
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(old_mcxt);
		prog = yaap::core::ExprProgram{};
		scratch.Destroy();
		cell_chunk.reset();
		batches.clear();
		if (tmp_mcxt != nullptr)
			MemoryContextDelete(tmp_mcxt);
		PG_RE_THROW();
	}
	PG_END_TRY();

	MemoryContextSwitchTo(old_mcxt);
	prog = yaap::core::ExprProgram{};
	scratch.Destroy();
	cell_chunk.reset();

	if (!eval_ok)
	{
		batches.clear();
		MemoryContextDelete(tmp_mcxt);
		return false;
	}

	uint64_t total_heap_bytes = 0;
	for (const auto &batch : batches)
	{
		for (uint16_t r = 0; r < batch->count; ++r)
		{
			total_heap_bytes +=
				pg_yaap::pipeline::TupleDataCollectionRequiredHeapBytesForChunkRow(&layout, *batch, r);
		}
	}
	if (total_heap_bytes > std::numeric_limits<uint32_t>::max())
	{
		batches.clear();
		MemoryContextDelete(tmp_mcxt);
		return false;
	}

	const uint32_t row_cap = std::max<uint32_t>(1u, total_rows);
	const uint32_t heap_cap = static_cast<uint32_t>(total_heap_bytes);
	const dsa_pointer tdc_dp = pg_yaap::pipeline::TupleDataCollectionAllocate(
		state->runtime_dsa, row_cap, layout.row_width, heap_cap);
	if (!DsaPointerIsValid(tdc_dp))
	{
		batches.clear();
		MemoryContextDelete(tmp_mcxt);
		return false;
	}
	auto *tdc = static_cast<TupleDataCollection *>(
		dsa_get_address(state->runtime_dsa, tdc_dp));
	TupleDataCollectionInit(tdc, row_cap, layout.row_width, layout_dp, heap_cap);

	for (const auto &batch : batches)
	{
		for (uint16_t r = 0; r < batch->count; ++r)
		{
			uint8_t *row_ptr = nullptr;
			const uint32_t row_idx = pg_yaap::pipeline::TupleDataCollectionAppendRow(tdc, &row_ptr);
			if (row_idx == pg_yaap::pipeline::TDC_INVALID_ROW_INDEX || row_ptr == nullptr)
			{
				batches.clear();
				MemoryContextDelete(tmp_mcxt);
				return false;
			}
			pg_yaap::pipeline::Scatter(&layout, tdc, row_ptr, *batch, r);
		}
	}
	tdc->finalized = true;

	batches.clear();
	MemoryContextDelete(tmp_mcxt);

	const dsa_pointer payload_dp = dsa_allocate0(
		state->runtime_dsa, sizeof(pg_yaap::pipeline::ValuesScanSharedPayload));
	const dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(schema, state->runtime_dsa);
	if (!DsaPointerIsValid(payload_dp) || !DsaPointerIsValid(output_schema_dp))
		return false;

	auto *payload = static_cast<pg_yaap::pipeline::ValuesScanSharedPayload *>(
		dsa_get_address(state->runtime_dsa, payload_dp));
	pg_atomic_init_u32(&payload->next_row, 0);
	payload->total_rows = total_rows;
	payload->has_decimal_special = has_decimal_special ? 1 : 0;

	out.op = std::make_unique<PipelineValuesScan>(
		output_schema_dp, layout_dp, tdc_dp, payload_dp);
	out.cols = std::move(cols);
	out.schema = std::move(schema);
	out.outputs = std::move(outputs);
	out.estimated_groups = total_rows;
	return true;
}

bool
TranslateHashAggregateNode(const PhysicalHashAggregate &agg,
						   LoweringContext &lctx,
						   OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (agg.children.size() != 1 || agg.children[0] == nullptr || state == nullptr || state->runtime_dsa == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: invalid child/state");
		return false;
	}
	OptimizerNodeTranslation child;
	std::vector<ColumnRef> child_required;
	bool need_full_child_outputs = false;
	for (Expression *group_expr : agg.groups)
		CollectReferencedColumns(group_expr, child_required);
	for (Expression *agg_expr : agg.expressions)
	{
		CollectReferencedColumns(agg_expr, child_required);
		if (agg_expr != nullptr && agg_expr->type == ExpressionType::BOUND_AGGREGATE &&
			static_cast<const BoundAggregateExpression *>(agg_expr)->is_distinct)
			need_full_child_outputs = true;
	}
	const std::vector<ColumnRef> *child_required_ptr =
		need_full_child_outputs ? nullptr : &child_required;
	if (!TranslateOptimizerNode(*agg.children[0], lctx, child_required_ptr, child) || child.op == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: child translation failed");
		return false;
	}
	AggBuildState agg_state;
	TupleDataLayoutInit(&agg_state.hash_layout);
	uint8_t next_slot = NextFreeSlot(child.schema);
	const auto &reg = lctx.type_registry;
	for (Expression *expr : agg.expressions)
	{
		const auto *bound_agg = dynamic_cast<const BoundAggregateExpression *>(expr);
		if (bound_agg == nullptr)
			return false;
		ClassifiedOptimizerAgg classified{};
		if (!ClassifyOptimizerAggregate(bound_agg,
										&child.outputs,
										child.cols,
										child.schema,
										reg,
										agg_state.expr_program,
										agg_state.materialized_exprs,
										next_slot,
										classified,
										lctx.runtime_resolver,
										lctx.runtime_param_binder))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: aggregate classify failed fn=%s",
					 bound_agg != nullptr ? bound_agg->function_name.c_str() : "<null>");
			return false;
		}
		agg_state.agg_funcs.push_back(classified.desc);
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
	size_t distinct_agg_count = 0;
	for (const auto &c : agg_state.classified_aggs)
	{
		if ((c.agg_flags & pg_yaap::pipeline::kTdcAggFlagDistinct) != 0 ||
			c.kind == TdcAggKind::COUNT_DISTINCT_NONNULL)
			++distinct_agg_count;
	}

	std::vector<ColumnRef> effective_cols = child.cols;
	std::vector<ColumnSchema> effective_schema = child.schema;

	std::vector<ColumnRef> group_cols;
	group_cols.reserve(agg.groups.size());
	agg_state.group_schemas.reserve(agg.groups.size());
	for (size_t group_idx = 0; group_idx < agg.groups.size(); ++group_idx)
	{
		Expression *group_expr = agg.groups[group_idx];
		const auto *group_col = dynamic_cast<const BoundColumnRefExpression *>(group_expr);
		if (group_col != nullptr)
		{
			ColumnRef input_ref{};
			const ColumnSchema *input_col = nullptr;
			if ((!LookupNamedExprInputColumn(group_col,
											 &child.outputs,
											 child.cols,
											 child.schema,
											 input_ref,
											 input_col) ||
				 input_col == nullptr) &&
				(!LookupBindingColumn(group_col->binding,
									  child.cols,
									  child.schema,
									  input_ref,
									  input_col) ||
				 input_col == nullptr))
			{
				input_col = nullptr;
			}
			if (input_col == nullptr)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG,
						 "pg_yaap: optimizer agg rejected: missing translated group column binding=(%zu,%zu) child_cols=%zu child_outputs=%zu",
						 group_col->binding.table_index.index,
						 group_col->binding.column_index.index,
						 child.cols.size(),
						 child.outputs.size());
				return false;
			}
			group_cols.push_back(input_ref);
			agg_state.group_schemas.push_back(*input_col);
			continue;
		}

		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(group_expr,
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
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: non-column group expr compile failed type=%d",
					 group_expr != nullptr ? static_cast<int>(group_expr->type) : -1);
			return false;
		}
		if (group_expr->type != ExpressionType::BOUND_COLUMN_REF)
		{
			agg_state.materialized_exprs.push_back(MaterializedOptExpr{
				group_expr, comp_res.type, comp_res.phys, comp_res.numeric_scale, comp_res.slot});
		}
		ColumnSchema mapped{};
		if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: non-column group expr schema map failed type=%s",
					 comp_res.type.ToString().c_str());
			return false;
		}
		const ColumnRef synth_ref{
			yaap::TableIndex{yaap::ColumnBinding::kInvalidIndex - 1u},
			yaap::ProjectionIndex{group_idx}};
		effective_cols.push_back(synth_ref);
		effective_schema.push_back(mapped);
		group_cols.push_back(synth_ref);
		agg_state.group_schemas.push_back(mapped);
	}

	if (!BuildHashGroupLayout(group_cols,
							  effective_cols,
							  effective_schema,
							  agg_state.agg_funcs,
							  agg_state.agg_kinds,
							  agg_state.agg_numeric_scales,
							  agg_state.hash_layout,
							  &agg_state.agg_state_widths,
							  &agg_state.agg_state_aligns,
							  &agg_state.agg_hashes))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: BuildHashGroupLayout failed groups=%zu aggs=%zu",
				 group_cols.size(), agg_state.agg_funcs.size());
		return false;
	}
	for (size_t i = 0; i < agg_state.classified_aggs.size() && i < agg_state.hash_layout.aggregate_count; ++i)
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
		d.agg_flags = c.agg_flags;
		d.list_subkind = c.list_subkind;
		d.input_numeric_scale = c.input_numeric_scale;
		d.elem_type_oid = c.elem_type_oid;
		d.elem_typmod = c.elem_typmod;
		d.const_direct_f64 = c.const_direct_f64;
		if (!c.order_keys.empty())
		{
			if (static_cast<size_t>(agg_state.hash_layout.agg_order_key_count) + c.order_keys.size() >
				pg_yaap::pipeline::TUPLE_DATA_MAX_AGG_ORDER_KEYS)
				return false;
			d.order_key_offset = agg_state.hash_layout.agg_order_key_count;
			d.order_key_count = static_cast<uint16_t>(c.order_keys.size());
			for (const auto &ok : c.order_keys)
				agg_state.hash_layout.agg_order_keys[agg_state.hash_layout.agg_order_key_count++] = ok;
		}
		if (!c.distinct_cols.empty())
		{
			if (static_cast<size_t>(agg_state.hash_layout.agg_distinct_col_count) + c.distinct_cols.size() >
				pg_yaap::pipeline::TUPLE_DATA_MAX_AGG_DISTINCT_COLS)
				return false;
			d.distinct_col_offset = agg_state.hash_layout.agg_distinct_col_count;
			d.distinct_col_count = static_cast<uint16_t>(c.distinct_cols.size());
			for (const auto &dc : c.distinct_cols)
				agg_state.hash_layout.agg_distinct_cols[agg_state.hash_layout.agg_distinct_col_count++] = dc;
		}
	}
	bool allow_perfect_hash = (distinct_agg_count == 0 &&
							   !TdcLayoutHasStringAgg(&agg_state.hash_layout) &&
							   !TdcLayoutHasListAgg(&agg_state.hash_layout) &&
							   !TdcLayoutHasFilterAgg(&agg_state.hash_layout));
	for (uint16_t a = 0; allow_perfect_hash && a < agg_state.hash_layout.aggregate_count; ++a)
	{
		const TdcAggKind k = agg_state.hash_layout.aggregates[a].kind;
		if (k == TdcAggKind::STDDEV_POP || k == TdcAggKind::VAR_SAMP || k == TdcAggKind::VAR_POP)
			allow_perfect_hash = false;
	}
	if (allow_perfect_hash)
		(void) pg_yaap::pipeline::translator_detail::TryBuildPerfectHashSpec(group_cols, effective_cols, effective_schema, agg_state.perfect_hash_capacity);

	std::unique_ptr<PipelineOperator> agg_child = std::move(child.op);
	if (!agg_state.expr_program.exprs.empty())
	{
		dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(child.schema, state->runtime_dsa);
		auto project_op = std::make_unique<PipelineProjection>(
			input_schema_dp,
			InvalidDsaPointer,
			std::move(agg_state.expr_program));
		project_op->AddChild(std::move(agg_child));
		agg_child = std::move(project_op);
	}

	dsa_pointer hash_layout_dp = SerializeTupleDataLayout(agg_state.hash_layout, state->runtime_dsa);
	if (!DsaPointerIsValid(hash_layout_dp))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: hash layout publish failed");
		return false;
	}
	PgVector<uint16_t> group_keys;
	for (const ColumnRef &ref : group_cols)
	{
		const ColumnSchema *col = nullptr;
		if (!LookupRawColumn(ref, effective_cols, effective_schema, col) || col == nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: missing group key column");
			return false;
		}
		group_keys.push_back(col->chunk_slot);
	}
	PgVector<AggFuncDesc> agg_funcs_vec;
	agg_funcs_vec.assign(agg_state.agg_funcs.begin(), agg_state.agg_funcs.end());
	std::unique_ptr<PipelineOperator> hash_op;
	if (agg_state.perfect_hash_capacity > 0)
	{
		hash_op = std::make_unique<PipelinePerfectHashAggregate>(
			hash_layout_dp,
			std::move(group_keys),
			std::move(agg_funcs_vec),
			InvalidDsaPointer,
			std::max<uint32_t>(1024u, static_cast<uint32_t>(agg.estimated_cardinality)),
			agg_state.perfect_hash_capacity);
	}
	else
	{
		hash_op = std::make_unique<PipelineHashAggregate>(
			hash_layout_dp,
			std::move(group_keys),
			std::move(agg_funcs_vec),
			InvalidDsaPointer,
			std::max<uint32_t>(1024u, static_cast<uint32_t>(agg.estimated_cardinality)),
			0);
	}
	hash_op->AddChild(std::move(agg_child));

	out.op = std::move(hash_op);
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, agg.estimated_cardinality));
	if (!BuildOptimizerAggOutput(agg, &child.outputs, child.cols, child.schema, agg_state, reg, out.cols, out.schema))
		return false;
	std::vector<ColumnRef> raw_output_cols;
	raw_output_cols.reserve(agg.outputs.size());
	for (const auto &output : agg.outputs)
		raw_output_cols.push_back(output.binding);
	if (!BuildOrderedOutputBindingsForRefs(out.cols, raw_output_cols, agg.outputs, out.outputs))
		return false;
	return true;
}

bool
TranslateDelimScanNode(const PhysicalDelimScan &scan,
					   LoweringContext &lctx,
					   OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (state == nullptr || state->runtime_dsa == nullptr || scan.delim_outer_child == nullptr)
		return false;
	if (!scan.children.empty() || scan.correlated_columns.empty())
		return false;

	std::vector<ColumnRef> required_cols;
	required_cols.reserve(scan.correlated_columns.size());
	const auto *outer_bindings =
		(scan.delim_outer_bindings.size() == scan.correlated_columns.size())
			? &scan.delim_outer_bindings
			: &scan.correlated_columns;
	for (const auto &binding : *outer_bindings)
		AppendUniqueColumnRef(binding, required_cols);

	OptimizerNodeTranslation producer_child;
	std::vector<ColumnRef> selected_cols;
	std::vector<ColumnSchema> selected_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> selected_outputs;
	auto try_extract_correlated_outputs =
		[&](const std::vector<ColumnRef> *required_ptr) -> bool
	{
		OptimizerNodeTranslation candidate;

        auto *context = lctx.delim_head;
        while (context && (context->outer != scan.delim_outer_child || !context->producer)) context = context->previous;
        if (!context) elog(ERROR,"pg_yaap: DELIM_SCAN has no materialized outer input");
        candidate.cols=context->translation->cols;
        candidate.schema=context->translation->schema;
        candidate.outputs=context->translation->outputs;
        candidate.estimated_groups=context->translation->estimated_groups;
        candidate.op=std::make_unique<pipeline::PhysicalMaterialize>(context->producer->layout_dp,
                         context->producer->payload_dp,context->producer,
                         pipeline::CreateMaterializeScan(state->runtime_dsa));
        if(candidate.cols.empty() || candidate.cols.size()!=candidate.schema.size()) return false;

		std::vector<ColumnRef> candidate_cols;
		std::vector<ColumnSchema> candidate_schema;
		std::vector<yaap::PhysicalOperator::OutputColumn> candidate_outputs;
		candidate_cols.reserve(outer_bindings->size());
		candidate_schema.reserve(outer_bindings->size());
		candidate_outputs.reserve(outer_bindings->size());
		for (size_t i = 0; i < outer_bindings->size(); ++i)
		{
			const yaap::ColumnBinding &binding = (*outer_bindings)[i];
			BoundColumnRefExpression bound_expr(binding, std::string{}, std::string{});
			ColumnRef selected_ref{};
			const ColumnSchema *selected_col = nullptr;
			if (!LookupNamedExprInputColumn(&bound_expr,
											&candidate.outputs,
											candidate.cols,
											candidate.schema,
											selected_ref,
											selected_col) ||
				selected_col == nullptr)
				return false;
			candidate_cols.push_back(selected_ref);
			candidate_schema.push_back(*selected_col);
			if (i < scan.outputs.size())
				candidate_outputs.push_back(scan.outputs[i]);
		}
		if (candidate_cols.empty())
			return false;
		producer_child = std::move(candidate);
		selected_cols = std::move(candidate_cols);
		selected_schema = std::move(candidate_schema);
		selected_outputs = std::move(candidate_outputs);
		if (pg_yaap_trace_hooks)
		{
			elog(LOG,
				 "pg_yaap: delim producer selected via required=%d candidate_cols=%zu candidate_outputs=%zu",
				 required_ptr != nullptr ? 1 : 0,
				 producer_child.cols.size(),
				 producer_child.outputs.size());
			for (size_t i = 0; i < producer_child.cols.size(); ++i)
				elog(LOG,
					 "pg_yaap: delim producer col[%zu]=(%zu,%zu) phys=%d",
					 i,
					 producer_child.cols[i].table_index.index,
					 producer_child.cols[i].column_index.index,
					 static_cast<int>(producer_child.schema[i].storage_phys));
			for (size_t i = 0; i < producer_child.outputs.size(); ++i)
				elog(LOG,
					 "pg_yaap: delim producer output[%zu] binding=(%zu,%zu) name=%s.%s",
					 i,
					 producer_child.outputs[i].binding.table_index.index,
					 producer_child.outputs[i].binding.column_index.index,
					 producer_child.outputs[i].table_name.c_str(),
					 producer_child.outputs[i].column_name.c_str());
		}
		return true;
	};

	if (!try_extract_correlated_outputs(nullptr) &&
		!try_extract_correlated_outputs(&required_cols))
		return false;

	TupleDataLayout group_layout{};
	if (!BuildHashGroupLayout(selected_cols,
			producer_child.cols,
			producer_child.schema,
			{},
			{},
			{},
			group_layout))
		return false;

	const dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(selected_schema, state->runtime_dsa);
	const dsa_pointer layout_dp = SerializeTupleDataLayout(group_layout, state->runtime_dsa);
	const dsa_pointer shared_payload_dp = dsa_allocate0(state->runtime_dsa, sizeof(pipeline::HashAggSharedPayload));
	if (!DsaPointerIsValid(input_schema_dp) ||
		!DsaPointerIsValid(layout_dp) ||
		!DsaPointerIsValid(shared_payload_dp))
		return false;

	PgVector<uint16_t> group_keys;
	group_keys.reserve(selected_cols.size());
	for (const ColumnRef &ref : selected_cols)
	{
		const ColumnSchema *selected_col = nullptr;
		if (!LookupRawColumn(ref, producer_child.cols, producer_child.schema, selected_col) || selected_col == nullptr)
			return false;
		group_keys.push_back(selected_col->chunk_slot);
	}

	auto producer_sink = std::make_unique<PipelineHashAggregate>(
		layout_dp,
		std::move(group_keys),
		PgVector<AggFuncDesc>{},
		shared_payload_dp,
		std::max<uint32_t>(static_cast<uint32_t>(producer_child.estimated_groups), 1024u));
	producer_sink->AddChild(std::move(producer_child.op));

	out.op = std::make_unique<PipelineDelimScan>(
		input_schema_dp,
		shared_payload_dp,
		std::move(producer_sink));
	out.cols.clear();
	for (size_t i = 0; i < selected_schema.size(); ++i)
	{
		out.cols.push_back(ColumnRef{
			scan.table_index,
			yaap::ProjectionIndex{i}});
	}
	out.schema = std::move(selected_schema);
	out.outputs = std::move(selected_outputs);
	if (pg_yaap_trace_hooks)
	{
		elog(LOG,
			 "pg_yaap: delim scan table_index=%zu corr=%zu producer_cols=%zu out_cols=%zu out_outputs=%zu",
			 scan.table_index.index,
			 scan.correlated_columns.size(),
			 producer_child.cols.size(),
			 out.cols.size(),
			 out.outputs.size());
		for (size_t i = 0; i < out.cols.size(); ++i)
			elog(LOG,
				 "pg_yaap: delim scan out_col[%zu]=(%zu,%zu)",
				 i,
				 out.cols[i].table_index.index,
				 out.cols[i].column_index.index);
		for (size_t i = 0; i < out.outputs.size(); ++i)
			elog(LOG,
				 "pg_yaap: delim scan out_output[%zu] binding=(%zu,%zu) name=%s.%s",
				 i,
				 out.outputs[i].binding.table_index.index,
				 out.outputs[i].binding.column_index.index,
				 out.outputs[i].table_name.c_str(),
				 out.outputs[i].column_name.c_str());
	}
	out.estimated_groups = 0;
	return true;
}

bool
TranslateMaterializedCteNode(const PhysicalMaterializedCTE &cte,
							 LoweringContext &lctx,
							 const std::vector<ColumnRef> *required_output_cols,
							 OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr ||
		state == nullptr || state->runtime_dsa == nullptr || cte.output_bindings.empty())
		return false;

	if (lctx.external_ctes != nullptr &&
		lctx.external_ctes->count(cte.table_index.index) != 0)
	{
		return TranslateOptimizerNode(*cte.children[1], lctx, required_output_cols, out) &&
			   out.op != nullptr;
	}

	std::vector<ColumnRef> producer_required;
	producer_required.reserve(cte.output_bindings.size());
	for (const auto &binding : cte.output_bindings)
		AppendUniqueColumnRef(binding, producer_required);

	OptimizerNodeTranslation producer_out;
	if (!TranslateOptimizerNode(*cte.children[0], lctx,
								producer_required.empty() ? nullptr : &producer_required,
								producer_out) ||
		!producer_out.op)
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
		if (!LookupNamedExprInputColumn(&bound_expr,
										&producer_out.outputs,
										producer_out.cols,
										producer_out.schema,
										src_ref,
										src_col) ||
			src_col == nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: MATERIALIZED_CTE failed to resolve output binding (%zu,%zu)",
					 binding.table_index.index, binding.column_index.index);
			return false;
		}
		cte_output_schema.push_back(*src_col);
		AppendUniqueColumnRef(src_ref, materialize_cols);
	}

	TupleDataLayout layout{};
	if (!BuildHashGroupLayout(materialize_cols,
							  producer_out.cols,
							  producer_out.schema,
							  {}, {}, {},
							  layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&layout);
	const dsa_pointer layout_dp = SerializeTupleDataLayout(layout, state->runtime_dsa);
	const dsa_pointer payload_dp = pipeline::CreateMaterializeShared(state->runtime_dsa);
	const dsa_pointer first_scan_dp = pipeline::CreateMaterializeScan(state->runtime_dsa);
	if (!DsaPointerIsValid(layout_dp) || !DsaPointerIsValid(payload_dp) || !DsaPointerIsValid(first_scan_dp))
		return false;

	auto spool = std::make_unique<pipeline::PhysicalMaterialize>(
		layout_dp, payload_dp, nullptr, first_scan_dp);
	spool->AddChild(std::move(producer_out.op));

	ScopedCteScope cte_ctx(
		lctx,
		cte.table_index.index,
		std::move(cte_output_schema),
		producer_out.estimated_groups,
		std::move(spool));

	if (!TranslateOptimizerNode(*cte.children[1], lctx, required_output_cols, out) || !out.op)
		return false;

	return true;
}

bool
TranslateCteScanNode(const PhysicalCTEScan &scan,
					 LoweringContext &lctx,
					 OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (state == nullptr || state->runtime_dsa == nullptr)
		return false;

	auto *context = lctx.cte_head;
	while (context != nullptr && context->cte_index != scan.cte_index.index)
		context = context->previous;
	if (context == nullptr || context->producer_raw == nullptr)
	{
		if (lctx.external_ctes != nullptr)
		{
			auto it = lctx.external_ctes->find(scan.cte_index.index);
			if (it != lctx.external_ctes->end())
			{
				const auto &ext = it->second;
				if (ext.output_schema.size() != scan.outputs.size())
				{
					if (pg_yaap_trace_hooks)
						elog(LOG, "pg_yaap: CTE_SCAN '%s' external schema size mismatch (%zu vs %zu)",
							 scan.cte_name.c_str(), ext.output_schema.size(), scan.outputs.size());
					return false;
				}
				const dsa_pointer scan_dp = pipeline::CreateMaterializeScan(state->runtime_dsa);
				if (!DsaPointerIsValid(scan_dp))
					return false;
				out.op = std::make_unique<pipeline::PhysicalMaterialize>(
					ext.layout_dp,
					ext.payload_dp,
					nullptr,
					scan_dp);
				out.cols.clear();
				out.cols.reserve(scan.outputs.size());
				for (const auto &output : scan.outputs)
					out.cols.push_back(output.binding);
				out.schema = ext.output_schema;
				out.outputs = scan.outputs;
				out.estimated_groups = ext.estimated_groups;
				return true;
			}
		}
		elog(ERROR, "pg_yaap: CTE_SCAN '%s' has no materialized producer", scan.cte_name.c_str());
	}

	if (context->output_schema.size() != scan.outputs.size())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: CTE_SCAN '%s' schema size mismatch (%zu vs %zu)",
				 scan.cte_name.c_str(), context->output_schema.size(), scan.outputs.size());
		return false;
	}

	if (context->producer_owner != nullptr)
	{
		out.op = std::move(context->producer_owner);
	}
	else
	{
		const dsa_pointer scan_dp = pipeline::CreateMaterializeScan(state->runtime_dsa);
		if (!DsaPointerIsValid(scan_dp))
			return false;
		out.op = std::make_unique<pipeline::PhysicalMaterialize>(
			context->producer_raw->layout_dp,
			context->producer_raw->payload_dp,
			context->producer_raw,
			scan_dp);
	}

	out.cols.clear();
	out.cols.reserve(scan.outputs.size());
	for (const auto &output : scan.outputs)
		out.cols.push_back(output.binding);
	out.schema = context->output_schema;
	out.outputs = scan.outputs;
	out.estimated_groups = context->estimated_groups;
	return true;
}

bool
TranslateDistinctNode(const PhysicalDistinct &distinct,
					  LoweringContext &lctx,
					  OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (distinct.children.size() != 1 || distinct.children[0] == nullptr ||
		state == nullptr || state->runtime_dsa == nullptr)
		return false;

	std::vector<ColumnRef> child_required;
	for (Expression *expr : distinct.expressions)
		CollectReferencedColumns(expr, child_required);
	for (const auto &output : distinct.outputs)
		AppendUniqueColumnRef(output.binding, child_required);

	OptimizerNodeTranslation child;
	if (!TranslateOptimizerNode(*distinct.children[0], lctx,
								child_required.empty() ? nullptr : &child_required,
								child) ||
		!child.op)
		return false;

	std::vector<ColumnRef> group_cols;
	std::vector<ColumnSchema> group_schemas;
	std::vector<yaap::PhysicalOperator::OutputColumn> group_outputs;

	auto append_group_ref = [&](const ColumnRef &ref, const ColumnSchema &col_schema,
								const yaap::PhysicalOperator::OutputColumn *out_col) {
		for (const auto &existing : group_cols)
		{
			if (existing == ref)
				return;
		}
		group_cols.push_back(ref);
		group_schemas.push_back(col_schema);
		if (out_col != nullptr)
			group_outputs.push_back(*out_col);
	};

	if (distinct.expressions.empty())
	{
		for (size_t i = 0; i < child.cols.size() && i < child.schema.size(); ++i)
		{
			const yaap::PhysicalOperator::OutputColumn *oc =
				i < child.outputs.size() ? &child.outputs[i] : nullptr;
			append_group_ref(child.cols[i], child.schema[i], oc);
		}
	}
	else
	{
		struct ResolvedDistinctExpr {
			ColumnRef ref{};
			const ColumnSchema *col = nullptr;
			const yaap::PhysicalOperator::OutputColumn *output = nullptr;
		};
		std::vector<ResolvedDistinctExpr> resolved_exprs;
		resolved_exprs.reserve(distinct.expressions.size());
		for (Expression *expr : distinct.expressions)
		{
			const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr);
			ColumnRef ref{};
			const ColumnSchema *col = nullptr;
			if (col_expr == nullptr ||
				!LookupNamedExprInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, col) ||
				col == nullptr)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer distinct rejected: group expr not found in child");
				return false;
			}
			const yaap::PhysicalOperator::OutputColumn *matched_output = nullptr;
			for (const auto &oc : distinct.outputs)
			{
				if (oc.binding == ref)
				{
					matched_output = &oc;
					break;
				}
			}
			if (matched_output == nullptr)
			{
				for (const auto &oc : child.outputs)
				{
					if (oc.binding == ref)
					{
						matched_output = &oc;
						break;
					}
				}
			}
			resolved_exprs.push_back(ResolvedDistinctExpr{ref, col, matched_output});
		}
		for (const auto &oc : distinct.outputs)
		{
			bool matched = false;
			for (size_t i = 0; i < child.outputs.size() && i < child.cols.size() && i < child.schema.size(); ++i)
			{
				if (child.outputs[i].binding == oc.binding)
				{
					append_group_ref(child.cols[i], child.schema[i], &oc);
					matched = true;
					break;
				}
			}
			if (!matched)
			{
				const ColumnRef ref = oc.binding;
				const ColumnSchema *col = nullptr;
				if (LookupRawColumn(ref, child.cols, child.schema, col) && col != nullptr)
					append_group_ref(ref, *col, &oc);
			}
		}
		for (const auto &resolved : resolved_exprs)
			append_group_ref(resolved.ref, *resolved.col, resolved.output);
	}

	if (group_cols.empty())
		return false;

	TupleDataLayout hash_layout{};
	if (!BuildHashGroupLayout(group_cols,
							  child.cols,
							  child.schema,
							  {}, {}, {},
							  hash_layout))
		return false;

	const dsa_pointer hash_layout_dp = SerializeTupleDataLayout(hash_layout, state->runtime_dsa);
	if (!DsaPointerIsValid(hash_layout_dp))
		return false;

	PgVector<uint16_t> group_keys;
	group_keys.reserve(group_cols.size());
	for (const ColumnSchema &cs : group_schemas)
		group_keys.push_back(cs.chunk_slot);

	auto hash_op = std::make_unique<PipelineHashAggregate>(
		hash_layout_dp,
		std::move(group_keys),
		PgVector<AggFuncDesc>{},
		InvalidDsaPointer,
		std::max<uint32_t>(1024u, static_cast<uint32_t>(distinct.estimated_cardinality)),
		0);
	hash_op->AddChild(std::move(child.op));

	out.op = std::move(hash_op);
	out.cols = group_cols;
	out.schema = group_schemas;
	for (size_t i = 0; i < out.schema.size(); ++i)
		out.schema[i].chunk_slot = static_cast<uint8_t>(i);
	if (group_outputs.size() == out.cols.size())
		out.outputs = std::move(group_outputs);
	else
		out.outputs = distinct.outputs;
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, distinct.estimated_cardinality));
	return true;
}

static void
CollectUnionAllBranches(const PhysicalOperator *op, std::vector<const PhysicalOperator *> &branches)
{
	if (op == nullptr)
		return;
	if (op->type == PhysicalOperatorType::SET_OPERATION)
	{
		const auto &setop = static_cast<const PhysicalSetOperation &>(*op);
		if (setop.setop_type == yaap::SetOperationType::UNION && setop.all && setop.children.size() == 2)
		{
			CollectUnionAllBranches(setop.children[0].get(), branches);
			CollectUnionAllBranches(setop.children[1].get(), branches);
			return;
		}
	}
	branches.push_back(op);
}

bool
TranslateSetOperationNode(const PhysicalSetOperation &setop,
						  LoweringContext &lctx,
						  OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (setop.setop_type != yaap::SetOperationType::UNION || !setop.all ||
		setop.children.size() != 2 || setop.outputs.empty() ||
		state == nullptr || state->runtime_dsa == nullptr)
		return false;

	std::vector<const PhysicalOperator *> branch_nodes;
	CollectUnionAllBranches(&setop, branch_nodes);
	if (branch_nodes.size() < 2)
		return false;

	std::vector<OptimizerNodeTranslation> branch_outs;
	branch_outs.resize(branch_nodes.size());
	const size_t ncols = setop.outputs.size();
	for (size_t b = 0; b < branch_nodes.size(); ++b)
	{
		if (!TranslateOptimizerNode(*branch_nodes[b], lctx, nullptr, branch_outs[b]) ||
			!branch_outs[b].op ||
			branch_outs[b].schema.size() != ncols ||
			branch_outs[b].cols.size() != ncols)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer union rejected: branch %zu translation/width mismatch (got %zu expected %zu)",
					 b, branch_outs[b].schema.size(), ncols);
			return false;
		}
	}

	auto schema_numeric_scale = [](const ColumnSchema &s) -> int8_t {
		if (!pg_yaap::pipeline::ColumnSchemaIsDecimal(s))
			return 0;
		if (s.logical_type.IsValid() && s.logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
			return s.logical_type.scale;
		return static_cast<int8_t>(yaap::postgres::PgGetNumericScaleFromTypmod(s.typmod));
	};

	const auto &reg = lctx.type_registry;
	std::vector<ColumnSchema> target_schema(ncols);
	for (size_t c = 0; c < ncols; ++c)
	{
		using yaap::core::PhysicalType;
		ColumnSchema chosen = branch_outs[0].schema[c];
		bool has_string = false;
		bool has_float64 = false;
		bool has_float32 = false;
		bool has_numeric = false;
		bool has_wide_numeric = false;
		bool has_int128 = false;
		bool has_int64 = false;
		bool has_uint32 = false;
		bool has_int32 = false;
		bool has_int16 = false;
		bool has_int8 = false;
		int8_t max_scale = 0;

		for (size_t b = 0; b < branch_outs.size(); ++b)
		{
			const ColumnSchema &s = branch_outs[b].schema[c];
			const PhysicalType p = s.storage_phys;
			if (p == PhysicalType::STRING)
				has_string = true;
			else if (p == PhysicalType::FLOAT64)
				has_float64 = true;
			else if (p == PhysicalType::FLOAT32)
				has_float32 = true;
			else if (pg_yaap::pipeline::ColumnSchemaIsDecimal(s))
			{
				has_numeric = true;
				if (p == PhysicalType::INT128 || ColumnSchemaIsWideNumeric(s))
					has_wide_numeric = true;
				const int8_t sc = schema_numeric_scale(s);
				if (sc > max_scale)
					max_scale = sc;
			}
			else if (p == PhysicalType::INT128)
				has_int128 = true;
			else if (p == PhysicalType::INT64)
				has_int64 = true;
			else if (p == PhysicalType::UINT32)
				has_uint32 = true;
			else if (p == PhysicalType::INT32)
				has_int32 = true;
			else if (p == PhysicalType::INT16)
				has_int16 = true;
			else if (p == PhysicalType::INT8)
				has_int8 = true;
		}

		if (has_string)
		{
			for (size_t b = 0; b < branch_outs.size(); ++b)
			{
				const auto &bs = branch_outs[b].schema[c];
				if (bs.storage_phys != PhysicalType::STRING &&
					!pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(bs))
					return false;
			}
			if (chosen.storage_phys != PhysicalType::STRING)
			{
				for (size_t b = 1; b < branch_outs.size(); ++b)
				{
					if (branch_outs[b].schema[c].storage_phys == PhysicalType::STRING)
					{
						chosen = branch_outs[b].schema[c];
						break;
					}
				}
			}
			chosen.storage_phys = PhysicalType::STRING;
			chosen.schema_flags = pg_yaap::pipeline::kColumnSchemaFlagNone;
		}
		else if (has_float64 ||
				 (has_float32 && (has_numeric || has_int128 || has_int64 ||
								  has_uint32 || has_int32 || has_int16 || has_int8)))
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Double(), reg, 0, 0, chosen))
				return false;
		}
		else if (has_float32)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Real(), reg, 0, 0, chosen))
				return false;
		}
		else if (has_numeric)
		{
			const uint8_t prec =
				(has_wide_numeric || has_int128 || has_int64 || max_scale > 6) ? 38 : 18;
			const yaap::core::LogicalType dec_lt = yaap::core::LogicalType::Decimal(prec, max_scale);
			if (!MapLogicalTypeToColumnSchema(dec_lt, reg, 0, 0, chosen))
				return false;
			chosen.typmod = MakeNumericTypmod(prec, max_scale);
			chosen.codec.pg_typmod = chosen.typmod;
		}
		else if (has_int128)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Hugeint(), reg, 0, 0, chosen))
				return false;
		}
		else if (has_int64 || (has_uint32 && (has_int32 || has_int16 || has_int8)))
		{
			bool all_ts_same =
				(chosen.logical_type.id == yaap::core::LogicalTypeId::TIMESTAMP ||
				 chosen.logical_type.id == yaap::core::LogicalTypeId::TIMESTAMPTZ ||
				 chosen.logical_type.id == yaap::core::LogicalTypeId::TIME);
			if (all_ts_same)
			{
				for (size_t b = 1; b < branch_outs.size(); ++b)
				{
					if (branch_outs[b].schema[c].logical_type.id != chosen.logical_type.id)
					{
						all_ts_same = false;
						break;
					}
				}
			}
			const yaap::core::LogicalType dst_lt = all_ts_same
				? chosen.logical_type
				: yaap::core::LogicalType::Bigint();
			if (!MapLogicalTypeToColumnSchema(dst_lt, reg, 0, 0, chosen))
				return false;
		}
		else if (has_uint32)
		{
			if (!MapLogicalTypeToColumnSchema(
					chosen.logical_type.IsValid() ? chosen.logical_type : yaap::core::LogicalType::UInteger(),
					reg, 0, 0, chosen))
				return false;
		}
		else if (has_int32)
		{
			bool all_date =
				(chosen.logical_type.id == yaap::core::LogicalTypeId::DATE ||
				 yaap::postgres::PgEdgeCodec::IsPgDateOid(chosen.type_oid));
			if (all_date)
			{
				for (size_t b = 1; b < branch_outs.size(); ++b)
				{
					const auto &bs = branch_outs[b].schema[c];
					if (bs.logical_type.id != yaap::core::LogicalTypeId::DATE &&
						!yaap::postgres::PgEdgeCodec::IsPgDateOid(bs.type_oid))
					{
						all_date = false;
						break;
					}
				}
			}
			const yaap::core::LogicalType dst_lt = all_date
				? yaap::core::LogicalType::Date()
				: yaap::core::LogicalType::Integer();
			if (!MapLogicalTypeToColumnSchema(dst_lt, reg, 0, 0, chosen))
				return false;
		}
		else if (has_int16)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Smallint(), reg, 0, 0, chosen))
				return false;
		}
		else
		{
			/* Uniform INT8 (BOOL or single-byte CHAR(1)) */
			const bool is_c1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(chosen);
			for (size_t b = 1; b < branch_outs.size(); ++b)
			{
				if (pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(branch_outs[b].schema[c]) != is_c1)
					return false;
			}
		}
		chosen.chunk_slot = static_cast<uint8_t>(c);
		target_schema[c] = chosen;
	}

	std::vector<ColumnRef> target_cols;
	target_cols.reserve(ncols);
	for (size_t c = 0; c < ncols; ++c)
		target_cols.push_back(setop.outputs[c].binding);

	TupleDataLayout output_layout{};
	if (!BuildHashGroupLayout(target_cols, target_cols, target_schema, {}, {}, {}, output_layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&output_layout);
	const dsa_pointer output_layout_dp = SerializeTupleDataLayout(output_layout, state->runtime_dsa);
	const dsa_pointer payload_dp = pipeline::CreateMaterializeShared(state->runtime_dsa);
	const dsa_pointer scan_dp = pipeline::CreateMaterializeScan(state->runtime_dsa);
	if (!DsaPointerIsValid(output_layout_dp) || !DsaPointerIsValid(payload_dp) || !DsaPointerIsValid(scan_dp))
		return false;

	auto union_op = std::make_unique<pipeline::PhysicalMaterialize>(
		output_layout_dp, payload_dp, nullptr, scan_dp);

	for (size_t b = 0; b < branch_outs.size(); ++b)
	{
		using yaap::core::PhysicalType;
		auto &bo = branch_outs[b];
		yaap::core::ExprProgram cast_prog;
		std::vector<ColumnSchema> effective_schema = bo.schema;
		uint8_t next_slot = NextFreeSlot(bo.schema);

		auto is_int_or_uint_col = [](const ColumnSchema &cs) noexcept {
			if (pg_yaap::pipeline::ColumnSchemaIsDecimal(cs) ||
				pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(cs) ||
				cs.logical_type.id == yaap::core::LogicalTypeId::BOOLEAN ||
				cs.logical_type.IsDateOrTimestamp())
				return false;
			return cs.storage_phys == PhysicalType::INT16 ||
				   cs.storage_phys == PhysicalType::INT32 ||
				   cs.storage_phys == PhysicalType::UINT32 ||
				   cs.storage_phys == PhysicalType::INT64 ||
				   cs.storage_phys == PhysicalType::INT128;
		};

		for (size_t c = 0; c < ncols; ++c)
		{
			const ColumnSchema &src = bo.schema[c];
			const ColumnSchema &dst = target_schema[c];
			const int8_t src_scale = schema_numeric_scale(src);
			const int8_t dst_scale = schema_numeric_scale(dst);
			const bool src_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(src);
			const bool dst_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(dst);
			const bool src_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(src);
			const bool dst_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(dst);
			if (src.storage_phys == dst.storage_phys &&
				src_is_dec == dst_is_dec &&
				src_is_char1 == dst_is_char1 &&
				src_scale == dst_scale)
			{
				effective_schema[c].typmod = dst.typmod;
				effective_schema[c].codec.pg_typmod = dst.typmod;
				effective_schema[c].logical_type.precision = dst.logical_type.precision;
				continue;
			}

			if (next_slot >= kDataChunkMaxSlots)
				return false;
			const uint16_t first_step = static_cast<uint16_t>(cast_prog.steps.size());
			const uint8_t dst_slot = next_slot++;
			const yaap::core::LogicalType src_lt = SchemaLogicalType(src);
			const yaap::core::LogicalType dst_lt = SchemaLogicalType(dst);
			const yaap::core::StepOperand src_op = yaap::core::MakeStepOperand(src.chunk_slot, src_lt);
			const yaap::core::StepOperand dst_op = yaap::core::MakeStepOperand(dst_slot, dst_lt);

			yaap::core::SerializedExprStep step{};
			if (src_is_char1 && dst.storage_phys == PhysicalType::STRING)
			{
				const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
					yaap::core::NativeKernelId::kChar1ByteToStr,
					"char1_to_str",
					{src_lt},
					dst_lt);
				step.kind = yaap::core::StepKind::CALL_SCALAR;
				step.func_binding_idx = cast_prog.AddFuncBinding(bf);
				step.bind_data = bf.bind_data;
			}
			else if (is_int_or_uint_col(src) && is_int_or_uint_col(dst))
			{
				if (dst.storage_phys == PhysicalType::INT128)
				{
					step.kind = yaap::core::StepKind::COPY_SLOT;
				}
				else
				{
					const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
						yaap::core::NativeKernelId::kCastIntToInt,
						"cast",
						{src_lt},
						dst_lt);
					step.kind = yaap::core::StepKind::CALL_SCALAR;
					step.func_binding_idx = cast_prog.AddFuncBinding(bf);
					step.bind_data = bf.bind_data;
				}
			}
			else if (is_int_or_uint_col(src) && dst_is_dec)
			{
				const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
					yaap::core::NativeKernelId::kCastIntToDec,
					"cast",
					{src_lt},
					dst_lt);
				step.kind = yaap::core::StepKind::CALL_SCALAR;
				step.func_binding_idx = cast_prog.AddFuncBinding(bf);
				step.bind_data = bf.bind_data;
			}
			else if (src_is_dec && dst_is_dec &&
					 (src_scale != dst_scale || src.storage_phys != dst.storage_phys))
			{
				const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
					yaap::core::NativeKernelId::kCastDecToDec,
					"cast",
					{src_lt},
					dst_lt);
				step.kind = yaap::core::StepKind::CALL_SCALAR;
				step.func_binding_idx = cast_prog.AddFuncBinding(bf);
				step.bind_data = bf.bind_data;
			}
			else if (src.storage_phys == PhysicalType::FLOAT32 &&
					 dst.storage_phys == PhysicalType::FLOAT64)
			{
				const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
					yaap::core::NativeKernelId::kCastFloatToFloat,
					"cast",
					{yaap::core::LogicalType::Real()},
					yaap::core::LogicalType::Double());
				step.kind = yaap::core::StepKind::CALL_SCALAR;
				step.func_binding_idx = cast_prog.AddFuncBinding(bf);
				step.bind_data = bf.bind_data;
			}
			else if (is_int_or_uint_col(src) &&
					 (dst.storage_phys == PhysicalType::FLOAT32 ||
					  dst.storage_phys == PhysicalType::FLOAT64))
			{
				const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
					yaap::core::NativeKernelId::kCastIntToFloat,
					"cast",
					{src_lt},
					dst_lt);
				step.kind = yaap::core::StepKind::CALL_SCALAR;
				step.func_binding_idx = cast_prog.AddFuncBinding(bf);
				step.bind_data = bf.bind_data;
			}
			else if (src_is_dec &&
					 (dst.storage_phys == PhysicalType::FLOAT32 ||
					  dst.storage_phys == PhysicalType::FLOAT64))
			{
				const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
					yaap::core::NativeKernelId::kCastDecToFloat,
					"cast",
					{src_lt},
					dst_lt);
				step.kind = yaap::core::StepKind::CALL_SCALAR;
				step.func_binding_idx = cast_prog.AddFuncBinding(bf);
				step.bind_data = bf.bind_data;
			}
			else
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer union rejected: unsupported column cast phys %d -> %d on col %zu",
						 static_cast<int>(src.storage_phys), static_cast<int>(dst.storage_phys), c);
				return false;
			}

			step.out = dst_op;
			std::vector<yaap::core::StepOperand> args{src_op};
			cast_prog.AppendStep(step, &args);
			cast_prog.exprs.push_back(yaap::core::BoundExprDesc{
				first_step, 1, dst_slot, dst_scale, 0});

			effective_schema[c] = dst;
			effective_schema[c].chunk_slot = dst_slot;
		}

		std::unique_ptr<PipelineOperator> branch_pipe = std::move(bo.op);
		if (!cast_prog.exprs.empty())
		{
			const dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(bo.schema, state->runtime_dsa);
			auto proj_op = std::make_unique<PipelineProjection>(
				input_schema_dp,
				InvalidDsaPointer,
				std::move(cast_prog));
			proj_op->AddChild(std::move(branch_pipe));
			branch_pipe = std::move(proj_op);
		}

		TupleDataLayout branch_layout{};
		if (!BuildHashGroupLayout(bo.cols, bo.cols, effective_schema, {}, {}, {}, branch_layout))
			return false;
		pipeline::TupleDataLayoutEnableValidity(&branch_layout);
		const dsa_pointer branch_layout_dp = SerializeTupleDataLayout(branch_layout, state->runtime_dsa);
		if (!DsaPointerIsValid(branch_layout_dp))
			return false;

		union_op->AddUnionBranch(std::move(branch_pipe), branch_layout_dp);
	}

	out.op = std::move(union_op);
	out.cols = std::move(target_cols);
	out.schema = std::move(target_schema);
	out.outputs = setop.outputs;
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, setop.estimated_cardinality));
	return true;
}

static bool
MapWindowFuncKind(const std::string &name, pg_yaap::pipeline::WindowFuncKind &out_kind)
{
	if (name == "row_number") { out_kind = pg_yaap::pipeline::WindowFuncKind::ROW_NUMBER; return true; }
	if (name == "rank") { out_kind = pg_yaap::pipeline::WindowFuncKind::RANK; return true; }
	if (name == "dense_rank") { out_kind = pg_yaap::pipeline::WindowFuncKind::DENSE_RANK; return true; }
	if (name == "lag") { out_kind = pg_yaap::pipeline::WindowFuncKind::LAG; return true; }
	if (name == "lead") { out_kind = pg_yaap::pipeline::WindowFuncKind::LEAD; return true; }
	if (name == "sum") { out_kind = pg_yaap::pipeline::WindowFuncKind::SUM; return true; }
	if (name == "count") { out_kind = pg_yaap::pipeline::WindowFuncKind::COUNT; return true; }
	if (name == "avg") { out_kind = pg_yaap::pipeline::WindowFuncKind::AVG; return true; }
	if (name == "min") { out_kind = pg_yaap::pipeline::WindowFuncKind::MIN; return true; }
	if (name == "max") { out_kind = pg_yaap::pipeline::WindowFuncKind::MAX; return true; }
	if (name == "first_value") { out_kind = pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE; return true; }
	if (name == "last_value") { out_kind = pg_yaap::pipeline::WindowFuncKind::LAST_VALUE; return true; }
	if (name == "nth_value") { out_kind = pg_yaap::pipeline::WindowFuncKind::NTH_VALUE; return true; }
	if (name == "ntile") { out_kind = pg_yaap::pipeline::WindowFuncKind::NTILE; return true; }
	if (name == "percent_rank") { out_kind = pg_yaap::pipeline::WindowFuncKind::PERCENT_RANK; return true; }
	if (name == "cume_dist") { out_kind = pg_yaap::pipeline::WindowFuncKind::CUME_DIST; return true; }
	return false;
}

static bool
ExtractWindowIntConstant(const Expression *expr, int64_t &out_val)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const BoundConstantExpression *>(expr);
		if (c->IsNull())
			return false;
		if (c->val.HasInt64())
		{
			out_val = c->val.GetInt64();
			return true;
		}
		char *endptr = nullptr;
		long long v = std::strtoll(c->Text().c_str(), &endptr, 10);
		if (endptr == c->Text().c_str() || *endptr != '\0')
			return false;
		out_val = static_cast<int64_t>(v);
		return true;
	}
	if (expr->type == ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const BoundCastExpression *>(expr);
		if (cast->child != nullptr && cast->return_type.IsIntegral())
			return ExtractWindowIntConstant(cast->child.get(), out_val);
	}
	if (expr->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
		if (fn->children.size() == 1 &&
			(fn->function_name == "int4" || fn->function_name == "int8" || fn->function_name == "int2" ||
			 (fn->function_name == "cast" && fn->return_type.IsIntegral())))
			return ExtractWindowIntConstant(fn->children[0].get(), out_val);
	}
	return false;
}

bool
TranslateWindowNode(const PhysicalWindow &window,
					LoweringContext &lctx,
					const std::vector<ColumnRef> *required_output_cols,
					OptimizerNodeTranslation &out)
{
	PgYaapQueryState *state = lctx.state;
	if (window.children.size() != 1 || window.children[0] == nullptr ||
		state == nullptr || state->runtime_dsa == nullptr)
		return false;

	const size_t n_wfuncs = !window.window_exprs.empty()
		? window.window_exprs.size()
		: window.function_names.size();
	if (n_wfuncs == 0)
		return false;

	std::vector<ColumnRef> child_required;
	if (required_output_cols != nullptr && !required_output_cols->empty())
	{
		for (const ColumnRef &ref : *required_output_cols)
		{
			if (ref.table_index != window.table_index)
				AppendUniqueColumnRef(ref, child_required);
		}
	}
	else
	{
		for (const auto &oc : window.children[0]->outputs)
			AppendUniqueColumnRef(oc.binding, child_required);
	}
	for (Expression *p : window.partitions)
		CollectReferencedColumns(p, child_required);
	for (Expression *o : window.orders)
		CollectReferencedColumns(o, child_required);
	for (const auto &wexpr : window.window_exprs)
	{
		for (Expression *a : wexpr.args)
			CollectReferencedColumns(a, child_required);
		if (wexpr.filter_expr != nullptr)
			CollectReferencedColumns(wexpr.filter_expr, child_required);
	}

	OptimizerNodeTranslation child;
	if (!TranslateOptimizerNode(*window.children[0], lctx,
								child_required.empty() ? nullptr : &child_required,
								child) ||
		!child.op)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer window rejected: child translation failed");
		return false;
	}

	std::vector<ColumnRef> effective_cols = child.cols;
	std::vector<ColumnSchema> effective_schema = child.schema;
	yaap::core::ExprProgram project_prog;
	std::vector<MaterializedOptExpr> materialized_exprs;
	uint8_t next_slot = NextFreeSlot(child.schema);
	size_t synth_col_idx = 0;
	const auto &reg = lctx.type_registry;

	auto ensure_expr_in_layout = [&](Expression *expr, uint16_t &out_layout_idx) -> bool
	{
		if (expr == nullptr)
			return false;
		if (const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr))
		{
			ColumnRef ref{};
			const ColumnSchema *col = nullptr;
			if ((LookupNamedExprInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, col) && col != nullptr) ||
				(LookupBindingColumn(col_expr->binding, child.cols, child.schema, ref, col) && col != nullptr))
			{
				for (size_t i = 0; i < effective_cols.size(); ++i)
				{
					if (effective_cols[i] == ref)
					{
						out_layout_idx = static_cast<uint16_t>(i);
						return true;
					}
				}
			}
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer window rejected: missing column binding (%zu,%zu)",
					 col_expr->binding.table_index.index, col_expr->binding.column_index.index);
			return false;
		}

		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(expr,
								  project_prog,
								  next_slot,
								  &child.outputs,
								  child.cols,
								  child.schema,
								  &materialized_exprs,
								  comp_res,
								  false,
								  lctx.runtime_resolver,
								  lctx.runtime_param_binder))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer window rejected: expr compile failed type=%d",
					 static_cast<int>(expr->type));
			return false;
		}
		if (expr->type != ExpressionType::BOUND_COLUMN_REF)
		{
			materialized_exprs.push_back(MaterializedOptExpr{
				expr, comp_res.type, comp_res.phys, comp_res.numeric_scale, comp_res.slot});
		}
		ColumnSchema mapped{};
		if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
			return false;
		effective_cols.push_back(ColumnRef{
			yaap::TableIndex{yaap::ColumnBinding::kInvalidIndex - 2u},
			yaap::ProjectionIndex{synth_col_idx++}});
		effective_schema.push_back(mapped);
		out_layout_idx = static_cast<uint16_t>(effective_cols.size() - 1);
		return true;
	};

	std::vector<uint16_t> part_key_indices;
	part_key_indices.reserve(window.partitions.size());
	for (Expression *p : window.partitions)
	{
		uint16_t idx = 0;
		if (!ensure_expr_in_layout(p, idx))
			return false;
		part_key_indices.push_back(idx);
	}

	std::vector<SortKeyDesc> order_key_descs;
	order_key_descs.reserve(window.orders.size());
	for (size_t i = 0; i < window.orders.size(); ++i)
	{
		uint16_t idx = 0;
		if (!ensure_expr_in_layout(window.orders[i], idx))
			return false;
		SortKeyDesc sk{};
		sk.collation_oid = NormalizeSortCollationOid(
			window.orders[i] ? window.orders[i]->return_type : yaap::core::LogicalType::Invalid(),
			idx < effective_schema.size() ? effective_schema[idx].logical_type : yaap::core::LogicalType::Invalid());
		sk.col_idx = idx;
		sk.asc = i < window.order_ascending.size() ? window.order_ascending[i] : true;
		sk.nulls_first = i < window.order_nulls_first.size() ? window.order_nulls_first[i] : !sk.asc;
		order_key_descs.push_back(sk);
	}

	std::vector<pg_yaap::pipeline::WindowFuncDesc> wf_descs;
	std::vector<ColumnSchema> wf_out_schemas;
	wf_descs.reserve(n_wfuncs);
	wf_out_schemas.reserve(n_wfuncs);

	for (size_t w = 0; w < n_wfuncs; ++w)
	{
		const std::string &fname = w < window.window_exprs.size()
			? window.window_exprs[w].function_name
			: window.function_names[w];
		pg_yaap::pipeline::WindowFuncKind kind{};
		if (!MapWindowFuncKind(fname, kind))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer window rejected: unsupported function %s", fname.c_str());
			return false;
		}
		pg_yaap::pipeline::WindowFuncDesc desc{};
		desc.kind = kind;
		desc.frame_exclude = pg_yaap::pipeline::WindowFrameExcludeDesc::NO_OTHERS;
		desc.arg_col_idx = UINT16_MAX;
		desc.default_col_idx = UINT16_MAX;
		desc.arg2_col_idx = UINT16_MAX;
		desc.filter_col_idx = UINT16_MAX;
		desc.lag_offset = 1;
		if (!order_key_descs.empty() && order_key_descs[0].col_idx < effective_schema.size())
		{
			const ColumnSchema &ok_cs = effective_schema[order_key_descs[0].col_idx];
			Oid resolved_oid = yaap::postgres::PgEdgeCodec::PgTypeOidForLogicalType(ok_cs.logical_type);
			if (!OidIsValid(resolved_oid))
				resolved_oid = ok_cs.type_oid;
			desc.order_key_type_oid = resolved_oid;
			desc.order_key_is_decimal = pg_yaap::pipeline::ColumnSchemaIsDecimal(ok_cs) ? 1 : 0;
			if (desc.order_key_is_decimal != 0)
				(void) ColumnNumericScale(ok_cs, desc.order_key_scale);
		}
		if (w < window.window_exprs.size())
		{
			const auto &we = window.window_exprs[w];
			desc.frame_mode = static_cast<pg_yaap::pipeline::WindowFrameModeDesc>(we.frame_mode);
			desc.frame_start = static_cast<pg_yaap::pipeline::WindowFrameBoundDesc>(we.frame_start);
			desc.frame_end = static_cast<pg_yaap::pipeline::WindowFrameBoundDesc>(we.frame_end);
			desc.frame_exclude = static_cast<pg_yaap::pipeline::WindowFrameExcludeDesc>(we.frame_exclude);
			desc.start_offset = we.start_offset;
			desc.end_offset = we.end_offset;
			desc.start_range_offset = we.start_range_offset;
			desc.end_range_offset = we.end_range_offset;

			if (kind == pg_yaap::pipeline::WindowFuncKind::LAG ||
				kind == pg_yaap::pipeline::WindowFuncKind::LEAD)
			{
				if (we.args.empty() || !ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
					return false;
				if (we.args.size() >= 2)
				{
					int64_t off = 1;
					if (!ExtractWindowIntConstant(we.args[1], off) || off < 0)
						return false;
					desc.lag_offset = off;
				}
				if (we.args.size() >= 3)
				{
					if (!ensure_expr_in_layout(we.args[2], desc.default_col_idx))
						return false;
				}
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::NTH_VALUE)
			{
				if (we.args.size() < 2 ||
					!ensure_expr_in_layout(we.args[0], desc.arg_col_idx) ||
					!ensure_expr_in_layout(we.args[1], desc.arg2_col_idx))
					return false;
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE ||
					 kind == pg_yaap::pipeline::WindowFuncKind::LAST_VALUE ||
					 kind == pg_yaap::pipeline::WindowFuncKind::NTILE)
			{
				if (we.args.empty() || !ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
					return false;
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::SUM ||
					 kind == pg_yaap::pipeline::WindowFuncKind::COUNT ||
					 kind == pg_yaap::pipeline::WindowFuncKind::AVG ||
					 kind == pg_yaap::pipeline::WindowFuncKind::MIN ||
					 kind == pg_yaap::pipeline::WindowFuncKind::MAX)
			{
				if (!we.args.empty())
				{
					if (!ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
						return false;
				}
				else if (kind != pg_yaap::pipeline::WindowFuncKind::COUNT)
				{
					return false;
				}
			}
			if (we.filter_expr != nullptr)
			{
				if (!ensure_expr_in_layout(we.filter_expr, desc.filter_col_idx))
					return false;
			}
		}
		else
		{
			desc.frame_mode = pg_yaap::pipeline::WindowFrameModeDesc::RANGE;
			desc.frame_start = pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_PRECEDING;
			desc.frame_end = window.orders.empty()
				? pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_FOLLOWING
				: pg_yaap::pipeline::WindowFrameBoundDesc::CURRENT_ROW;
		}

		if (next_slot >= kDataChunkMaxSlots)
			return false;
		const uint8_t out_slot = next_slot++;
		ColumnSchema out_cs{};

		if (kind == pg_yaap::pipeline::WindowFuncKind::ROW_NUMBER ||
			kind == pg_yaap::pipeline::WindowFuncKind::RANK ||
			kind == pg_yaap::pipeline::WindowFuncKind::DENSE_RANK ||
			kind == pg_yaap::pipeline::WindowFuncKind::COUNT)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Bigint(), reg, out_slot, 0, out_cs))
				return false;
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::NTILE)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Integer(), reg, out_slot, 0, out_cs))
				return false;
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::PERCENT_RANK ||
				 kind == pg_yaap::pipeline::WindowFuncKind::CUME_DIST)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Double(), reg, out_slot, 0, out_cs))
				return false;
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::AVG)
		{
			const ColumnSchema &arg_cs = effective_schema[desc.arg_col_idx];
			if (arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT32 ||
				arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT64)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Double(), reg, out_slot, 0, out_cs))
					return false;
			}
			else
			{
				int8_t in_scale = 0;
				if (pg_yaap::pipeline::ColumnSchemaIsDecimal(arg_cs))
					(void) ColumnNumericScale(arg_cs, in_scale);
				const uint8_t extra_scale = (in_scale <= 2) ? 4
					: static_cast<uint8_t>(std::max<int>(0, 6 - in_scale));
				const int32 out_scale = static_cast<int32>(in_scale) + static_cast<int32>(extra_scale);
				desc.avg_extra_scale = extra_scale;
				const yaap::core::LogicalType avg_lt =
					yaap::core::LogicalType::Decimal(38, static_cast<int8_t>(out_scale));
				if (!MapLogicalTypeToColumnSchema(avg_lt, reg, out_slot, 0, out_cs))
					return false;
				out_cs.typmod = MakeNumericTypmod(38, out_scale);
				out_cs.codec.pg_typmod = out_cs.typmod;
			}
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::SUM)
		{
			const ColumnSchema &arg_cs = effective_schema[desc.arg_col_idx];
			if (arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT64)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Double(), reg, out_slot, 0, out_cs))
					return false;
			}
			else if (arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT32)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Real(), reg, out_slot, 0, out_cs))
					return false;
			}
			else if (pg_yaap::pipeline::ColumnSchemaIsDecimal(arg_cs))
			{
				int8_t in_scale = 0;
				(void) ColumnNumericScale(arg_cs, in_scale);
				const yaap::core::LogicalType sum_lt =
					yaap::core::LogicalType::Decimal(38, in_scale);
				if (!MapLogicalTypeToColumnSchema(sum_lt, reg, out_slot, 0, out_cs))
					return false;
				out_cs.typmod = MakeNumericTypmod(38, in_scale);
				out_cs.codec.pg_typmod = out_cs.typmod;
			}
			else if (arg_cs.storage_phys == yaap::core::PhysicalType::INT64)
			{
				const yaap::core::LogicalType sum_lt =
					yaap::core::LogicalType::Decimal(38, 0);
				if (!MapLogicalTypeToColumnSchema(sum_lt, reg, out_slot, 0, out_cs))
					return false;
				out_cs.typmod = MakeNumericTypmod(38, 0);
				out_cs.codec.pg_typmod = out_cs.typmod;
			}
			else
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Bigint(), reg, out_slot, 0, out_cs))
					return false;
			}
		}
		else
		{
			/* LAG, LEAD, MIN, MAX inherit argument schema */
			out_cs = effective_schema[desc.arg_col_idx];
			out_cs.chunk_slot = out_slot;
			out_cs.src_attno = 0;
		}
		desc.out_chunk_slot = out_slot;
		desc.out_storage_phys = out_cs.storage_phys;
		desc.out_is_decimal = pg_yaap::pipeline::ColumnSchemaIsDecimal(out_cs) ? 1 : 0;
		if (kind == pg_yaap::pipeline::WindowFuncKind::MIN ||
			kind == pg_yaap::pipeline::WindowFuncKind::MAX)
		{
			/* MIN/MAX over strings order the partition rows with the argument's
			 * collation; comparing bytes answered with the wrong row wherever
			 * the database locale does not sort by bytes. */
			const yaap::core::LogicalType arg_lt =
				(w < window.window_exprs.size() && !window.window_exprs[w].args.empty() &&
				 window.window_exprs[w].args[0] != nullptr)
					? window.window_exprs[w].args[0]->return_type
					: yaap::core::LogicalType::Invalid();
			desc.arg_collation_oid = NormalizeSortCollationOid(
				arg_lt, desc.arg_col_idx < effective_schema.size()
					? effective_schema[desc.arg_col_idx].logical_type
					: yaap::core::LogicalType::Invalid());
		}
		wf_descs.push_back(desc);
		wf_out_schemas.push_back(out_cs);
	}

	const bool has_win_proj = !project_prog.exprs.empty();
	std::unique_ptr<PipelineOperator> win_child = std::move(child.op);
	if (has_win_proj)
	{
		const dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(child.schema, state->runtime_dsa);
		auto project_op = std::make_unique<PipelineProjection>(
			input_schema_dp,
			InvalidDsaPointer,
			std::move(project_prog));
		project_op->AddChild(std::move(win_child));
		win_child = std::move(project_op);
	}

	TupleDataLayout input_layout{};
	if (!BuildHashGroupLayout(effective_cols, effective_cols, effective_schema, {}, {}, {}, input_layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&input_layout);
	const dsa_pointer input_layout_dp = SerializeTupleDataLayout(input_layout, state->runtime_dsa);
	const dsa_pointer part_keys_dp = part_key_indices.empty() ? InvalidDsaPointer
		: BuildFilterArray(state->runtime_dsa, part_key_indices.data(), sizeof(uint16_t), part_key_indices.size());
	const dsa_pointer order_keys_dp = order_key_descs.empty() ? InvalidDsaPointer
		: BuildFilterArray(state->runtime_dsa, order_key_descs.data(), sizeof(SortKeyDesc), order_key_descs.size());
	const dsa_pointer wf_descs_dp = BuildFilterArray(
		state->runtime_dsa, wf_descs.data(), sizeof(pg_yaap::pipeline::WindowFuncDesc), wf_descs.size());
	if (!DsaPointerIsValid(input_layout_dp) || !DsaPointerIsValid(wf_descs_dp))
		return false;

	pipeline::PhysicalMaterialize *direct_union_mat = nullptr;
	if (!has_win_proj && win_child != nullptr &&
		win_child->type() == pg_yaap::pipeline::PhysicalOperatorType::MATERIALIZE)
	{
		auto *mat = static_cast<pg_yaap::pipeline::PhysicalMaterialize *>(win_child.get());
		if (mat->producer == nullptr && !mat->union_branch_sinks.empty())
			direct_union_mat = mat;
	}

	const dsa_pointer shared_payload_dp = (direct_union_mat != nullptr)
		? pg_yaap::pipeline::CreateWindowSharedPayload(
			state->runtime_dsa, static_cast<uint16_t>(part_key_indices.size()))
		: InvalidDsaPointer;

	auto win_op = std::make_unique<PipelineWindow>(
		input_layout_dp,
		part_keys_dp,
		static_cast<uint16_t>(part_key_indices.size()),
		order_keys_dp,
		static_cast<uint16_t>(order_key_descs.size()),
		wf_descs_dp,
		static_cast<uint16_t>(wf_descs.size()),
		shared_payload_dp,
		nullptr,
		window.rank_limit);
	if (direct_union_mat != nullptr)
	{
		for (auto &branch_sink : direct_union_mat->union_branch_sinks)
		{
			win_op->AddUnionBranch(branch_sink->TakeChild(0), branch_sink->layout_dp);
		}
		win_child.reset();
	}
	else
	{
		win_op->AddChild(std::move(win_child));
	}

	out.op = std::move(win_op);
	out.cols = child.cols;
	out.schema = child.schema;
	out.outputs = child.outputs;
	for (size_t w = 0; w < n_wfuncs; ++w)
	{
		const yaap::ColumnBinding wb{window.table_index, yaap::ProjectionIndex{w}};
		out.cols.push_back(wb);
		out.schema.push_back(wf_out_schemas[w]);
		std::string col_name = w < window.output_names.size()
			? window.output_names[w]
			: ("window" + std::to_string(w + 1));
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			wb, "window", std::move(col_name), wf_out_schemas[w].logical_type});
	}
	out.estimated_groups = 0;
	return true;
}

}  // namespace pg_yaap::optimizer_translator_detail
