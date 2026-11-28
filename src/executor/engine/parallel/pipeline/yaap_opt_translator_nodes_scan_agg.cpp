#include "parallel/pipeline/yaap_pipeline_init_internal.hpp"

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
		if (SameColumnRef(ref, cols[i]))
		{
			out_col = &schema[i];
			if (i < outputs.size())
				out_output = &outputs[i];
			return true;
		}
	}
	for (size_t i = 0; i < outputs.size() && i < schema.size(); ++i)
	{
		const ColumnRef output_ref = BindingToColumnRef(outputs[i].binding);
		if (!SameColumnRef(ref, output_ref))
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
		if (ref.varno != child.cols[idx].varno ||
			ref.attno != child.cols[idx].attno ||
			col->chunk_slot != child.schema[idx].chunk_slot ||
			col->decode_kind != child.schema[idx].decode_kind ||
			col->type_oid != child.schema[idx].type_oid ||
			col->typmod != child.schema[idx].typmod)
			return false;
		raw_output_cols.push_back(ColumnRef{
			static_cast<Index>(projection.table_index.index + 1),
			static_cast<AttrNumber>(raw_output_cols.size() + 1)});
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
				 "pg_yaap: pure projection out_col[%zu]=(%u,%d)",
				 i,
				 out.cols[i].varno,
				 out.cols[i].attno);
	}
	if (pg_yaap_trace_hooks && out.outputs.size() != out.cols.size())
		elog(LOG,
			 "pg_yaap: pure projection output mismatch table_index=%zu out_cols=%zu out_outputs=%zu child_cols=%zu child_outputs=%zu",
			 projection.table_index.index,
			 out.cols.size(),
			 out.outputs.size(),
			 child.cols.size(),
			 child.outputs.size());
	out.final_sort_keys = child.final_sort_keys;
	out.limit_count = child.limit_count;
	out.limit_offset = child.limit_offset;
	out.estimated_groups = child.estimated_groups;
	return true;
}

bool
TranslateProjectionNode(const PhysicalProjection &projection,
						QueryDesc *queryDesc,
						PgYaapQueryState *state,
						const std::vector<ColumnRef> *required_output_cols,
						OptimizerNodeTranslation &out)
{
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
	const Index projection_varno = static_cast<Index>(projection.table_index.index + 1);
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
				projection_varno,
				static_cast<AttrNumber>(idx + 1)};
			for (const ColumnRef &required : *required_output_cols)
			{
				if (SameColumnRef(required, projected_ref))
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
			if (ref.varno == projection_varno &&
				ref.attno > 0 &&
				ref.attno <= static_cast<AttrNumber>(projection.select_list.size()))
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
	if (!TranslateOptimizerNode(*projection.children[0], queryDesc, state, child_required_ptr, child) || child.op == nullptr)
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
				 "pg_yaap: projection child_col[%zu]=(%u,%d) decode=%d slot=%u",
				 i,
				 child.cols[i].varno,
				 child.cols[i].attno,
				 static_cast<int>(child.schema[i].decode_kind),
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
				 "pg_yaap: projection hidden_candidate[%zu]=(%u,%d)",
				 i,
				 hidden_passthrough_candidates[i].varno,
				 hidden_passthrough_candidates[i].attno);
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

	/* Remap child.final_sort_keys across this projection; preserve any resjunk sort keys
	 * not directly projected by appending them to hidden_passthrough. */
	std::vector<SortKeyDesc> remapped_sort_keys = child.final_sort_keys;
	if (!remapped_sort_keys.empty())
	{
		for (SortKeyDesc &sk : remapped_sort_keys)
		{
			if (sk.col_idx >= child.cols.size())
				continue;
			const ColumnRef &sort_ref = child.cols[sk.col_idx];
			uint16_t mapped_idx = UINT16_MAX;
			for (size_t out_i = 0; out_i < selected_select_list.size(); ++out_i)
			{
				const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(selected_select_list[out_i]);
				if (col_expr == nullptr)
					continue;
				ColumnRef in_ref{};
				const ColumnSchema *in_col = nullptr;
				if (LookupProjectionInputColumn(col_expr, &child.outputs, child.cols, child.schema, in_ref, in_col) &&
					SameColumnRef(in_ref, sort_ref))
				{
					mapped_idx = static_cast<uint16_t>(out_i);
					break;
				}
			}
			if (mapped_idx == UINT16_MAX)
			{
				size_t hp_idx = hidden_passthrough.size();
				for (size_t h = 0; h < hidden_passthrough.size(); ++h)
				{
					if (SameColumnRef(hidden_passthrough[h], sort_ref))
					{
						hp_idx = h;
						break;
					}
				}
				if (hp_idx == hidden_passthrough.size())
					hidden_passthrough.push_back(sort_ref);
				mapped_idx = static_cast<uint16_t>(selected_select_list.size() + hp_idx);
			}
			sk.col_idx = mapped_idx;
		}
	}

	if (hidden_passthrough.empty() &&
		selected_select_list.size() == projection.select_list.size() &&
		TryBuildPureProjection(projection, projection.children[0].get(), selected_select_list, required_output_cols, child, out))
		return true;

	std::vector<ProjectStep> steps;
	std::vector<ProjectExprDesc> expr_descs;
	std::vector<char> string_consts;
	std::vector<ColumnSchema> out_schema;
	uint8_t next_slot = NextFreeSlot(child.schema);
	for (Expression *expr : selected_select_list)
	{
		const uint16_t first_step_idx = static_cast<uint16_t>(steps.size());
		int8_t result_scale = 0;
		uint8_t result_slot = 0;
		Oid type_oid = InvalidOid;
		int32 typmod = -1;
		bool lowered = false;
		if (!InferProjectionExprSchema(expr, child.cols, child.schema, type_oid, typmod, result_scale))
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
					for (size_t j = 0; j < child.cols.size(); ++j)
						elog(LOG,
							 "pg_yaap: optimizer projection child_col[%zu]=(%u,%d)",
							 j,
							 child.cols[j].varno,
							 child.cols[j].attno);
				}
				if (expr->type == ExpressionType::BOUND_FUNCTION)
					elog(LOG, "pg_yaap: optimizer projection rejected: schema infer failed fn=%s children=%zu",
						 static_cast<const BoundFunctionExpression *>(expr)->function_name.c_str(),
						 static_cast<const BoundFunctionExpression *>(expr)->children.size());
				else if (expr->type == ExpressionType::BOUND_AGGREGATE)
					elog(LOG, "pg_yaap: optimizer projection rejected: expr lowering failed agg=%s",
						 static_cast<const BoundAggregateExpression *>(expr)->function_name.c_str());
				else
					elog(LOG, "pg_yaap: optimizer projection rejected: expr lowering failed type=%d",
						 static_cast<int>(expr->type));
			}
			return false;
		}
		const bool expect_string = (type_oid == TEXTOID || type_oid == VARCHAROID || type_oid == BPCHAROID);
		if (expect_string)
		{
			lowered = LowerProjectionStringExpr(expr, steps, string_consts, next_slot, child.cols, child.schema, result_slot);
		}
		if (!lowered)
			lowered = LowerOptimizerExpr(expr, steps, next_slot, child.cols, child.schema, nullptr, result_scale, result_slot, false, &string_consts);
		if (!lowered)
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
					for (size_t j = 0; j < child.cols.size(); ++j)
						elog(LOG,
							 "pg_yaap: optimizer projection child_col[%zu]=(%u,%d)",
							 j,
							 child.cols[j].varno,
							 child.cols[j].attno);
				}
				if (expr->type == ExpressionType::BOUND_FUNCTION)
					elog(LOG, "pg_yaap: optimizer projection rejected: expr lowering failed fn=%s children=%zu",
						 static_cast<const BoundFunctionExpression *>(expr)->function_name.c_str(),
						 static_cast<const BoundFunctionExpression *>(expr)->children.size());
				else if (expr->type == ExpressionType::BOUND_AGGREGATE)
					elog(LOG, "pg_yaap: optimizer projection rejected: expr lowering failed agg=%s",
						 static_cast<const BoundAggregateExpression *>(expr)->function_name.c_str());
				else
					elog(LOG, "pg_yaap: optimizer projection rejected: expr lowering failed type=%d",
						 static_cast<int>(expr->type));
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
			mapped.chunk_slot = result_slot;
		}
		else if (!MapProjectedExprSchema(type_oid, typmod, result_scale, result_slot, mapped))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer projection rejected: schema mapping failed type=%u slot=%u scale=%d",
					 type_oid, result_slot, result_scale);
			return false;
		}
		out_schema.push_back(mapped);
		expr_descs.push_back(ProjectExprDesc{
			first_step_idx,
			static_cast<uint16_t>(steps.size() - first_step_idx),
			result_slot,
			result_scale,
			0});
	}

	for (const ColumnRef &ref : hidden_passthrough)
	{
		const ColumnSchema *col = nullptr;
		const yaap::PhysicalOperator::OutputColumn *output = nullptr;
		if (!LookupProjectionPassthroughColumn(ref, child.outputs, child.cols, child.schema, col, output) ||
			col == nullptr)
			return false;
		out_schema.push_back(*col);
		expr_descs.push_back(ProjectExprDesc{
			static_cast<uint16_t>(steps.size()),
			0,
			col->chunk_slot,
			0,
			0});
	}

	dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(child.schema, state->runtime_dsa);
	dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(out_schema, state->runtime_dsa);
	dsa_pointer expr_descs_dp = BuildFilterArray(state->runtime_dsa, expr_descs.data(), sizeof(ProjectExprDesc), expr_descs.size());
	dsa_pointer steps_dp = BuildFilterArray(state->runtime_dsa, steps.data(), sizeof(ProjectStep), steps.size());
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

	PgVector<ProjectExprDesc> expr_descs_vec;
	expr_descs_vec.assign(expr_descs.begin(), expr_descs.end());
	PgVector<ProjectStep> steps_vec;
	steps_vec.assign(steps.begin(), steps.end());
	PgVector<char> string_consts_vec;
	string_consts_vec.assign(string_consts.begin(), string_consts.end());
	dsa_pointer string_consts_dp = string_consts.empty() ? InvalidDsaPointer
		: BuildFilterArray(state->runtime_dsa, string_consts.data(), sizeof(char), string_consts.size());

	auto project_op = std::make_unique<PipelineProjection>(
		input_schema_dp,
		output_schema_dp,
		std::move(expr_descs_vec),
		std::move(steps_vec),
		expr_descs_dp,
		steps_dp,
		nullptr,
		std::move(string_consts_vec),
		string_consts_dp);
	project_op->AddChild(std::move(child.op));

	out.op = std::move(project_op);
	out.schema = std::move(out_schema);
	std::vector<ColumnRef> raw_output_cols;
	raw_output_cols.reserve(selected_select_indices.size() + hidden_passthrough.size());
	for (size_t idx : selected_select_indices)
		raw_output_cols.push_back(ColumnRef{
			projection_varno,
			static_cast<AttrNumber>(idx + 1)});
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
				 "pg_yaap: projection out_col[%zu]=(%u,%d)",
				 i,
				 out.cols[i].varno,
				 out.cols[i].attno);
	}
	out.final_sort_keys = std::move(remapped_sort_keys);
	out.limit_count = child.limit_count;
	out.limit_offset = child.limit_offset;
	out.estimated_groups = child.estimated_groups;
	return true;
}

bool
TranslateTableScanNode(const PhysicalTableScan &scan,
					   PgYaapQueryState *state,
					   const std::vector<ColumnRef> *required_output_cols,
					   OptimizerNodeTranslation &out)
{
	if (state == nullptr || state->runtime_dsa == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: missing state/runtime_dsa");
		return false;
	}

	std::vector<ColumnRef> all_cols;
	if (!BuildProjectedTableColumnRefs(scan.relid,
									   static_cast<Index>(scan.table_index.index + 1),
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
		const Index scan_varno = static_cast<Index>(scan.table_index.index + 1);
		for (const ColumnRef &ref : *required_output_cols)
		{
			if (ref.varno == scan_varno)
				AppendUniqueColumnRef(ref, all_cols);
		}
	}

	std::vector<ColumnSchema> ordered_cols;
	if (!BuildOrderedSeqScanColumns(scan.relid, all_cols, static_cast<Index>(scan.table_index.index + 1), ordered_cols))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: BuildOrderedSeqScanColumns failed relid=%u", scan.relid);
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
		const Index scan_varno = static_cast<Index>(scan.table_index.index + 1);
		for (const ColumnRef &required : *required_output_cols)
		{
			if (required.varno != scan_varno)
				continue;
			for (size_t i = 0; i < all_cols.size() && i < ordered_cols.size(); ++i)
			{
				if (!SameColumnRef(required, all_cols[i]))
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
	std::vector<FilterExprDesc> filter_exprs;
	std::vector<FilterStep> filter_steps;
	std::vector<char> filter_string_consts;
	std::vector<Expression *> deferred_scan_filters;
	if (!LowerScanFilters(filters, &scan.outputs, all_cols, ordered_cols, filter_inputs, filter_exprs, filter_steps, filter_string_consts))
	{
		filter_inputs.clear();
		filter_exprs.clear();
		filter_steps.clear();
		filter_string_consts.clear();
		deferred_scan_filters = filters;
		/* Ensure all columns referenced by deferred filters are emitted by the scan. */
		std::vector<ColumnRef> filter_refs;
		for (Expression *filter_expr : deferred_scan_filters)
			CollectReferencedColumns(filter_expr, filter_refs);
		for (const ColumnRef &fref : filter_refs)
		{
			bool present = false;
			for (const ColumnRef &vc : visible_cols)
				if (SameColumnRef(vc, fref)) { present = true; break; }
			if (present)
				continue;
			for (size_t i = 0; i < all_cols.size() && i < ordered_cols.size(); ++i)
			{
				if (SameColumnRef(all_cols[i], fref))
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
	dsa_pointer filter_exprs_dp = BuildFilterArray(state->runtime_dsa, filter_exprs.data(), sizeof(FilterExprDesc), filter_exprs.size());
	dsa_pointer filter_steps_dp = BuildFilterArray(state->runtime_dsa, filter_steps.data(), sizeof(FilterStep), filter_steps.size());
	dsa_pointer filter_string_consts_dp = BuildCharArray(state->runtime_dsa, filter_string_consts);
	if (!DsaPointerIsValid(output_schema_dp))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: output schema publish failed");
		return false;
	}

	out.op = std::make_unique<PipelineSeqScan>(
		scan.relid,
		InvalidDsaPointer,
		output_schema_dp,
		filter_inputs_dp,
		filter_exprs_dp,
		filter_steps_dp,
		filter_string_consts_dp,
		static_cast<uint16_t>(filter_inputs.size()),
		static_cast<uint16_t>(filter_exprs.size()),
		static_cast<uint16_t>(filter_steps.size()),
		static_cast<uint16_t>(std::min<size_t>(pg_yaap::pipeline::FILTER_MAX_BOOL_REGS, filter_exprs.size() ? filter_steps.back().out_bool_reg + 1 : 0)),
		static_cast<uint32_t>(filter_string_consts.size()),
		InvalidDsaPointer);
	out.cols = std::move(visible_cols);
	out.schema = std::move(visible_schema);
	out.outputs.clear();
	out.outputs.reserve(out.cols.size());
	const Index scan_varno = static_cast<Index>(scan.table_index.index + 1);
	for (const ColumnRef &ref : out.cols)
	{
		bool matched = false;
		for (const auto &output : scan.outputs)
		{
			if (SameColumnRef(ref, BindingToColumnRef(output.binding)))
			{
				out.outputs.push_back(output);
				matched = true;
				break;
			}
		}
		if (matched)
			continue;
		if (ref.varno != scan_varno || ref.attno <= 0)
			continue;
		const char *attname = get_attname(scan.relid, ref.attno, true);
		const size_t column_idx = static_cast<size_t>(ref.attno - 1);
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			yaap::ColumnBinding{scan.table_index, yaap::ProjectionIndex{static_cast<size_t>(ref.attno - 1)}},
			scan.table_name,
			attname != nullptr ? std::string(attname) : ("col" + std::to_string(ref.attno)),
			column_idx < scan.column_types.size() ? scan.column_types[column_idx].type_oid : 0,
			column_idx < scan.column_types.size() ? scan.column_types[column_idx].typmod : -1});
	}
	out.final_sort_keys.clear();
	out.limit_count = 0;
	out.estimated_groups = 0;
	if (!deferred_scan_filters.empty())
	{
		if (!ApplyProjectionBackedFilters(std::move(out), deferred_scan_filters, state, out))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer scan rejected: projection-backed filter lowering failed n_filters=%zu", deferred_scan_filters.size());
			return false;
		}
	}
	return true;
}

bool
TranslateHashAggregateNode(const PhysicalHashAggregate &agg,
						   QueryDesc *queryDesc,
						   PgYaapQueryState *state,
						   OptimizerNodeTranslation &out)
{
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
	if (!TranslateOptimizerNode(*agg.children[0], queryDesc, state, child_required_ptr, child) || child.op == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: child translation failed");
		return false;
	}
	AggBuildState agg_state;
	TupleDataLayoutInit(&agg_state.hash_layout);
	uint8_t next_slot = NextFreeSlot(child.schema);
	for (Expression *expr : agg.expressions)
	{
		const auto *bound_agg = dynamic_cast<const BoundAggregateExpression *>(expr);
		if (bound_agg == nullptr)
			return false;
		AggFuncDesc desc{};
		TdcAggKind kind{};
		int16_t numeric_scale = 0;
		Oid agg_out_type_oid = InvalidOid;
		bool agg_input_is_string = false;
		if (!ClassifyOptimizerAggregate(bound_agg,
										&child.outputs,
										child.cols,
										child.schema,
										agg_state.project_steps,
										agg_state.project_exprs,
										agg_state.project_string_consts,
										agg_state.materialized_exprs,
										next_slot,
										desc,
										kind,
										numeric_scale,
										agg_out_type_oid,
										agg_input_is_string))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: aggregate classify failed fn=%s",
					 bound_agg != nullptr ? bound_agg->function_name.c_str() : "<null>");
			return false;
		}
		agg_state.agg_funcs.push_back(desc);
		agg_state.agg_kinds.push_back(kind);
		agg_state.agg_numeric_scales.push_back(numeric_scale);
		agg_state.agg_out_type_oids.push_back(agg_out_type_oid);
		agg_state.agg_input_is_string.push_back(agg_input_is_string ? 1 : 0);
	}
	size_t distinct_agg_count = 0;
	for (TdcAggKind kind : agg_state.agg_kinds)
	{
		if (kind == TdcAggKind::COUNT_DISTINCT_NONNULL)
			++distinct_agg_count;
	}
	if (distinct_agg_count > pg_yaap::pipeline::kHashAggMaxDistinctAggs)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: too many COUNT(DISTINCT) aggregates (%zu > %u)",
				 distinct_agg_count, static_cast<unsigned>(pg_yaap::pipeline::kHashAggMaxDistinctAggs));
		return false;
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

		Oid type_oid = InvalidOid;
		int32 typmod = -1;
		int8_t result_scale = 0;
		if (!InferProjectionExprSchema(group_expr, child.cols, child.schema, type_oid, typmod, result_scale))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: non-column group expr schema infer failed type=%d",
					 group_expr != nullptr ? static_cast<int>(group_expr->type) : -1);
			return false;
		}
		const uint16_t first_step_idx = static_cast<uint16_t>(agg_state.project_steps.size());
		uint8_t result_slot = 0;
		bool lowered = false;
		const bool expect_string = (type_oid == TEXTOID || type_oid == VARCHAROID || type_oid == BPCHAROID);
		if (expect_string)
		{
			lowered = LowerProjectionStringExpr(
				group_expr,
				agg_state.project_steps,
				agg_state.project_string_consts,
				next_slot,
				child.cols,
				child.schema,
				result_slot);
		}
		if (!lowered)
		{
			lowered = LowerOptimizerExpr(
				group_expr,
				agg_state.project_steps,
				next_slot,
				child.cols,
				child.schema,
				&agg_state.materialized_exprs,
				result_scale,
				result_slot,
				true,
				&agg_state.project_string_consts);
		}
		if (!lowered)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: non-column group expr lowering failed type=%d",
					 group_expr != nullptr ? static_cast<int>(group_expr->type) : -1);
			return false;
		}
		if (agg_state.project_steps.size() > first_step_idx)
		{
			agg_state.project_exprs.push_back(ProjectExprDesc{
				first_step_idx,
				static_cast<uint16_t>(agg_state.project_steps.size() - first_step_idx),
				result_slot,
				result_scale,
				0});
		}
		ColumnSchema mapped{};
		if (!MapProjectedExprSchema(type_oid, typmod, result_scale, result_slot, mapped))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: non-column group expr schema map failed oid=%u", type_oid);
			return false;
		}
		const ColumnRef synth_ref{UINT32_MAX - 1u, static_cast<AttrNumber>(group_idx + 1)};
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
							  agg_state.hash_layout))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: BuildHashGroupLayout failed groups=%zu aggs=%zu",
				 group_cols.size(), agg_state.agg_funcs.size());
		return false;
	}
	for (size_t i = 0; i < agg_state.agg_input_is_string.size() && i < agg_state.hash_layout.aggregate_count; ++i)
		agg_state.hash_layout.aggregates[i].input_is_string = agg_state.agg_input_is_string[i];
	(void) pg_yaap::pipeline::translator_detail::TryBuildPerfectHashSpec(group_cols, effective_cols, effective_schema, agg_state.perfect_hash_capacity);

	std::unique_ptr<PipelineOperator> agg_child = std::move(child.op);
	if (!agg_state.project_exprs.empty())
	{
		PgVector<ProjectExprDesc> expr_descs_vec;
		expr_descs_vec.assign(agg_state.project_exprs.begin(), agg_state.project_exprs.end());
		PgVector<ProjectStep> steps_vec;
		steps_vec.assign(agg_state.project_steps.begin(), agg_state.project_steps.end());
		PgVector<char> string_consts_vec;
		string_consts_vec.assign(agg_state.project_string_consts.begin(), agg_state.project_string_consts.end());
		dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(child.schema, state->runtime_dsa);
		dsa_pointer string_consts_dp = agg_state.project_string_consts.empty() ? InvalidDsaPointer
			: BuildFilterArray(state->runtime_dsa, agg_state.project_string_consts.data(), sizeof(char), agg_state.project_string_consts.size());
		auto project_op = std::make_unique<PipelineProjection>(
			input_schema_dp,
			InvalidDsaPointer,
			std::move(expr_descs_vec),
			std::move(steps_vec),
			InvalidDsaPointer,
			InvalidDsaPointer,
			nullptr,
			std::move(string_consts_vec),
			string_consts_dp);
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
	out.final_sort_keys = std::move(child.final_sort_keys);
	out.limit_count = child.limit_count;
	out.limit_offset = child.limit_offset;
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, agg.estimated_cardinality));
	if (!BuildOptimizerAggOutput(agg, &child.outputs, child.cols, child.schema, agg_state, out.cols, out.schema))
		return false;
	std::vector<ColumnRef> raw_output_cols;
	raw_output_cols.reserve(agg.outputs.size());
	for (const auto &output : agg.outputs)
		raw_output_cols.push_back(BindingToColumnRef(output.binding));
	if (!BuildOrderedOutputBindingsForRefs(out.cols, raw_output_cols, agg.outputs, out.outputs))
		return false;
	return true;
}

bool
TranslateDelimScanNode(const PhysicalDelimScan &scan,
					   QueryDesc *queryDesc,
					   PgYaapQueryState *state,
					   OptimizerNodeTranslation &out)
{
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
		AppendUniqueColumnRef(BindingToColumnRef(binding), required_cols);

	OptimizerNodeTranslation producer_child;
	std::vector<ColumnRef> selected_cols;
	std::vector<ColumnSchema> selected_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> selected_outputs;
	auto try_extract_correlated_outputs =
		[&](const std::vector<ColumnRef> *required_ptr) -> bool
	{
		OptimizerNodeTranslation candidate;

        auto *context=DelimMaterializeContext::current;
        while(context && (context->outer != scan.delim_outer_child || !context->producer)) context=context->previous;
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
					 "pg_yaap: delim producer col[%zu]=(%u,%d) decode=%d",
					 i,
					 producer_child.cols[i].varno,
					 producer_child.cols[i].attno,
					 static_cast<int>(producer_child.schema[i].decode_kind));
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
			static_cast<Index>(scan.table_index.index + 1),
			static_cast<AttrNumber>(i + 1)});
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
				 "pg_yaap: delim scan out_col[%zu]=(%u,%d)",
				 i,
				 out.cols[i].varno,
				 out.cols[i].attno);
		for (size_t i = 0; i < out.outputs.size(); ++i)
			elog(LOG,
				 "pg_yaap: delim scan out_output[%zu] binding=(%zu,%zu) name=%s.%s",
				 i,
				 out.outputs[i].binding.table_index.index,
				 out.outputs[i].binding.column_index.index,
				 out.outputs[i].table_name.c_str(),
				 out.outputs[i].column_name.c_str());
	}
	out.final_sort_keys.clear();
	out.limit_count = 0;
	out.estimated_groups = 0;
	return true;
}

bool
TranslateMaterializedCteNode(const PhysicalMaterializedCTE &cte,
							 QueryDesc *queryDesc,
							 PgYaapQueryState *state,
							 const std::vector<ColumnRef> *required_output_cols,
							 OptimizerNodeTranslation &out)
{
	if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr ||
		state == nullptr || state->runtime_dsa == nullptr || cte.output_bindings.empty())
		return false;

	std::vector<ColumnRef> producer_required;
	producer_required.reserve(cte.output_bindings.size());
	for (const auto &binding : cte.output_bindings)
		AppendUniqueColumnRef(BindingToColumnRef(binding), producer_required);

	OptimizerNodeTranslation producer_out;
	if (!TranslateOptimizerNode(*cte.children[0], queryDesc, state,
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

	CteMaterializeContext cte_ctx(
		cte.table_index.index,
		std::move(cte_output_schema),
		producer_out.estimated_groups,
		std::move(spool));

	if (!TranslateOptimizerNode(*cte.children[1], queryDesc, state, required_output_cols, out) || !out.op)
		return false;

	return true;
}

bool
TranslateCteScanNode(const PhysicalCTEScan &scan,
					 PgYaapQueryState *state,
					 OptimizerNodeTranslation &out)
{
	if (state == nullptr || state->runtime_dsa == nullptr)
		return false;

	auto *context = CteMaterializeContext::current;
	while (context != nullptr && context->cte_index != scan.cte_index.index)
		context = context->previous;
	if (context == nullptr || context->producer_raw == nullptr)
		elog(ERROR, "pg_yaap: CTE_SCAN '%s' has no materialized producer", scan.cte_name.c_str());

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
		out.cols.push_back(BindingToColumnRef(output.binding));
	out.schema = context->output_schema;
	out.outputs = scan.outputs;
	out.final_sort_keys.clear();
	out.limit_count = 0;
	out.estimated_groups = context->estimated_groups;
	return true;
}

}  // namespace pg_yaap::optimizer_translator_detail
