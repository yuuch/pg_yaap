#include "compiler/compile_join_internal.hpp"

namespace pg_yaap::compiler_detail {

namespace {

pipeline::RangeJoinCmpOp
MapRangeJoinCmpOp(yaap::PhysicalRangeCmpOp op) noexcept
{
	switch (op)
	{
		case yaap::PhysicalRangeCmpOp::LT: return pipeline::RangeJoinCmpOp::LT;
		case yaap::PhysicalRangeCmpOp::LE: return pipeline::RangeJoinCmpOp::LE;
		case yaap::PhysicalRangeCmpOp::GT: return pipeline::RangeJoinCmpOp::GT;
		case yaap::PhysicalRangeCmpOp::GE: return pipeline::RangeJoinCmpOp::GE;
	}
	return pipeline::RangeJoinCmpOp::LT;
}

}  // namespace

bool
CompileRangeJoinNode(const PhysicalRangeJoin &join,
                     LoweringContext &lctx,
                     CompiledStream &out)
{
	if (join.children.size() != 2 || join.children[0] == nullptr ||
	    join.children[1] == nullptr || lctx.builder == nullptr ||
	    join.range_preds.empty() || join.range_preds.size() > 2)
		return false;

	const bool swap_sides = join.build_left;
	uint32_t left_first_pid = 0;
	uint32_t left_end_pid = 0;
	uint32_t right_first_pid = 0;
	uint32_t right_end_pid = 0;
	bool has_delim_correlation = false;

	CompiledStream left_child;
	CompiledStream right_child;
	{
		const bool parent_streaming_limit = lctx.under_streaming_limit;
		left_first_pid = lctx.builder->NumPipelines();
		{
			ScopedBoolOverride left_limit_guard(
				lctx.under_streaming_limit,
				swap_sides ? false : parent_streaming_limit);
			if (!CompileOptimizerNode(*join.children[0], lctx, left_child) || !left_child.valid())
				return false;
		}
		left_end_pid = lctx.builder->NumPipelines();

		const bool need_delim_spool = join.delim_join && join.delim_index.has_value() &&
			HasDelimScanForDelimIndex(join.children[1].get(), *join.delim_index);
		uint32_t delim_producer_pid = kInvalidDraftPipeline;
		yaap::core::RelOffset delim_layout_off{};
		pipeline::SharedChannelId delim_channel_id = pipeline::kInvalidRuntimeId;
		if (need_delim_spool)
		{
			TupleDataLayoutSpec layout{};
			if (!BuildHashGroupLayout(left_child.cols, left_child.cols, left_child.schema, {}, {}, {}, layout))
				return false;
			pipeline::TupleDataLayoutEnableValidity(&layout);
			delim_layout_off = PackTupleDataLayout(lctx.builder->arena(), layout);
			if (delim_layout_off.empty())
				return false;
			delim_producer_pid = left_child.pipeline_id;
			const pipeline::OperatorId mat_sink_op_id = lctx.builder->AllocOperatorId();
			delim_channel_id = lctx.builder->AllocChannel(
				mat_sink_op_id, pipeline::SharedPayloadKind::MATERIALIZE);
			pipeline::OpDescriptor mat_sink{};
			mat_sink.kind = pipeline::OpKind::MATERIALIZE;
			mat_sink.operator_id = mat_sink_op_id;
			mat_sink.shared_channel_id = delim_channel_id;
			mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
			mat_sink.body.materialize.layout = delim_layout_off;
			lctx.builder->SetSinkPrebuilt(delim_producer_pid, mat_sink);

			pipeline::OpDescriptor mat_src{};
			mat_src.kind = pipeline::OpKind::MATERIALIZE;
			mat_src.operator_id = lctx.builder->AllocOperatorId();
			mat_src.shared_channel_id = delim_channel_id;
			mat_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
			mat_src.body.materialize.layout = delim_layout_off;
			left_child.pipeline_id = lctx.builder->EmitSourcePrebuilt(mat_src);
			lctx.builder->AddDependency(left_child.pipeline_id, delim_producer_pid);
		}
		has_delim_correlation = need_delim_spool || join.delim_join;
		const uint32_t delim_est_rows = static_cast<uint32_t>(std::min<size_t>(
			join.children[0] ? join.children[0]->estimated_cardinality : 0u,
			static_cast<size_t>(UINT32_MAX)));
		ScopedDelimScope delim_scope(
			lctx, need_delim_spool ? join.delim_index : std::nullopt,
			&left_child, delim_producer_pid, delim_layout_off, delim_channel_id,
			delim_est_rows);
		right_first_pid = lctx.builder->NumPipelines();
		{
			ScopedBoolOverride right_limit_guard(
				lctx.under_streaming_limit,
				swap_sides ? parent_streaming_limit : false);
			if (!CompileOptimizerNode(*join.children[1], lctx, right_child) || !right_child.valid())
				return false;
		}
		right_end_pid = lctx.builder->NumPipelines();
		if (need_delim_spool)
		{
			lctx.builder->AddGateChannel(left_child.pipeline_id, delim_channel_id);
			for (uint32_t rpid = right_first_pid; rpid < right_end_pid; ++rpid)
			{
				if (rpid == delim_producer_pid ||
				    lctx.builder->DependsOnMeta(delim_producer_pid, rpid))
					continue;
				lctx.builder->AddDependency(rpid, delim_producer_pid);
				lctx.builder->AddGateChannel(rpid, delim_channel_id);
			}
		}
	}

	const auto &probe_cols = swap_sides ? right_child.cols : left_child.cols;
	const auto &probe_schema = swap_sides ? right_child.schema : left_child.schema;
	const auto &probe_outputs = swap_sides ? right_child.outputs : left_child.outputs;
	const auto &build_cols = swap_sides ? left_child.cols : right_child.cols;
	const auto &build_schema = swap_sides ? left_child.schema : right_child.schema;
	const auto &build_outputs = swap_sides ? left_child.outputs : right_child.outputs;
	const PhysicalOperator *probe_source_op = swap_sides ? join.children[1].get() : join.children[0].get();
	const PhysicalOperator *build_source_op = swap_sides ? join.children[0].get() : join.children[1].get();

	std::vector<ColumnRef> raw_output_cols = probe_cols;
	raw_output_cols.insert(raw_output_cols.end(), build_cols.begin(), build_cols.end());
	std::vector<yaap::PhysicalOperator::OutputColumn> raw_output_bindings = probe_outputs;
	raw_output_bindings.insert(raw_output_bindings.end(), build_outputs.begin(), build_outputs.end());

	std::vector<ColumnRef> requested_output_cols;
	for (const auto &oc : join.outputs)
	{
		for (const ColumnRef &cand : raw_output_cols)
		{
			if (oc.binding == cand)
			{
				AppendUniqueColumnRef(cand, requested_output_cols);
				break;
			}
		}
	}
	if (requested_output_cols.empty())
		requested_output_cols = raw_output_cols;

	std::vector<HashJoinOutputColumnDesc> output_mappings;
	std::vector<ColumnSchema> output_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> output_bindings;
	if (!BuildHashJoinOutputMappings(
			requested_output_cols, probe_cols, probe_schema,
			build_cols, build_schema, output_mappings, output_schema, false, nullptr) ||
	    output_mappings.empty() ||
	    !BuildOrderedOutputBindingsForRefs(
			requested_output_cols, raw_output_cols, raw_output_bindings, output_bindings))
		return false;

	std::vector<HashJoinFilterInputDesc> filter_inputs;
	yaap::core::ExprProgram filter_program;
	std::vector<Expression *> deferred_post_join_filters;
	if (!join.residual_filters.empty() &&
	    !TryBuildJoinFilterProgram(
			join.residual_filters,
			probe_outputs, probe_cols, probe_schema,
			build_outputs, build_cols, build_schema,
			lctx.runtime_resolver,
			lctx.runtime_param_binder,
			lctx.expr_cache,
			filter_inputs, filter_program))
	{
		filter_inputs.clear();
		filter_program = yaap::core::ExprProgram{};
		deferred_post_join_filters = join.residual_filters;
		std::vector<ColumnRef> res_refs;
		for (Expression *res_expr : deferred_post_join_filters)
			CollectReferencedColumns(res_expr, res_refs);
		bool added_col = false;
		for (const ColumnRef &rref : res_refs)
		{
			bool present = false;
			for (const ColumnRef &req : requested_output_cols)
				if (req == rref) { present = true; break; }
			if (present)
				continue;
			for (const ColumnRef &raw : raw_output_cols)
			{
				if (raw == rref)
				{
					requested_output_cols.push_back(raw);
					added_col = true;
					break;
				}
			}
		}
		if (added_col)
		{
			output_mappings.clear();
			output_schema.clear();
			output_bindings.clear();
			if (!BuildHashJoinOutputMappings(
					requested_output_cols, probe_cols, probe_schema,
					build_cols, build_schema, output_mappings, output_schema, false, nullptr) ||
			    !BuildOrderedOutputBindingsForRefs(
					requested_output_cols, raw_output_cols, raw_output_bindings, output_bindings))
				return false;
		}
	}

	std::vector<ColumnRef> build_payload_refs;
	for (const ColumnRef &candidate : build_cols)
	{
		for (const ColumnRef &requested_ref : requested_output_cols)
		{
			if (candidate == requested_ref)
			{
				build_payload_refs.push_back(candidate);
				break;
			}
		}
	}
	if (!AddRightFilterPayloadRefs(filter_inputs, build_cols, build_schema, build_payload_refs))
		return false;

	pipeline::RangeJoinPredDesc rj_preds[2]{};
	for (size_t k = 0; k < join.range_preds.size(); ++k)
	{
		const auto *probe_bref = dynamic_cast<const BoundColumnRefExpression *>(join.range_preds[k].probe_expr);
		const auto *build_bref = dynamic_cast<const BoundColumnRefExpression *>(join.range_preds[k].build_expr);
		if (probe_bref == nullptr || build_bref == nullptr)
			return false;
		ColumnRef probe_ref{};
		ColumnRef build_ref{};
		const ColumnSchema *probe_col = nullptr;
		const ColumnSchema *build_col = nullptr;
		if ((!LookupNamedExprInputColumn(probe_bref, &probe_outputs, probe_cols, probe_schema, probe_ref, probe_col) || probe_col == nullptr) &&
		    (!LookupBindingColumn(probe_bref->binding, probe_cols, probe_schema, probe_ref, probe_col) || probe_col == nullptr))
			return false;
		if ((!LookupNamedExprInputColumn(build_bref, &build_outputs, build_cols, build_schema, build_ref, build_col) || build_col == nullptr) &&
		    (!LookupBindingColumn(build_bref->binding, build_cols, build_schema, build_ref, build_col) || build_col == nullptr))
			return false;

		AppendUniqueColumnRef(build_ref, build_payload_refs);
		uint16_t build_col_idx = UINT16_MAX;
		for (size_t i = 0; i < build_payload_refs.size(); ++i)
		{
			if (build_payload_refs[i] == build_ref)
			{
				build_col_idx = static_cast<uint16_t>(i);
				break;
			}
		}
		if (build_col_idx == UINT16_MAX)
			return false;

		rj_preds[k].probe_chunk_slot = probe_col->chunk_slot;
		rj_preds[k].build_col_idx = build_col_idx;
		rj_preds[k].cmp_op = MapRangeJoinCmpOp(join.range_preds[k].cmp_op);
		rj_preds[k].collation_oid = join.range_preds[k].collation_tag;
	}

	std::vector<ColumnSchema> build_payload_schema_storage;
	TupleDataLayoutSpec build_payload_layout;
	if (!BuildOrderedSchemaForRefs(build_payload_refs, build_cols, build_schema, build_payload_schema_storage) ||
	    !BuildColumnOnlyLayout(build_payload_schema_storage, build_payload_layout))
		return false;

	auto &arena = lctx.builder->arena();
	const yaap::core::RelOffset right_payload_layout_off = PackTupleDataLayout(arena, build_payload_layout);
	const auto output_columns_slice = arena.AppendSlice(output_mappings.data(), output_mappings.size());
	const auto filter_inputs_slice = arena.AppendSlice(filter_inputs.data(), filter_inputs.size());
	if (right_payload_layout_off.empty() || output_columns_slice.empty())
		return false;

	const uint32_t probe_pid = swap_sides ? right_child.pipeline_id : left_child.pipeline_id;
	const uint32_t build_pid = swap_sides ? left_child.pipeline_id : right_child.pipeline_id;
	const size_t build_rows = swap_sides
		? join.children[0]->estimated_cardinality
		: join.children[1]->estimated_cardinality;

	const pipeline::OperatorId rj_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId rj_ch_id = lctx.builder->AllocChannel(rj_op_id);

	pipeline::OpDescriptor rj_desc{};
	rj_desc.kind = pipeline::OpKind::RANGE_JOIN;
	rj_desc.operator_id = rj_op_id;
	rj_desc.shared_channel_id = rj_ch_id;
	rj_desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
	rj_desc.body.range_join.right_payload_layout = right_payload_layout_off;
	rj_desc.body.range_join.output_columns = output_columns_slice;
	rj_desc.body.range_join.output_column_count = static_cast<uint16_t>(output_mappings.size());
	rj_desc.body.range_join.filter_inputs = filter_inputs_slice;
	rj_desc.body.range_join.n_filter_inputs = static_cast<uint16_t>(filter_inputs.size());
	rj_desc.body.range_join.filter_program = arena.PackExprProgram(filter_program);
	rj_desc.body.range_join.preds[0] = rj_preds[0];
	rj_desc.body.range_join.preds[1] = rj_preds[1];
	rj_desc.body.range_join.n_preds = static_cast<uint8_t>(join.range_preds.size());
	rj_desc.body.range_join.max_rows = EstimateHashJoinBuildRows(build_rows);

	lctx.builder->SetSinkPrebuilt(build_pid, rj_desc);
	lctx.builder->AddDependency(probe_pid, build_pid);

	const bool rj_build_is_gate =
		build_source_op != nullptr && IsPhysicalDummyRootedGate(*build_source_op);
	const bool rj_probe_non_throwing =
		probe_source_op != nullptr && IsPhysicalSubtreeNonThrowing(*probe_source_op);
	const bool gate_probe_on_empty_build = !has_delim_correlation &&
		probe_source_op != nullptr &&
		(swap_sides || rj_build_is_gate || rj_probe_non_throwing);
	const bool gate_probe_subpipelines = gate_probe_on_empty_build &&
		(!rj_probe_non_throwing ||
		 (build_source_op != nullptr &&
		  (build_source_op->estimated_cardinality <= 1 ||
		   rj_build_is_gate ||
		   HasPhysicalCrossProduct(*probe_source_op))));

	if (gate_probe_on_empty_build)
	{
		for (uint32_t mpid : lctx.builder->MetaPipelineMembers(probe_pid))
		{
			if (mpid != build_pid)
				lctx.builder->AddGateChannel(mpid, rj_ch_id);
		}
		if (gate_probe_subpipelines)
		{
			const uint32_t probe_first_pid = swap_sides ? right_first_pid : left_first_pid;
			const uint32_t probe_end_pid = swap_sides ? right_end_pid : left_end_pid;
			for (uint32_t gpid = probe_first_pid; gpid < probe_end_pid; ++gpid)
			{
				if (gpid == build_pid || lctx.builder->DependsOnMeta(build_pid, gpid))
					continue;
				lctx.builder->AddDependency(gpid, build_pid);
				lctx.builder->AddGateChannel(gpid, rj_ch_id);
			}
		}
	}
	lctx.builder->AppendMidOpPrebuilt(probe_pid, rj_desc);

	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		pg_yaap::host_ops::TraceLogf("pg_yaap: compiled RANGE_JOIN (%s) n_preds=%zu residuals=%zu build_cols=%zu",
			 join.range_preds.size() == 2 ? "IEJoin" : "PMJ",
			 join.range_preds.size(),
			 join.residual_filters.size(),
			 build_payload_refs.size());

	out.pipeline_id = probe_pid;
	out.cols = std::move(requested_output_cols);
	out.schema = std::move(output_schema);
	out.outputs = std::move(output_bindings);
	out.estimated_groups = 0;
	if (!deferred_post_join_filters.empty())
	{
		if (!ApplyCompiledFilters(std::move(out), deferred_post_join_filters, lctx, out))
			return false;
	}
	return true;
}

}  // namespace pg_yaap::compiler_detail
