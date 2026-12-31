#include "compiler/pipeline_compiler_internal.hpp"

namespace pg_yaap::compiler_detail {

bool
CompileDelimScanNode(const PhysicalDelimScan &scan,
					 LoweringContext &lctx,
					 CompiledStream &out)
{
	if (lctx.builder == nullptr || !scan.delim_index.has_value())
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

	const DelimScopeEntry *matched_ctx = nullptr;
	CompiledStream producer_child;
	std::vector<ColumnRef> selected_cols;
	std::vector<ColumnSchema> selected_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> selected_outputs;
	auto try_extract_correlated_outputs =
		[&](const std::vector<ColumnRef> *required_ptr) -> bool
	{
		auto *context = lctx.delim_head;
		while (context != nullptr && (!context->delim_index.has_value() ||
									  *context->delim_index != *scan.delim_index ||
									  context->producer_pipeline_id == kInvalidDraftPipeline))
			context = context->previous;
		if (context == nullptr)
			throw yaap::InternalPlanInvariantException(
				"DELIM_SCAN has no materialized outer input");
		CompiledStream candidate;
		candidate.cols = context->stream->cols;
		candidate.schema = context->stream->schema;
		candidate.outputs = context->stream->outputs;
		candidate.estimated_groups = context->stream->estimated_groups;
		if (candidate.cols.empty() || candidate.cols.size() != candidate.schema.size())
			return false;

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
		matched_ctx = context;
		producer_child = std::move(candidate);
		selected_cols = std::move(candidate_cols);
		selected_schema = std::move(candidate_schema);
		selected_outputs = std::move(candidate_outputs);
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		{
			pg_yaap::host_ops::TraceLogf("pg_yaap: delim producer selected via required=%d candidate_cols=%zu candidate_outputs=%zu",
				 required_ptr != nullptr ? 1 : 0,
				 producer_child.cols.size(),
				 producer_child.outputs.size());
			for (size_t i = 0; i < producer_child.cols.size(); ++i)
				pg_yaap::host_ops::TraceLogf("pg_yaap: delim producer col[%zu]=(%zu,%zu) phys=%d",
					 i,
					 producer_child.cols[i].table_index.index,
					 producer_child.cols[i].column_index.index,
					 static_cast<int>(producer_child.schema[i].storage_phys));
			for (size_t i = 0; i < producer_child.outputs.size(); ++i)
				pg_yaap::host_ops::TraceLogf("pg_yaap: delim producer output[%zu] binding=(%zu,%zu) name=%s.%s",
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

	TupleDataLayoutSpec group_layout{};
	if (!BuildHashGroupLayout(selected_cols,
			producer_child.cols,
			producer_child.schema,
			{},
			{},
			{},
			group_layout))
		return false;

	const yaap::core::RelOffset layout_off = PackTupleDataLayout(lctx.builder->arena(), group_layout);
	if (layout_off.empty())
		return false;

	for (const ColumnRef &ref : selected_cols)
	{
		const ColumnSchema *selected_col = nullptr;
		if (!LookupRawColumn(ref, producer_child.cols, producer_child.schema, selected_col) || selected_col == nullptr)
			return false;
	}

	pipeline::OpDescriptor mat_src{};
	mat_src.kind = pipeline::OpKind::MATERIALIZE;
	mat_src.operator_id = lctx.builder->AllocOperatorId();
	mat_src.shared_channel_id = matched_ctx->channel_id;
	mat_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_src.body.materialize.layout = matched_ctx->layout_off;
	const uint32_t read_pid = lctx.builder->EmitSourcePrebuilt(mat_src);
	lctx.builder->AddDependency(read_pid, matched_ctx->producer_pipeline_id);

	pipeline::OpDescriptor agg_sink{};
	agg_sink.kind = pipeline::OpKind::HASH_AGGREGATE;
	agg_sink.body.hash_agg.layout = layout_off;
	const uint32_t scan_est_groups = static_cast<uint32_t>(
		std::min<size_t>(scan.estimated_cardinality, static_cast<size_t>(UINT32_MAX)));
	const uint32_t delim_max_groups = std::max({
		1024u,
		static_cast<uint32_t>(producer_child.estimated_groups),
		scan_est_groups,
		matched_ctx->producer_estimated_rows});
	agg_sink.body.hash_agg.max_groups = delim_max_groups;
	agg_sink.body.hash_agg.perfect_hash_capacity = 0;
	const pipeline::OperatorId agg_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId agg_ch_id = lctx.builder->AllocChannel(agg_op_id);
	agg_sink.operator_id = agg_op_id;
	agg_sink.shared_channel_id = agg_ch_id;
	agg_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
	lctx.builder->SetSinkPrebuilt(read_pid, agg_sink);

	pipeline::OpDescriptor delim_src{};
	delim_src.kind = pipeline::OpKind::DELIM_SCAN;
	delim_src.operator_id = lctx.builder->AllocOperatorId();
	delim_src.shared_channel_id = agg_ch_id;
	delim_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
	out.pipeline_id = lctx.builder->EmitSourcePrebuilt(delim_src);
	lctx.builder->AddDependency(out.pipeline_id, read_pid);
	out.cols.clear();
	for (size_t i = 0; i < selected_schema.size(); ++i)
	{
		out.cols.push_back(ColumnRef{
			scan.table_index,
			yaap::ProjectionIndex{i}});
	}
	out.schema = std::move(selected_schema);
	out.outputs = std::move(selected_outputs);
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
	{
		pg_yaap::host_ops::TraceLogf("pg_yaap: delim scan table_index=%zu corr=%zu producer_cols=%zu out_cols=%zu out_outputs=%zu",
			 scan.table_index.index,
			 scan.correlated_columns.size(),
			 producer_child.cols.size(),
			 out.cols.size(),
			 out.outputs.size());
		for (size_t i = 0; i < out.cols.size(); ++i)
			pg_yaap::host_ops::TraceLogf("pg_yaap: delim scan out_col[%zu]=(%zu,%zu)",
				 i,
				 out.cols[i].table_index.index,
				 out.cols[i].column_index.index);
		for (size_t i = 0; i < out.outputs.size(); ++i)
			pg_yaap::host_ops::TraceLogf("pg_yaap: delim scan out_output[%zu] binding=(%zu,%zu) name=%s.%s",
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
CompileMaterializedCteNode(const PhysicalMaterializedCTE &cte,
						   LoweringContext &lctx,
						   CompiledStream &out)
{
	if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr ||
		lctx.builder == nullptr || cte.output_bindings.empty())
		return false;

	if (lctx.external_ctes != nullptr &&
		lctx.external_ctes->count(cte.table_index.index) != 0)
	{
		return CompileOptimizerNode(*cte.children[1], lctx, out) &&
			   out.valid();
	}

	CompiledStream producer_out;
	{
		ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
		if (!CompileOptimizerNode(*cte.children[0], lctx, producer_out) ||
			!producer_out.valid())
			return false;
	}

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
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: MATERIALIZED_CTE failed to resolve output binding (%zu,%zu)",
					 binding.table_index.index, binding.column_index.index);
			return false;
		}
		cte_output_schema.push_back(*src_col);
		AppendUniqueColumnRef(src_ref, materialize_cols);
	}

	TupleDataLayoutSpec layout{};
	if (!BuildHashGroupLayout(materialize_cols,
							  producer_out.cols,
							  producer_out.schema,
							  {}, {}, {},
							  layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&layout);
	const yaap::core::RelOffset layout_off = PackTupleDataLayout(lctx.builder->arena(), layout);
	if (layout_off.empty())
		return false;

	const pipeline::OperatorId mat_sink_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId cte_ch_id = lctx.builder->AllocChannel(
		mat_sink_op_id, pipeline::SharedPayloadKind::MATERIALIZE);
	pipeline::OpDescriptor mat_sink{};
	mat_sink.kind = pipeline::OpKind::MATERIALIZE;
	mat_sink.operator_id = mat_sink_op_id;
	mat_sink.shared_channel_id = cte_ch_id;
	mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_sink.body.materialize.layout = layout_off;
	lctx.builder->SetSinkPrebuilt(producer_out.pipeline_id, mat_sink);

	ScopedCteScope cte_ctx(
		lctx,
		cte.table_index.index,
		std::move(cte_output_schema),
		producer_out.estimated_groups,
		producer_out.pipeline_id,
		layout_off,
		cte_ch_id);

	if (!CompileOptimizerNode(*cte.children[1], lctx, out) || !out.valid())
		return false;

	return true;
}

bool
CompileCteScanNode(const PhysicalCTEScan &scan,
				   LoweringContext &lctx,
				   CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;

	auto *context = lctx.cte_head;
	while (context != nullptr && context->cte_index != scan.cte_index.index)
		context = context->previous;
	if (context == nullptr || context->producer_pipeline_id == kInvalidDraftPipeline)
	{
		if (lctx.external_ctes != nullptr)
		{
			auto it = lctx.external_ctes->find(scan.cte_index.index);
			if (it != lctx.external_ctes->end())
			{
				const auto &ext = it->second;
				if (ext.output_schema.size() != scan.outputs.size())
				{
					if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
						pg_yaap::host_ops::TraceLogf("pg_yaap: CTE_SCAN '%s' external schema size mismatch (%zu vs %zu)",
							 scan.cte_name.c_str(), ext.output_schema.size(), scan.outputs.size());
					return false;
				}
				const yaap::core::RelOffset ext_layout_off = PackTupleDataLayout(lctx.builder->arena(), ext.layout);
				if (ext_layout_off.empty())
					return false;
				const pipeline::OperatorId op_id = lctx.builder->AllocOperatorId();
				const pipeline::SharedChannelId ch_id = lctx.builder->AllocChannel(
					op_id,
					pipeline::SharedPayloadKind::EXTERNAL_MATERIALIZE,
					ext.external_key);
				pipeline::OpDescriptor mat_src{};
				mat_src.kind = pipeline::OpKind::MATERIALIZE;
				mat_src.operator_id = op_id;
				mat_src.shared_channel_id = ch_id;
				mat_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
				mat_src.body.materialize.layout = ext_layout_off;
				out.pipeline_id = lctx.builder->EmitSourcePrebuilt(mat_src);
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
		throw yaap::InternalPlanInvariantException(
			"CTE_SCAN '" + scan.cte_name + "' has no materialized producer");
	}

	if (context->output_schema.size() != scan.outputs.size())
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: CTE_SCAN '%s' schema size mismatch (%zu vs %zu)",
				 scan.cte_name.c_str(), context->output_schema.size(), scan.outputs.size());
		return false;
	}

	pipeline::OpDescriptor mat_src{};
	mat_src.kind = pipeline::OpKind::MATERIALIZE;
	mat_src.operator_id = lctx.builder->AllocOperatorId();
	mat_src.shared_channel_id = context->channel_id;
	mat_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_src.body.materialize.layout = context->layout_off;
	out.pipeline_id = lctx.builder->EmitSourcePrebuilt(mat_src);
	lctx.builder->AddDependency(out.pipeline_id, context->producer_pipeline_id);

	out.cols.clear();
	out.cols.reserve(scan.outputs.size());
	for (const auto &output : scan.outputs)
		out.cols.push_back(output.binding);
	out.schema = context->output_schema;
	out.outputs = scan.outputs;
	out.estimated_groups = context->estimated_groups;
	return true;
}

}  // namespace pg_yaap::compiler_detail
