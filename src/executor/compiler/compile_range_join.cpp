#include "compiler/compile_join_internal.hpp"

namespace pg_yaap::compiler_detail {

namespace {

bool
IsRangeJoinSupportedPhys(yaap::core::PhysicalType phys) noexcept
{
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
		case yaap::core::PhysicalType::INT16:
		case yaap::core::PhysicalType::INT32:
		case yaap::core::PhysicalType::UINT32:
		case yaap::core::PhysicalType::INT64:
		case yaap::core::PhysicalType::INT128:
		case yaap::core::PhysicalType::FLOAT32:
		case yaap::core::PhysicalType::FLOAT64:
		case yaap::core::PhysicalType::STRING:
			return true;
		default:
			return false;
	}
}

bool
ParseRangeJoinCmpOp(const std::string &fn, pipeline::RangeJoinCmpOp &out_op) noexcept
{
	if (fn == "<")
	{
		out_op = pipeline::RangeJoinCmpOp::LT;
		return true;
	}
	if (fn == "<=")
	{
		out_op = pipeline::RangeJoinCmpOp::LE;
		return true;
	}
	if (fn == ">")
	{
		out_op = pipeline::RangeJoinCmpOp::GT;
		return true;
	}
	if (fn == ">=")
	{
		out_op = pipeline::RangeJoinCmpOp::GE;
		return true;
	}
	return false;
}

pipeline::RangeJoinCmpOp
FlipRangeJoinCmpOp(pipeline::RangeJoinCmpOp op) noexcept
{
	switch (op)
	{
		case pipeline::RangeJoinCmpOp::LT: return pipeline::RangeJoinCmpOp::GT;
		case pipeline::RangeJoinCmpOp::LE: return pipeline::RangeJoinCmpOp::GE;
		case pipeline::RangeJoinCmpOp::GT: return pipeline::RangeJoinCmpOp::LT;
		case pipeline::RangeJoinCmpOp::GE: return pipeline::RangeJoinCmpOp::LE;
	}
	return op;
}

}  // namespace

bool
TryCompileRangeJoinNode(
	const std::vector<Expression *> &residuals,
	const std::vector<yaap::PhysicalOperator::OutputColumn> &probe_outputs,
	const std::vector<ColumnRef> &probe_cols,
	const std::vector<ColumnSchema> &probe_schema,
	const std::vector<yaap::PhysicalOperator::OutputColumn> &build_outputs,
	const std::vector<ColumnRef> &build_cols,
	const std::vector<ColumnSchema> &build_schema,
	std::vector<ColumnRef> &requested_output_cols,
	const std::vector<HashJoinOutputColumnDesc> &output_mappings,
	std::vector<ColumnSchema> &output_schema,
	std::vector<yaap::PhysicalOperator::OutputColumn> &output_bindings,
	uint32_t probe_pid,
	uint32_t build_pid,
	bool gate_probe_on_empty_build,
	bool gate_probe_subpipelines,
	uint32_t probe_first_pid,
	uint32_t probe_end_pid,
	uint32_t max_rows,
	LoweringContext &lctx,
	CompiledStream &out)
{
	if (residuals.empty() || output_mappings.empty() || lctx.builder == nullptr)
		return false;

	struct ExtractedRangePred {
		uint16_t                 probe_slot = 0;
		ColumnRef                build_ref{};
		pipeline::RangeJoinCmpOp cmp_op = pipeline::RangeJoinCmpOp::LT;
		Oid                      collation_oid = InvalidOid;
	};

	std::vector<ExtractedRangePred> extracted;
	std::vector<Expression *> remaining_residuals;
	extracted.reserve(2);
	remaining_residuals.reserve(residuals.size());

	auto resolve_side = [&](const BoundColumnRefExpression *bref,
							bool &is_probe,
							ColumnRef &out_ref,
							const ColumnSchema *&out_col) -> bool {
		if (bref == nullptr)
			return false;
		if (LookupNamedExprInputColumn(bref, &probe_outputs, probe_cols, probe_schema, out_ref, out_col) && out_col != nullptr)
		{
			is_probe = true;
			return true;
		}
		if (LookupNamedExprInputColumn(bref, &build_outputs, build_cols, build_schema, out_ref, out_col) && out_col != nullptr)
		{
			is_probe = false;
			return true;
		}
		if (LookupBindingColumn(bref->binding, probe_cols, probe_schema, out_ref, out_col) && out_col != nullptr)
		{
			is_probe = true;
			return true;
		}
		if (LookupBindingColumn(bref->binding, build_cols, build_schema, out_ref, out_col) && out_col != nullptr)
		{
			is_probe = false;
			return true;
		}
		return false;
	};

	for (Expression *expr : residuals)
	{
		bool matched = false;
		if (extracted.size() < 2 && expr != nullptr && expr->type == ExpressionType::BOUND_FUNCTION)
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			pipeline::RangeJoinCmpOp cmp_op = pipeline::RangeJoinCmpOp::LT;
			if (fn->children.size() == 2 &&
				fn->children[0] != nullptr && fn->children[1] != nullptr &&
				fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF &&
				fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF &&
				ParseRangeJoinCmpOp(fn->function_name, cmp_op))
			{
				const auto *lhs_ref = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
				const auto *rhs_ref = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
				bool lhs_is_probe = false;
				bool rhs_is_probe = false;
				ColumnRef lhs_col_ref{};
				ColumnRef rhs_col_ref{};
				const ColumnSchema *lhs_col = nullptr;
				const ColumnSchema *rhs_col = nullptr;
				if (resolve_side(lhs_ref, lhs_is_probe, lhs_col_ref, lhs_col) &&
					resolve_side(rhs_ref, rhs_is_probe, rhs_col_ref, rhs_col) &&
					lhs_is_probe != rhs_is_probe)
				{
					const BoundColumnRefExpression *probe_bref = lhs_is_probe ? lhs_ref : rhs_ref;
					const BoundColumnRefExpression *build_bref = lhs_is_probe ? rhs_ref : lhs_ref;
					const ColumnSchema *probe_col = lhs_is_probe ? lhs_col : rhs_col;
					const ColumnSchema *build_col = lhs_is_probe ? rhs_col : lhs_col;
					const ColumnRef build_cref = lhs_is_probe ? rhs_col_ref : lhs_col_ref;
					if (!lhs_is_probe)
						cmp_op = FlipRangeJoinCmpOp(cmp_op);

					bool types_compatible =
						IsRangeJoinSupportedPhys(probe_col->storage_phys) &&
						probe_col->storage_phys == build_col->storage_phys &&
						pg_yaap::pipeline::ColumnSchemaIsDecimal(*probe_col) ==
							pg_yaap::pipeline::ColumnSchemaIsDecimal(*build_col) &&
						pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*probe_col) ==
							pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*build_col) &&
						SchemaLogicalType(*probe_col).id == SchemaLogicalType(*build_col).id;

					if (types_compatible && pg_yaap::pipeline::ColumnSchemaIsDecimal(*probe_col))
					{
						int8_t ps = 0;
						int8_t bs = 0;
						types_compatible = ColumnNumericScale(*probe_col, ps) &&
										   ColumnNumericScale(*build_col, bs) &&
										   ps == bs;
					}

					Oid coll = InvalidOid;
					if (types_compatible)
					{
						const Oid probe_coll = NormalizeSortCollationOid(probe_bref->return_type, probe_col->logical_type);
						const Oid build_coll = NormalizeSortCollationOid(build_bref->return_type, build_col->logical_type);
						if (probe_coll == build_coll)
							coll = probe_coll;
						else
							types_compatible = false;
					}

					if (types_compatible)
					{
						ExtractedRangePred ep{};
						ep.probe_slot = probe_col->chunk_slot;
						ep.build_ref = build_cref;
						ep.cmp_op = cmp_op;
						ep.collation_oid = coll;
						extracted.push_back(ep);
						matched = true;
					}
				}
			}
		}
		if (!matched)
			remaining_residuals.push_back(expr);
	}

	if (extracted.empty())
		return false;

	std::vector<HashJoinFilterInputDesc> filter_inputs;
	yaap::core::ExprProgram filter_program;
	if (!remaining_residuals.empty() &&
		!TryBuildJoinFilterProgram(remaining_residuals,
								   probe_outputs, probe_cols, probe_schema,
								   build_outputs, build_cols, build_schema,
								   lctx.runtime_resolver,
								   lctx.runtime_param_binder,
								   lctx.expr_cache,
								   filter_inputs, filter_program))
	{
		return false;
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
	for (size_t k = 0; k < extracted.size(); ++k)
	{
		AppendUniqueColumnRef(extracted[k].build_ref, build_payload_refs);
		uint16_t build_col_idx = UINT16_MAX;
		for (size_t i = 0; i < build_payload_refs.size(); ++i)
		{
			if (build_payload_refs[i] == extracted[k].build_ref)
			{
				build_col_idx = static_cast<uint16_t>(i);
				break;
			}
		}
		if (build_col_idx == UINT16_MAX)
			return false;
		rj_preds[k].probe_chunk_slot = extracted[k].probe_slot;
		rj_preds[k].build_col_idx = build_col_idx;
		rj_preds[k].cmp_op = extracted[k].cmp_op;
		rj_preds[k].collation_oid = extracted[k].collation_oid;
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
	rj_desc.body.range_join.n_preds = static_cast<uint8_t>(extracted.size());
	rj_desc.body.range_join.max_rows = max_rows;

	lctx.builder->SetSinkPrebuilt(build_pid, rj_desc);
	lctx.builder->AddDependency(probe_pid, build_pid);
	if (gate_probe_on_empty_build)
	{
		for (uint32_t mpid : lctx.builder->MetaPipelineMembers(probe_pid))
		{
			if (mpid != build_pid)
				lctx.builder->AddGateChannel(mpid, rj_ch_id);
		}
		if (gate_probe_subpipelines)
		{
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
		pg_yaap::host_ops::TraceLogf("pg_yaap: compiled RANGE_JOIN (%s) n_preds=%zu remaining_residuals=%zu build_cols=%zu",
			 extracted.size() == 2 ? "IEJoin" : "PMJ",
			 extracted.size(),
			 remaining_residuals.size(),
			 build_payload_refs.size());

	out.pipeline_id = probe_pid;
	out.cols = std::move(requested_output_cols);
	out.schema = std::move(output_schema);
	out.outputs = std::move(output_bindings);
	out.estimated_groups = 0;
	return true;
}

}  // namespace pg_yaap::compiler_detail
