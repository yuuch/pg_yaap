#include "compiler/pipeline_compiler_internal.hpp"
#include "expression/expression.hpp"

namespace pg_yaap::compiler_detail {

static bool
BuildOrderedSchemaForRefs(const std::vector<ColumnRef> &refs,
						  const std::vector<ColumnRef> &available_cols,
						  const std::vector<ColumnSchema> &available_schema,
						  std::vector<ColumnSchema> &out_schema)
{
	out_schema.clear();
	out_schema.reserve(refs.size());
	for (const ColumnRef &ref : refs)
	{
		const ColumnSchema *col = nullptr;
		if (!LookupRawColumn(ref, available_cols, available_schema, col) || col == nullptr)
			return false;
		out_schema.push_back(*col);
	}
	return true;
}

static bool
AddRightFilterPayloadRefs(const std::vector<HashJoinFilterInputDesc> &filter_inputs,
						  const std::vector<ColumnRef> &build_cols,
						  const std::vector<ColumnSchema> &build_schema,
						  std::vector<ColumnRef> &build_payload_refs)
{
	for (const HashJoinFilterInputDesc &input : filter_inputs)
	{
		if (input.side != HashJoinOutputSide::RIGHT)
			continue;
		bool found = false;
		for (size_t i = 0; i < build_cols.size() && i < build_schema.size(); ++i)
		{
			if (build_schema[i].chunk_slot != input.input_chunk_slot ||
				build_schema[i].storage_phys != input.source_phys ||
				pg_yaap::pipeline::ColumnSchemaIsDecimal(build_schema[i]) != input.source_is_decimal())
				continue;
			found = true;
			bool exists = false;
			for (const ColumnRef &existing : build_payload_refs)
			{
				if (existing == build_cols[i])
				{
					exists = true;
					break;
				}
			}
			if (!exists)
				build_payload_refs.push_back(build_cols[i]);
			break;
		}
		if (!found)
			return false;
	}
	return true;
}

static bool
OutputBindingsMatch(const std::vector<yaap::PhysicalOperator::OutputColumn> &lhs,
					  const std::vector<yaap::PhysicalOperator::OutputColumn> &rhs)
{
	if (lhs.size() != rhs.size())
		return false;
	for (size_t i = 0; i < lhs.size(); ++i)
	{
		if (lhs[i].binding.table_index.index != rhs[i].binding.table_index.index ||
			lhs[i].binding.column_index.index != rhs[i].binding.column_index.index)
			return false;
	}
	return true;
}


bool
IsScalarPhysicalNode(const PhysicalOperator *op);

bool
IsScalarPhysicalNode(const PhysicalOperator *op)
{
	if (op == nullptr)
		return false;
	if (op->type == PhysicalOperatorType::HASH_GROUP_BY)
	{
		const auto *agg = static_cast<const PhysicalHashAggregate *>(op);
		return agg->groups.empty();
	}
	if (op->type == PhysicalOperatorType::MATERIALIZED_CTE &&
		op->children.size() == 2 && op->children[1] != nullptr)
	{
		return IsScalarPhysicalNode(op->children[1].get());
	}
	if ((op->type == PhysicalOperatorType::PROJECTION ||
		 op->type == PhysicalOperatorType::ORDER_BY) &&
		op->children.size() == 1 && op->children[0] != nullptr)
	{
		return IsScalarPhysicalNode(op->children[0].get());
	}
	return false;
}

static bool
TryBuildJoinFilterProgram(const std::vector<Expression *> &residuals,
						  const std::vector<yaap::PhysicalOperator::OutputColumn> &probe_outputs,
						  const std::vector<ColumnRef> &probe_cols,
						  const std::vector<ColumnSchema> &probe_schema,
						  const std::vector<yaap::PhysicalOperator::OutputColumn> &build_outputs,
						  const std::vector<ColumnRef> &build_cols,
						  const std::vector<ColumnSchema> &build_schema,
						  const yaap::core::RuntimeValueResolver *runtime_resolver,
						  const yaap::core::RuntimeParamBinder *runtime_param_binder,
						  const PreCompiledPlanCache *expr_cache,
						  std::vector<HashJoinFilterInputDesc> &out_inputs,
						  yaap::core::ExprProgram &out_program)
{
	out_inputs.clear();
	out_program = yaap::core::ExprProgram{};
	if (residuals.empty())
		return true;

	std::vector<const BoundColumnRefExpression *> col_refs;
	for (Expression *expr : residuals)
		CollectBoundColumnRefs(expr, col_refs);

	std::vector<ColumnRef> filter_cols;
	std::vector<ColumnSchema> filter_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> filter_outputs;
	std::vector<HashJoinFilterInputDesc> inputs;

	auto has_binding = [&](const yaap::ColumnBinding &b) -> bool {
		for (const auto &existing : filter_outputs)
		{
			if (existing.binding.table_index.index == b.table_index.index &&
				existing.binding.column_index.index == b.column_index.index)
				return true;
		}
		return false;
	};

	auto add_join_input = [&](HashJoinOutputSide side,
							  const ColumnSchema &col_schema,
							  uint16_t &out_idx) -> bool {
		const bool col_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(col_schema);
		const bool col_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(col_schema);
		uint8_t flags = col_is_dec
			? static_cast<uint8_t>(pg_yaap::pipeline::kFilterInputFlagTargetDecimal |
								   pg_yaap::pipeline::kFilterInputFlagSourceDecimal)
			: static_cast<uint8_t>(pg_yaap::pipeline::kFilterInputFlagNone);
		if (col_is_char1)
			flags |= pg_yaap::pipeline::kFilterInputFlagSourceSingleByteChar;

		uint8_t numeric_scale = 0;
		if (col_is_dec)
		{
			int8_t scale = 0;
			if (!ColumnNumericScale(col_schema, scale))
				return false;
			numeric_scale = static_cast<uint8_t>(std::max<int>(0, scale));
		}

		HashJoinFilterInputDesc desc{};
		desc.side = side;
		desc.input_chunk_slot = col_schema.chunk_slot;
		desc.storage_phys = col_schema.storage_phys;
		desc.source_phys = col_schema.storage_phys;
		desc.numeric_scale = numeric_scale;
		desc.flags = flags;

		for (size_t i = 0; i < inputs.size(); ++i)
		{
			const auto &existing = inputs[i];
			if (existing.side == desc.side &&
				existing.input_chunk_slot == desc.input_chunk_slot &&
				existing.storage_phys == desc.storage_phys &&
				existing.source_phys == desc.source_phys &&
				existing.flags == desc.flags &&
				existing.numeric_scale == desc.numeric_scale)
			{
				out_idx = static_cast<uint16_t>(i);
				return true;
			}
		}
		if (inputs.size() >= yaap::core::kDataChunkMaxSlots)
			return false;
		out_idx = static_cast<uint16_t>(inputs.size());
		inputs.push_back(desc);
		return true;
	};

	for (const BoundColumnRefExpression *bref : col_refs)
	{
		if (bref == nullptr)
			continue;
		if (has_binding(bref->binding))
			continue;

		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		HashJoinOutputSide side = HashJoinOutputSide::LEFT;
		if (LookupNamedExprInputColumn(bref, &probe_outputs, probe_cols, probe_schema, ref, col) && col != nullptr)
			side = HashJoinOutputSide::LEFT;
		else if (LookupNamedExprInputColumn(bref, &build_outputs, build_cols, build_schema, ref, col) && col != nullptr)
			side = HashJoinOutputSide::RIGHT;
		else if (LookupBindingColumn(bref->binding, probe_cols, probe_schema, ref, col) && col != nullptr)
			side = HashJoinOutputSide::LEFT;
		else if (LookupBindingColumn(bref->binding, build_cols, build_schema, ref, col) && col != nullptr)
			side = HashJoinOutputSide::RIGHT;
		else
			return false;

		uint16_t dst_slot = 0;
		if (!add_join_input(side, *col, dst_slot))
			return false;

		ColumnSchema filter_cs = *col;
		filter_cs.chunk_slot = dst_slot;
		filter_cols.push_back(ref);
		filter_schema.push_back(filter_cs);
		filter_outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			bref->binding,
			"",
			"",
			SchemaLogicalType(*col)});
	}

	yaap::core::ExprProgram program;
	if (!CompileOptimizerFilterProgram(residuals, &filter_outputs, filter_cols, filter_schema, program, runtime_resolver, runtime_param_binder, expr_cache))
		return false;

	out_inputs = std::move(inputs);
	out_program = std::move(program);
	return true;
}

static bool
HasDelimScanForOuter(const yaap::PhysicalOperator *op,
					 const yaap::PhysicalOperator *outer)
{
	if (op == nullptr || outer == nullptr)
		return false;
	if (op->type == yaap::PhysicalOperatorType::DELIM_SCAN)
	{
		const auto &scan = static_cast<const PhysicalDelimScan &>(*op);
		return scan.delim_outer_child == outer;
	}
	for (const auto &ch : op->children)
	{
		if (HasDelimScanForOuter(ch.get(), outer))
			return true;
	}
	return false;
}

static bool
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

static bool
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

static pipeline::RangeJoinCmpOp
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

static bool
TryCompileRangeJoinNode(const std::vector<Expression *> &residuals,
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

	if (pg_yaap_trace_hooks)
		elog(LOG,
		     "pg_yaap: compiled RANGE_JOIN (%s) n_preds=%zu remaining_residuals=%zu build_cols=%zu",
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

static bool
IsPhysicalDummyRootedGate(const PhysicalOperator &op);

static bool
IsPhysicalSubtreeNonThrowing(const PhysicalOperator &op);

static bool
HasPhysicalCrossProduct(const PhysicalOperator &op)
{
	if (op.type == yaap::PhysicalOperatorType::CROSS_PRODUCT)
		return true;
	for (const auto &ch : op.children)
	{
		if (ch != nullptr && HasPhysicalCrossProduct(*ch))
			return true;
	}
	return false;
}

bool
CompileHashJoinNode(const PhysicalHashJoin &join,
					LoweringContext &lctx,
					CompiledStream &out)
{
	if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr || lctx.builder == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer hash join rejected: invalid children/builder");
		return false;
	}
	const bool single_join = join.join_type == yaap::JOIN_SINGLE;
	const bool scalar_delim_join = join.delim_join && single_join;
	const bool semi_or_anti_join = join.join_type == yaap::JOIN_SEMI || join.join_type == yaap::JOIN_ANTI;
	const bool mark_join = join.join_type == yaap::JOIN_MARK;
	const ColumnRef mark_output_ref{join.mark_index, yaap::ProjectionIndex{0}};
	bool mark_output_requested = false;
	if (mark_join)
	{
		for (const auto &oc : join.outputs)
		{
			if (oc.binding == mark_output_ref)
			{
				mark_output_requested = true;
				break;
			}
		}
	}
	/* A scalar subquery SINGLE join preserves every outer row (NULL-extended on
	 * 0 matches) and raises CARDINALITY_VIOLATION at runtime on >1 matches. */
	const bool left_outer_single = single_join;
	const bool left_outer_join = join.join_type == yaap::JOIN_LEFT || left_outer_single;
	const bool right_outer_join = join.join_type == yaap::JOIN_RIGHT;
	const bool full_outer_join = join.join_type == yaap::JOIN_FULL;
	const bool outer_join = left_outer_join || right_outer_join || full_outer_join;
	if (join.join_type != yaap::JOIN_INNER && !outer_join && !single_join && !semi_or_anti_join && !mark_join)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer hash join rejected: join_type=%d", join.join_type);
		return false;
	}
	const bool right_output_semi_or_anti =
		semi_or_anti_join &&
		((join.build_left != join.build_output) ||
		 (!OutputBindingsMatch(join.outputs, join.children[0]->outputs) &&
		  OutputBindingsMatch(join.outputs, join.children[1]->outputs)));

	uint32_t left_first_pid = 0;
	uint32_t left_end_pid = 0;
	uint32_t right_first_pid = 0;
	uint32_t right_end_pid = 0;
	bool has_delim_correlation = false;
	auto translate_children = [&](CompiledStream &left_out,
								  CompiledStream &right_out) -> bool
	{
		left_first_pid = lctx.builder->NumPipelines();
		if (!CompileOptimizerNode(*join.children[0], lctx, left_out) || !left_out.valid())
			return false;
		left_end_pid = lctx.builder->NumPipelines();
		const bool need_delim_spool = join.delim_join &&
			HasDelimScanForOuter(join.children[1].get(), join.children[0].get());
		const bool need_outer_empty_gate_spool =
			!need_delim_spool &&
			!right_outer_join && !full_outer_join && !right_output_semi_or_anti &&
			(semi_or_anti_join || mark_join || single_join) &&
			!IsPhysicalSubtreeNonThrowing(*join.children[1]);
		const bool need_left_spool = need_delim_spool || need_outer_empty_gate_spool;
		uint32_t delim_producer_pid = kInvalidDraftPipeline;
		yaap::core::RelOffset delim_layout_off{};
		pipeline::SharedChannelId delim_channel_id = pipeline::kInvalidRuntimeId;
		if (need_left_spool)
		{
			TupleDataLayoutSpec layout{};
			if (!BuildHashGroupLayout(left_out.cols, left_out.cols, left_out.schema, {}, {}, {}, layout))
				return false;
			pipeline::TupleDataLayoutEnableValidity(&layout);
			delim_layout_off = PackTupleDataLayout(lctx.builder->arena(), layout);
			if (delim_layout_off.empty())
				return false;
			delim_producer_pid = left_out.pipeline_id;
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
			left_out.pipeline_id = lctx.builder->EmitSourcePrebuilt(mat_src);
			lctx.builder->AddDependency(left_out.pipeline_id, delim_producer_pid);
		}
		has_delim_correlation = need_left_spool || join.delim_join ||
			HasDelimScanForOuter(join.children[1].get(), join.children[0].get());
		ScopedDelimScope context(lctx, need_delim_spool ? join.children[0].get() : nullptr,
								 &left_out, delim_producer_pid, delim_layout_off, delim_channel_id);
		right_first_pid = lctx.builder->NumPipelines();
		if (!CompileOptimizerNode(*join.children[1], lctx, right_out) || !right_out.valid())
			return false;
		right_end_pid = lctx.builder->NumPipelines();
		if (need_left_spool && !right_outer_join && !full_outer_join && !right_output_semi_or_anti)
		{
			lctx.builder->AddGateChannel(left_out.pipeline_id, delim_channel_id);
			for (uint32_t rpid = right_first_pid; rpid < right_end_pid; ++rpid)
			{
				if (rpid == delim_producer_pid ||
					lctx.builder->DependsOnMeta(delim_producer_pid, rpid))
					continue;
				lctx.builder->AddDependency(rpid, delim_producer_pid);
				lctx.builder->AddGateChannel(rpid, delim_channel_id);
			}
		}
		return true;
	};

	std::vector<Expression *> rewritten_join_conditions;
	rewritten_join_conditions.reserve(join.conditions.size());
	std::function<void(Expression *)> flatten_join_conds = [&](Expression *expr) {
		if (expr == nullptr)
			return;
		if (expr->type == ExpressionType::BOUND_CONJUNCTION)
		{
			auto *conj = static_cast<BoundConjunctionExpression *>(expr);
			if (conj->conjunction_kind == yaap::ConjunctionKind::AND)
			{
				for (auto &ch : conj->children)
					flatten_join_conds(ch.get());
				return;
			}
		}
		rewritten_join_conditions.push_back(expr);
	};
	for (Expression *expr : join.conditions)
		flatten_join_conds(expr);

	auto collect_join_state =
		[&](const CompiledStream &left_input,
			const CompiledStream &right_input,
			std::vector<ColumnRef> &out_left_keys,
			std::vector<ColumnRef> &out_right_keys,
			std::vector<Expression *> &out_residuals) -> bool
	{
		out_left_keys.clear();
		out_right_keys.clear();
		out_residuals.clear();

		std::vector<Expression *> join_condition_residuals;
		for (Expression *expr : rewritten_join_conditions)
		{
			if (!CollectJoinKeys(expr,
								 &left_input.outputs,
								 left_input.cols, left_input.schema,
								 &right_input.outputs,
								 right_input.cols, right_input.schema,
								 out_left_keys, out_right_keys,
								 join_condition_residuals))
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer hash join rejected: join key extraction failed");
				return false;
			}
		}
		for (Expression *expr : join_condition_residuals)
			out_residuals.push_back(expr);
		return true;
	};

	CompiledStream left_child;
	CompiledStream right_child;
	if (!translate_children(left_child, right_child))
		return false;
	const size_t left_rows = join.children[0]->estimated_cardinality;
	const size_t right_rows = join.children[1]->estimated_cardinality;
	const bool build_left = left_outer_single ? false : join.build_left;
	/* `swap_sides` makes the logical left input the hash build side. The
	 * executor normally emits SEMI/ANTI matches from the probe side. When the
	 * preserved output side is also the smaller build side, use a bitmap-backed
	 * build-output mode so a large correlated subquery can be streamed as probe. */
	bool swap_sides = build_left;
	const bool semi_anti_output_right = right_output_semi_or_anti;
	bool semi_anti_output_on_build = semi_or_anti_join &&
		(build_left != semi_anti_output_right);
	bool preserve_probe_side =
		(left_outer_join && !swap_sides) || (right_outer_join && swap_sides);
	pg_yaap::pipeline::HashJoinMatchMode join_mode =
		mark_join ? (join.invert_result && !mark_output_requested
			? pg_yaap::pipeline::HashJoinMatchMode::MARK_FILTER_NOT
			: pg_yaap::pipeline::HashJoinMatchMode::MARK) :
		single_join
			? pg_yaap::pipeline::HashJoinMatchMode::SINGLE :
		join.join_type == yaap::JOIN_SEMI
			? (semi_anti_output_on_build ? pg_yaap::pipeline::HashJoinMatchMode::BUILD_SEMI
												 : pg_yaap::pipeline::HashJoinMatchMode::SEMI) :
		join.join_type == yaap::JOIN_ANTI
			? (semi_anti_output_on_build ? pg_yaap::pipeline::HashJoinMatchMode::BUILD_ANTI
											 : pg_yaap::pipeline::HashJoinMatchMode::ANTI) :
		full_outer_join
			? pg_yaap::pipeline::HashJoinMatchMode::FULL :
		outer_join
			? (preserve_probe_side ? pg_yaap::pipeline::HashJoinMatchMode::LEFT
									 : pg_yaap::pipeline::HashJoinMatchMode::RIGHT) :
		pg_yaap::pipeline::HashJoinMatchMode::INNER;

	/* Materialize optimizer-planned join key projections (expression equi-join
	 * keys and cross-type aligned equi-join keys prepared by PhysicalPlanGenerator). */
	auto emit_key_projections = [&](CompiledStream &side,
									const std::vector<PhysicalHashJoin::JoinKeyProjection> &projs) -> bool {
		if (projs.empty())
			return true;
		uint16_t next_slot = NextFreeSlot(side.schema);
		yaap::core::ExprProgram prog;
		std::vector<ColumnRef> new_cols = side.cols;
		std::vector<ColumnSchema> new_schema = side.schema;
		std::vector<yaap::PhysicalOperator::OutputColumn> new_outputs = side.outputs;
		for (const auto &kp : projs)
		{
			ExprCompileResult comp_res{};
			if (!CompileOptimizerExpr(kp.expr, prog, next_slot, &side.outputs,
									  side.cols, side.schema, nullptr,
									  comp_res, /*force_new_output_slot=*/true,
									  lctx.runtime_resolver, lctx.runtime_param_binder))
				return false;
			const yaap::core::LogicalType eff_lt = kp.logical_type.IsValid() ? kp.logical_type : comp_res.type;
			ColumnSchema mapped{};
			if (!MapProjectedExprSchema(eff_lt, lctx.type_registry, comp_res.slot, mapped))
				return false;
			mapped.src_attno = static_cast<int16_t>(comp_res.slot + 1);
			new_cols.push_back(kp.binding);
			new_schema.push_back(mapped);
			new_outputs.push_back(yaap::PhysicalOperator::OutputColumn{
				kp.binding, "join_key", "key", eff_lt});
		}
		if (!prog.exprs.empty())
		{
			pipeline::OpDescriptor proj_desc{};
			proj_desc.kind = pipeline::OpKind::PROJECTION;
			proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(prog);
			lctx.builder->AppendMidOp(side.pipeline_id, proj_desc, false);
		}
		side.cols = std::move(new_cols);
		side.schema = std::move(new_schema);
		side.outputs = std::move(new_outputs);
		return true;
	};
	if (!emit_key_projections(left_child, join.left_key_projections) ||
		!emit_key_projections(right_child, join.right_key_projections))
		return false;

	std::vector<ColumnRef> left_keys;
	std::vector<ColumnRef> right_keys;
	std::vector<Expression *> residuals;
	if (!collect_join_state(left_child,
							right_child,
							left_keys,
							right_keys,
							residuals))
	{
		return false;
	}
	if (mark_join)
	{
		if (join.null_aware_mark)
		{
			if (left_keys.size() != 1 || right_keys.size() != 1 || !residuals.empty())
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: null-aware MARK hash join requires one equality key and no residual predicates");
				return false;
			}
		}
		else if (left_keys.empty() || left_keys.size() != right_keys.size())
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: MARK hash join requires at least one equality key");
			return false;
		}
	}
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: hash join extracted keys left=%zu right=%zu residuals=%zu left_cols=%zu right_cols=%zu",
			left_keys.size(), right_keys.size(), residuals.size(),
			left_child.cols.size(), right_child.cols.size());
	const bool left_scalar = IsScalarPhysicalNode(join.children[0].get());
	const bool right_scalar = IsScalarPhysicalNode(join.children[1].get());
	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: optimizer hash join scalar-shape left_rows=%zu right_rows=%zu left_scalar=%d right_scalar=%d join_type=%d conditions=%zu",
			 left_rows,
			 right_rows,
			 left_scalar ? 1 : 0,
			 right_scalar ? 1 : 0,
			 join.join_type,
			 join.conditions.size());
	if (pg_yaap_trace_hooks && semi_or_anti_join)
		elog(LOG,
			 "pg_yaap: semi/anti build selection left_rows=%zu right_rows=%zu left_width=%zu right_width=%zu build_left=%d output_right=%d output_on_build=%d mode=%d",
			 left_rows, right_rows, left_child.schema.size(), right_child.schema.size(),
			 build_left ? 1 : 0, semi_anti_output_right ? 1 : 0,
			 semi_anti_output_on_build ? 1 : 0, static_cast<int>(join_mode));
	const bool scalar_residual_join =
		(join.join_type == yaap::JOIN_INNER || single_join) &&
		left_keys.empty() &&
		right_keys.empty() &&
		!residuals.empty();
	const bool scalar_zero_key_join =
		(join.join_type == yaap::JOIN_INNER || single_join) &&
		left_keys.empty() &&
		right_keys.empty() &&
		residuals.empty();
	const bool zero_key_semi_anti_join =
		semi_or_anti_join &&
		left_keys.empty() &&
		right_keys.empty();
	if (zero_key_semi_anti_join && semi_anti_output_on_build)
	{
		swap_sides = semi_anti_output_right;
		semi_anti_output_on_build = false;
		preserve_probe_side = false;
		join_mode = (join.join_type == yaap::JOIN_SEMI)
			? pg_yaap::pipeline::HashJoinMatchMode::SEMI
			: pg_yaap::pipeline::HashJoinMatchMode::ANTI;
	}
	if ((!scalar_residual_join && !scalar_zero_key_join && !zero_key_semi_anti_join && left_keys.empty()) ||
		left_keys.size() != right_keys.size())
	{
		if (pg_yaap_trace_hooks)
		{
			for (size_t i = 0; i < left_child.cols.size(); ++i)
				elog(LOG,
					 "pg_yaap: optimizer hash join left_col[%zu]=(%zu,%zu)",
					 i,
					 left_child.cols[i].table_index.index,
					 left_child.cols[i].column_index.index);
			for (size_t i = 0; i < right_child.cols.size(); ++i)
				elog(LOG,
					 "pg_yaap: optimizer hash join right_col[%zu]=(%zu,%zu)",
					 i,
					 right_child.cols[i].table_index.index,
					 right_child.cols[i].column_index.index);
			for (size_t i = 0; i < join.conditions.size(); ++i)
			{
				const Expression *expr = join.conditions[i];
				if (expr != nullptr && expr->type == ExpressionType::BOUND_FUNCTION)
				{
					const auto *func = static_cast<const BoundFunctionExpression *>(expr);
					elog(LOG,
						 "pg_yaap: optimizer hash join cond[%zu] fn=%s children=%zu",
						 i,
						 func->function_name.c_str(),
						 func->children.size());
				}
				else
				{
					elog(LOG,
						 "pg_yaap: optimizer hash join cond[%zu] type=%d",
						 i,
						 expr != nullptr ? static_cast<int>(expr->type) : -1);
				}
			}
			elog(LOG,
				 "pg_yaap: optimizer hash join rejected: no usable equi-join keys (left=%zu right=%zu residuals=%zu)",
				 left_keys.size(),
				 right_keys.size(),
				 residuals.size());
		}
		return false;
	}
	if (pg_yaap_trace_hooks && scalar_residual_join)
		elog(LOG,
			 "pg_yaap: optimizer hash join using zero-key scalar residual fallback left_rows=%zu right_rows=%zu left_scalar=%d right_scalar=%d residuals=%zu",
			 left_rows,
			 right_rows,
			 left_scalar ? 1 : 0,
			 right_scalar ? 1 : 0,
			 residuals.size());
	if (pg_yaap_trace_hooks && scalar_zero_key_join)
		elog(LOG,
			 "pg_yaap: optimizer hash join using zero-key scalar join fallback left_rows=%zu right_rows=%zu left_scalar=%d right_scalar=%d",
			 left_rows,
			 right_rows,
			 left_scalar ? 1 : 0,
			 right_scalar ? 1 : 0);

	const auto &probe_cols = swap_sides ? right_child.cols : left_child.cols;
	const auto &probe_schema = swap_sides ? right_child.schema : left_child.schema;
	const auto &probe_outputs = swap_sides ? right_child.outputs : left_child.outputs;
	const auto &build_cols = swap_sides ? left_child.cols : right_child.cols;
	const auto &build_schema = swap_sides ? left_child.schema : right_child.schema;
	const auto &build_outputs = swap_sides ? left_child.outputs : right_child.outputs;
	const PhysicalOperator *probe_source_op = swap_sides ? join.children[1].get() : join.children[0].get();
	const PhysicalOperator *build_source_op = swap_sides ? join.children[0].get() : join.children[1].get();
	const auto &probe_keys = swap_sides ? right_keys : left_keys;
	const auto &build_keys = swap_sides ? left_keys : right_keys;

	const bool output_from_build = semi_or_anti_join && semi_anti_output_on_build;
	std::vector<ColumnRef> raw_output_cols = output_from_build ? build_cols : probe_cols;
	if (!semi_or_anti_join && !mark_join)
		raw_output_cols.insert(raw_output_cols.end(), build_cols.begin(), build_cols.end());
	if (mark_output_requested)
		raw_output_cols.push_back(mark_output_ref);
	auto is_synth_join_key = [&](const ColumnRef &ref) noexcept {
		for (const auto &kp : join.left_key_projections)
			if (kp.binding == ref)
				return true;
		for (const auto &kp : join.right_key_projections)
			if (kp.binding == ref)
				return true;
		return false;
	};
	if (!join.left_key_projections.empty() || !join.right_key_projections.empty())
	{
		raw_output_cols.erase(
			std::remove_if(raw_output_cols.begin(), raw_output_cols.end(), is_synth_join_key),
			raw_output_cols.end());
	}
	std::vector<ColumnRef> requested_output_cols;
	if (scalar_delim_join || semi_or_anti_join)
	{
		requested_output_cols = raw_output_cols;
	}
	else
	{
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
	}
	if (semi_or_anti_join)
	{
		const auto &semi_output_cols = output_from_build ? build_cols : probe_cols;
		const auto &semi_output_schema = output_from_build ? build_schema : probe_schema;
		for (const ColumnRef &ref : requested_output_cols)
		{
			const ColumnSchema *output_col = nullptr;
			if (!LookupRawColumn(ref, semi_output_cols, semi_output_schema, output_col) || output_col == nullptr)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer hash join rejected: semi/anti output side does not match selected probe/build rows");
				return false;
			}
		}
	}
	std::vector<HashJoinOutputColumnDesc> output_mappings;
	std::vector<ColumnSchema> output_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> output_bindings;
	std::vector<yaap::PhysicalOperator::OutputColumn> raw_output_bindings =
		output_from_build ? build_outputs : probe_outputs;
	if (!semi_or_anti_join && !mark_join)
		raw_output_bindings.insert(raw_output_bindings.end(), build_outputs.begin(), build_outputs.end());
	if (mark_output_requested)
		for (const auto &output : join.outputs)
			if (output.binding.table_index.index == join.mark_index.index)
				raw_output_bindings.push_back(output);
	if (!join.left_key_projections.empty() || !join.right_key_projections.empty())
	{
		raw_output_bindings.erase(
			std::remove_if(raw_output_bindings.begin(), raw_output_bindings.end(),
				[&](const yaap::PhysicalOperator::OutputColumn &out_col) {
					return is_synth_join_key(out_col.binding);
				}),
			raw_output_bindings.end());
	}
	TupleDataLayoutSpec probe_key_layout;
	TupleDataLayoutSpec build_key_layout;
	TupleDataLayoutSpec probe_payload_layout;
	TupleDataLayoutSpec build_payload_layout;
	std::vector<ColumnRef> build_payload_refs;
	std::vector<ColumnSchema> build_payload_schema_storage;
	const std::vector<ColumnSchema> *build_payload_schema = &build_schema;
	if (!BuildColumnOnlyLayoutForRefs(probe_keys, probe_cols, probe_schema, probe_key_layout) ||
		!BuildColumnOnlyLayoutForRefs(build_keys, build_cols, build_schema, build_key_layout) ||
		!BuildColumnOnlyLayout(probe_schema, probe_payload_layout) ||
		!BuildHashJoinOutputMappings(requested_output_cols, probe_cols, probe_schema,
			build_cols, build_schema, output_mappings, output_schema, outer_join,
			mark_output_requested ? &mark_output_ref : nullptr))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer hash join rejected: join layout/output mapping build failed");
		return false;
	}
	if (!BuildOrderedOutputBindingsForRefs(requested_output_cols, raw_output_cols, raw_output_bindings, output_bindings))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: optimizer hash join rejected: output binding alignment failed probe_cols=%zu probe_outputs=%zu build_cols=%zu build_outputs=%zu raw_output_cols=%zu requested=%zu semi_or_anti=%d swapped=%d probe_child_type=%d build_child_type=%d",
				 probe_cols.size(),
				 probe_outputs.size(),
				 build_cols.size(),
				 build_outputs.size(),
				 raw_output_cols.size(),
				 requested_output_cols.size(),
				 semi_or_anti_join ? 1 : 0,
				 swap_sides ? 1 : 0,
				 static_cast<int>(swap_sides ? join.children[1]->type : join.children[0]->type),
				 static_cast<int>(swap_sides ? join.children[0]->type : join.children[1]->type));
		return false;
	}

	if (join.join_type == yaap::JOIN_INNER && !single_join &&
		left_keys.empty() && right_keys.empty() && !residuals.empty())
	{
		const uint32_t rj_probe_pid = swap_sides ? right_child.pipeline_id : left_child.pipeline_id;
		const uint32_t rj_build_pid = swap_sides ? left_child.pipeline_id : right_child.pipeline_id;
		const bool rj_build_is_gate =
			build_source_op != nullptr && IsPhysicalDummyRootedGate(*build_source_op);
		const bool rj_probe_non_throwing =
			probe_source_op != nullptr && IsPhysicalSubtreeNonThrowing(*probe_source_op);
		const bool rj_gate_probe = !has_delim_correlation &&
			probe_source_op != nullptr &&
			(swap_sides || rj_build_is_gate || rj_probe_non_throwing);
		const bool rj_gate_subpipes = rj_gate_probe &&
			(!rj_probe_non_throwing ||
			 (build_source_op != nullptr &&
			  (build_source_op->estimated_cardinality <= 1 ||
			   rj_build_is_gate ||
			   HasPhysicalCrossProduct(*probe_source_op))));
		const uint32_t rj_probe_first_pid = swap_sides ? right_first_pid : left_first_pid;
		const uint32_t rj_probe_end_pid = swap_sides ? right_end_pid : left_end_pid;
		if (TryCompileRangeJoinNode(residuals,
		                            probe_outputs, probe_cols, probe_schema,
		                            build_outputs, build_cols, build_schema,
		                            requested_output_cols, output_mappings,
		                            output_schema, output_bindings,
		                            rj_probe_pid, rj_build_pid,
		                            rj_gate_probe, rj_gate_subpipes,
		                            rj_probe_first_pid, rj_probe_end_pid,
		                            EstimateHashJoinBuildRows(swap_sides ? left_rows : right_rows),
		                            lctx, out))
		{
			return true;
		}
	}

	std::vector<HashJoinFilterInputDesc> filter_inputs;
	yaap::core::ExprProgram join_filter_program;
	std::vector<Expression *> deferred_post_join_filters;
	const bool prefer_vectorized_post_filter =
		(join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER &&
		 left_keys.empty() && right_keys.empty() && !residuals.empty());
	if (prefer_vectorized_post_filter ||
		!TryBuildJoinFilterProgram(residuals,
								   probe_outputs, probe_cols, probe_schema,
								   build_outputs, build_cols, build_schema,
								   lctx.runtime_resolver,
								   lctx.runtime_param_binder,
								   lctx.expr_cache,
								   filter_inputs, join_filter_program))
	{
		if (join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER && !residuals.empty())
		{
			filter_inputs.clear();
			join_filter_program = yaap::core::ExprProgram{};
			deferred_post_join_filters = residuals;
			/* Ensure all columns referenced by deferred post-join filters are included in join outputs. */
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
				if (!BuildHashJoinOutputMappings(requested_output_cols, probe_cols, probe_schema,
						build_cols, build_schema, output_mappings, output_schema, outer_join,
						mark_output_requested ? &mark_output_ref : nullptr) ||
					!BuildOrderedOutputBindingsForRefs(requested_output_cols, raw_output_cols, raw_output_bindings, output_bindings))
				{
					if (pg_yaap_trace_hooks)
						elog(LOG, "pg_yaap: optimizer hash join rejected: deferred post-join output rebuild failed");
					return false;
				}
			}
		}
		else
		{
			if (pg_yaap_trace_hooks)
				elog(LOG,
					 "pg_yaap: optimizer hash join rejected: residual join filter lowering failed (%zu residuals)",
					 residuals.size());
			return false;
		}
	}
	if (pg_yaap_trace_hooks && scalar_residual_join)
		elog(LOG,
			 "pg_yaap: scalar residual filter counts inputs=%zu exprs=%zu steps=%zu residuals=%zu",
			 filter_inputs.size(),
			 join_filter_program.exprs.size(),
			 join_filter_program.steps.size(),
			 residuals.size());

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
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer hash join rejected: residual payload column derivation failed");
		return false;
	}
	if (build_payload_refs.empty())
	{
		if (!build_keys.empty())
			build_payload_refs.push_back(build_keys.front());
		else if (!build_cols.empty())
			build_payload_refs.push_back(build_cols.front());
	}
	if (!BuildOrderedSchemaForRefs(build_payload_refs, build_cols, build_schema, build_payload_schema_storage) ||
		!BuildColumnOnlyLayout(build_payload_schema_storage, build_payload_layout))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer hash join rejected: build payload schema derivation failed");
		return false;
	}
	(void) build_payload_schema;

	auto &arena = lctx.builder->arena();
	const yaap::core::RelOffset left_key_layout_off = PackTupleDataLayout(arena, probe_key_layout);
	const yaap::core::RelOffset right_key_layout_off = PackTupleDataLayout(arena, build_key_layout);
	const yaap::core::RelOffset left_payload_layout_off = PackTupleDataLayout(arena, probe_payload_layout);
	const yaap::core::RelOffset right_payload_layout_off = PackTupleDataLayout(arena, build_payload_layout);
	const auto output_columns_slice = arena.AppendSlice(output_mappings.data(), output_mappings.size());
	const auto filter_inputs_slice = arena.AppendSlice(filter_inputs.data(), filter_inputs.size());
	if (left_key_layout_off.empty() ||
		right_key_layout_off.empty() || left_payload_layout_off.empty() ||
		right_payload_layout_off.empty() || output_columns_slice.empty())
	{
		return false;
	}

	const uint32_t probe_pid = swap_sides ? right_child.pipeline_id : left_child.pipeline_id;
	const uint32_t build_pid = swap_sides ? left_child.pipeline_id : right_child.pipeline_id;
	const bool use_partition_probe =
		(((lctx.multi_worker && lctx.partition_probe) ||
		  pipeline::HashJoinScansBuildResults(join_mode)) &&
		 !probe_keys.empty() && !build_keys.empty());

	pipeline::OpDescriptor hj_desc{};
	hj_desc.kind = pipeline::OpKind::HASH_JOIN;
	hj_desc.body.hash_join.left_key_layout = left_key_layout_off;
	hj_desc.body.hash_join.right_key_layout = right_key_layout_off;
	hj_desc.body.hash_join.left_payload_layout = left_payload_layout_off;
	hj_desc.body.hash_join.right_payload_layout = right_payload_layout_off;
	hj_desc.body.hash_join.output_columns = output_columns_slice;
	hj_desc.body.hash_join.output_column_count = static_cast<uint16_t>(output_mappings.size());
	hj_desc.body.hash_join.filter_inputs = filter_inputs_slice;
	hj_desc.body.hash_join.n_filter_inputs = static_cast<uint16_t>(filter_inputs.size());
	hj_desc.body.hash_join.filter_program = arena.PackExprProgram(join_filter_program);
	hj_desc.body.hash_join.join_mode = join_mode;
	hj_desc.body.hash_join.n_left_keys = static_cast<uint16_t>(probe_keys.size());
	hj_desc.body.hash_join.n_right_keys = static_cast<uint16_t>(build_keys.size());
	hj_desc.body.hash_join.max_rows = EstimateHashJoinBuildRows(swap_sides ? left_rows : right_rows);
	hj_desc.body.hash_join.null_keys_match = join.null_keys_match ? 1 : 0;
	hj_desc.body.hash_join.null_aware_mark = join.null_aware_mark ? 1 : 0;
	hj_desc.body.hash_join.has_partition_probe = use_partition_probe ? 1 : 0;
	hj_desc.body.hash_join.n_runtime_filters = 0;

	/* Push runtime Bloom + Min/Max filters from build keys to the probe-side
	 * SEQ_SCAN, BITMAP_HEAP_SCAN, or INDEX_SCAN whenever join semantics allow
	 * dropping unmatched probe rows. */
	const bool runtime_filter_safe_mode =
		!join.null_keys_match && (
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::BUILD_SEMI ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::BUILD_ANTI);
	DraftPipeline &probe_pipe = lctx.builder->Pipeline(probe_pid);
	bool probe_pipe_safe = probe_pipe.has_source &&
		(probe_pipe.source.kind == pipeline::OpKind::SEQ_SCAN ||
		 probe_pipe.source.kind == pipeline::OpKind::BITMAP_HEAP_SCAN ||
		 probe_pipe.source.kind == pipeline::OpKind::INDEX_SCAN);
	if (probe_pipe_safe)
	{
		for (const pipeline::OpDescriptor &mid : probe_pipe.ops)
		{
			if (mid.kind == pipeline::OpKind::FILTER || mid.kind == pipeline::OpKind::PROJECTION)
				continue;
			if ((mid.kind == pipeline::OpKind::HASH_JOIN || mid.kind == pipeline::OpKind::HASH_JOIN_PROBE) &&
				(mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
				 mid.body.hash_join.join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI))
				continue;
			probe_pipe_safe = false;
			break;
		}
	}
	if (runtime_filter_safe_mode && probe_pipe_safe &&
		!probe_keys.empty() && !build_keys.empty() &&
		!probe_key_layout.columns.empty() && !build_key_layout.columns.empty())
	{
		for (size_t key_idx = 0;
		     key_idx < probe_keys.size() && key_idx < build_keys.size() &&
		     key_idx < probe_key_layout.columns.size() && key_idx < build_key_layout.columns.size() &&
		     hj_desc.body.hash_join.n_runtime_filters < pg_yaap::pipeline::MAX_HASH_JOIN_RUNTIME_FILTERS;
		     ++key_idx)
		{
			if (probe_key_layout.columns[key_idx].kind != build_key_layout.columns[key_idx].kind)
				continue;
			const ColumnSchema *probe_key_col = nullptr;
			const ColumnSchema *build_key_col = nullptr;
			if (!LookupRawColumn(probe_keys[key_idx], probe_cols, probe_schema, probe_key_col) ||
				!LookupRawColumn(build_keys[key_idx], build_cols, build_schema, build_key_col) ||
				probe_key_col == nullptr || build_key_col == nullptr ||
				probe_key_col->storage_phys != build_key_col->storage_phys ||
				pg_yaap::pipeline::ColumnSchemaIsDecimal(*probe_key_col) ||
				pg_yaap::pipeline::ColumnSchemaIsDecimal(*build_key_col) ||
				pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*probe_key_col) ||
				pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*build_key_col) ||
				(probe_key_col->storage_phys != yaap::core::PhysicalType::INT8 &&
				 probe_key_col->storage_phys != yaap::core::PhysicalType::INT16 &&
				 probe_key_col->storage_phys != yaap::core::PhysicalType::INT32 &&
				 probe_key_col->storage_phys != yaap::core::PhysicalType::UINT32 &&
				 probe_key_col->storage_phys != yaap::core::PhysicalType::INT64))
				continue;
			const PhysicalOperator *opt_cur = probe_source_op;
			ColumnRef key_ref = probe_keys[key_idx];
			bool scan_path_may_throw = false;
			while (opt_cur != nullptr && !scan_path_may_throw)
			{
				if (opt_cur->type == PhysicalOperatorType::TABLE_SCAN)
				{
					const auto *opt_scan = static_cast<const PhysicalTableScan *>(opt_cur);
					for (const Expression *fe : opt_scan->filters)
					{
						if (!yaap::core::IsGuaranteedNonThrowingExpr(fe, true, false))
						{
							scan_path_may_throw = true;
							break;
						}
					}
					if (scan_path_may_throw)
						break;
					const bool is_bmp_src = (probe_pipe.source.kind == pipeline::OpKind::BITMAP_HEAP_SCAN);
					const bool is_idx_src = (probe_pipe.source.kind == pipeline::OpKind::INDEX_SCAN);
					const Oid src_relid = is_bmp_src
						? probe_pipe.source.body.bitmap_scan.relid
						: (is_idx_src
							? probe_pipe.source.body.index_scan.relid
							: probe_pipe.source.body.seq_scan.relid);
					uint8_t &src_n_rfs = is_bmp_src
						? probe_pipe.source.body.bitmap_scan.n_runtime_filters
						: (is_idx_src
							? probe_pipe.source.body.index_scan.n_runtime_filters
							: probe_pipe.source.body.seq_scan.n_runtime_filters);
					auto *src_rfs = is_bmp_src
						? probe_pipe.source.body.bitmap_scan.runtime_filters
						: (is_idx_src
							? probe_pipe.source.body.index_scan.runtime_filters
							: probe_pipe.source.body.seq_scan.runtime_filters);
					if (src_relid == opt_scan->relid &&
						key_ref.table_index == opt_scan->table_index &&
						key_ref.IsValid() &&
						src_n_rfs < pg_yaap::pipeline::MAX_SEQ_SCAN_RUNTIME_FILTERS)
					{
						const uint64_t est_rows = swap_sides ? left_rows : right_rows;
						const uint16_t rf_id = lctx.builder->AddRuntimeFilter(
							probe_key_col->storage_phys, est_rows);
						if (rf_id != std::numeric_limits<uint16_t>::max())
						{
							pg_yaap::pipeline::SeqScanRuntimeFilterSpec desc{};
							desc.filter_id = rf_id;
							desc.attno = static_cast<uint16_t>(key_ref.column_index.index + 1);
							desc.storage_phys = probe_key_col->storage_phys;
							src_rfs[src_n_rfs++] = desc;
							const uint8_t hj_rf_idx = hj_desc.body.hash_join.n_runtime_filters++;
							hj_desc.body.hash_join.runtime_filter_ids[hj_rf_idx] = rf_id;
							hj_desc.body.hash_join.runtime_filter_key_idx[hj_rf_idx] = static_cast<uint8_t>(key_idx);
							if (pg_yaap_trace_hooks)
								elog(LOG,
									 "pg_yaap: attached runtime filter relid=%u attno=%u key_idx=%zu est_rows=%llu mode=%d bmp=%d idx=%d",
									 src_relid,
									 static_cast<unsigned>(desc.attno),
									 key_idx,
									 static_cast<unsigned long long>(est_rows),
									 static_cast<int>(join_mode),
									 is_bmp_src ? 1 : 0,
									 is_idx_src ? 1 : 0);
						}
					}
					break;
				}
				if (opt_cur->type == PhysicalOperatorType::FILTER && opt_cur->children.size() == 1)
				{
					for (const Expression *fe : static_cast<const PhysicalFilter *>(opt_cur)->expressions)
					{
						if (!yaap::core::IsGuaranteedNonThrowingExpr(fe, true, false))
						{
							scan_path_may_throw = true;
							break;
						}
					}
					if (scan_path_may_throw)
						break;
					opt_cur = opt_cur->children[0].get();
					continue;
				}
				if (opt_cur->type == PhysicalOperatorType::PROJECTION && opt_cur->children.size() == 1)
				{
					const auto *opt_proj = static_cast<const PhysicalProjection *>(opt_cur);
					for (const Expression *pe : opt_proj->select_list)
					{
						if (!yaap::core::IsGuaranteedNonThrowingExpr(pe, true, false))
						{
							scan_path_may_throw = true;
							break;
						}
					}
					if (scan_path_may_throw)
						break;
					bool remapped = false;
					for (size_t pi = 0; pi < opt_proj->outputs.size() && pi < opt_proj->select_list.size(); ++pi)
					{
						if (opt_proj->outputs[pi].binding == key_ref)
						{
							const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(opt_proj->select_list[pi]);
							if (cr == nullptr)
								break;
							key_ref = cr->binding;
							remapped = true;
							break;
						}
					}
					if (key_ref.table_index == opt_proj->table_index && !remapped)
						break;
					opt_cur = opt_cur->children[0].get();
					continue;
				}
				if (opt_cur->type == PhysicalOperatorType::HASH_JOIN && opt_cur->children.size() == 2)
				{
					const auto *inner_opt_join = static_cast<const PhysicalHashJoin *>(opt_cur);
					if (inner_opt_join->join_type != yaap::JOIN_INNER &&
						inner_opt_join->join_type != yaap::JOIN_SEMI)
						break;
					opt_cur = inner_opt_join->build_left
						? inner_opt_join->children[1].get()
						: inner_opt_join->children[0].get();
					continue;
				}
				break;
			}
		}
	}

	const pipeline::OperatorId hj_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId hj_ch_id = lctx.builder->AllocChannel(hj_op_id);
	const pipeline::SharedChannelId probe_ch_id = use_partition_probe
		? lctx.builder->AllocChannel(hj_op_id)
		: pipeline::kInvalidRuntimeId;
	hj_desc.operator_id = hj_op_id;
	hj_desc.shared_channel_id = hj_ch_id;
	hj_desc.secondary_channel_id = probe_ch_id;
	lctx.builder->SetSinkPrebuilt(build_pid, hj_desc);
	lctx.builder->AddDependency(probe_pid, build_pid);
	const bool hj_build_is_gate =
		build_source_op != nullptr && IsPhysicalDummyRootedGate(*build_source_op);
	const bool hj_probe_non_throwing =
		probe_source_op != nullptr && IsPhysicalSubtreeNonThrowing(*probe_source_op);
	const bool hj_uncorrelated_zero_key_gate =
		!swap_sides &&
		join.conditions.empty() &&
		probe_keys.empty() &&
		build_keys.empty() &&
		deferred_post_join_filters.empty();
	if (!has_delim_correlation &&
		(join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
		 join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI) &&
		probe_source_op != nullptr &&
		(swap_sides || hj_build_is_gate || hj_probe_non_throwing || hj_uncorrelated_zero_key_gate))
	{
		if (hj_build_is_gate)
			lctx.builder->RegisterDummyGateChannel(hj_ch_id, build_pid);
		if (!swap_sides && hj_build_is_gate)
		{
			const uint32_t b_first = right_first_pid;
			const uint32_t b_end = right_end_pid;
			const uint32_t p_first = left_first_pid;
			const uint32_t p_end = left_end_pid;
			const auto &probe_gates = lctx.builder->Pipeline(probe_pid).gate_channels;
			for (const auto &dg : lctx.builder->DummyGateChannels())
			{
				if (dg.build_pipeline_id < p_first || dg.build_pipeline_id >= p_end)
					continue;
				if (std::find(probe_gates.begin(), probe_gates.end(), dg.channel_id) == probe_gates.end())
					continue;
				for (uint32_t bpid = b_first; bpid < b_end; ++bpid)
				{
					if (bpid == dg.build_pipeline_id ||
						lctx.builder->DependsOnMeta(dg.build_pipeline_id, bpid))
						continue;
					lctx.builder->AddDependency(bpid, dg.build_pipeline_id);
					lctx.builder->AddGateChannel(bpid, dg.channel_id);
				}
			}
		}
		/* Always gate the probe MetaPipeline members: they already depend on
		 * `build_pid` via `AddDependency(probe_pid, build_pid)` above, so
		 * attaching `hj_ch_id` adds zero extra build-to-build serialization. */
		for (uint32_t mpid : lctx.builder->MetaPipelineMembers(probe_pid))
		{
			if (mpid != build_pid)
				lctx.builder->AddGateChannel(mpid, hj_ch_id);
		}
		/* Serialize and gate auxiliary sub-pipelines inside the probe subtree
		 * whenever the probe subtree may throw (so 0 outer/left rows short-
		 * circuit inner throwing pipelines), or when the build side is a gate /
		 * estimated <= 1 row or the probe subtree contains a CROSS_PRODUCT. */
		const bool gate_probe_subpipelines =
			!hj_probe_non_throwing ||
			(build_source_op != nullptr &&
			 (build_source_op->estimated_cardinality <= 1 ||
			  hj_build_is_gate ||
			  HasPhysicalCrossProduct(*probe_source_op)));
		if (gate_probe_subpipelines)
		{
			const uint32_t gate_first_pid = swap_sides ? right_first_pid : left_first_pid;
			const uint32_t gate_end_pid = swap_sides ? right_end_pid : left_end_pid;
			for (uint32_t gpid = gate_first_pid; gpid < gate_end_pid; ++gpid)
			{
				if (gpid == build_pid ||
				    lctx.builder->DependsOnMeta(build_pid, gpid))
					continue;
				lctx.builder->AddDependency(gpid, build_pid);
				lctx.builder->AddGateChannel(gpid, hj_ch_id);
			}
		}
	}
	if (use_partition_probe)
	{
		pipeline::OpDescriptor probe_desc = hj_desc;
		probe_desc.kind = pipeline::OpKind::HASH_JOIN_PROBE;
		probe_desc.operator_id = lctx.builder->AllocOperatorId();
		probe_desc.shared_channel_id = hj_ch_id;
		probe_desc.secondary_channel_id = probe_ch_id;
		lctx.builder->AppendMidOpPrebuilt(probe_pid, probe_desc);

		pipeline::OpDescriptor src_desc = hj_desc;
		src_desc.kind = pipeline::OpKind::HASH_JOIN_SOURCE;
		src_desc.operator_id = lctx.builder->AllocOperatorId();
		src_desc.shared_channel_id = hj_ch_id;
		src_desc.secondary_channel_id = probe_ch_id;
		(void) lctx.builder->CreateChildSourcePipeline(probe_pid, src_desc);
	}
	else
	{
		lctx.builder->AppendMidOpPrebuilt(probe_pid, hj_desc);
	}

	out.pipeline_id = probe_pid;
	out.cols = std::move(requested_output_cols);
	out.schema = std::move(output_schema);
	out.outputs = std::move(output_bindings);
	out.estimated_groups = 0;
	if (!deferred_post_join_filters.empty())
	{
		if (!ApplyCompiledFilters(std::move(out), deferred_post_join_filters, lctx, out))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer hash join rejected: deferred post-join filter lowering failed (%zu residuals)",
					 deferred_post_join_filters.size());
			return false;
		}
	}
	return true;
}

static bool
IsPhysicalExplicitOnetimeGate(const PhysicalOperator &op) noexcept
{
	return op.type == yaap::PhysicalOperatorType::PROJECTION &&
		   static_cast<const PhysicalProjection &>(op).is_onetime_gate;
}

static bool
PhysicalExprListHasPlanTimeFalseOrNull(const std::vector<Expression *> &exprs) noexcept
{
	for (const Expression *e : exprs)
	{
		if (e == nullptr || e->type != ExpressionType::BOUND_CONSTANT)
			continue;
		const auto *c = static_cast<const BoundConstantExpression *>(e);
		if (c->IsFromRuntimeContradiction() || (c->IsRuntimeDerived() && !c->IsFromNotNullTest()))
			continue;
		if (c->IsNull())
			return true;
		if (c->return_type.id == yaap::core::LogicalTypeId::BOOLEAN &&
			((c->val.HasInt64() && c->val.GetInt64() == 0) ||
			 c->Text() == "false" || c->Text() == "FALSE" || c->Text() == "f" || c->Text() == "0"))
		{
			return true;
		}
	}
	return false;
}

static bool
IsPhysicalPlanTimePullUpEmpty(const PhysicalOperator &op) noexcept
{
	switch (op.type)
	{
		case yaap::PhysicalOperatorType::LIMIT:
		case yaap::PhysicalOperatorType::WINDOW:
		case yaap::PhysicalOperatorType::DISTINCT:
		case yaap::PhysicalOperatorType::HASH_GROUP_BY:
		case yaap::PhysicalOperatorType::SET_OPERATION:
		case yaap::PhysicalOperatorType::MATERIALIZED_CTE:
		case yaap::PhysicalOperatorType::RECURSIVE_CTE:
			return false;
		case yaap::PhysicalOperatorType::VALUES_SCAN:
			return static_cast<const PhysicalValuesScan &>(op).rows.empty();
		case yaap::PhysicalOperatorType::TABLE_SCAN:
			return PhysicalExprListHasPlanTimeFalseOrNull(
				static_cast<const PhysicalTableScan &>(op).filters);
		case yaap::PhysicalOperatorType::FILTER:
		{
			const auto &flt = static_cast<const PhysicalFilter &>(op);
			if (PhysicalExprListHasPlanTimeFalseOrNull(flt.expressions))
				return true;
			return flt.children.size() == 1 && flt.children[0] != nullptr &&
				   IsPhysicalPlanTimePullUpEmpty(*flt.children[0]);
		}
		case yaap::PhysicalOperatorType::PROJECTION:
		case yaap::PhysicalOperatorType::ORDER_BY:
		case yaap::PhysicalOperatorType::EXPAND_ROWS:
			return op.children.size() == 1 && op.children[0] != nullptr &&
				   IsPhysicalPlanTimePullUpEmpty(*op.children[0]);
		case yaap::PhysicalOperatorType::CROSS_PRODUCT:
			return op.children.size() == 2 && op.children[0] != nullptr && op.children[1] != nullptr &&
				   (IsPhysicalPlanTimePullUpEmpty(*op.children[0]) ||
					IsPhysicalPlanTimePullUpEmpty(*op.children[1]));
		case yaap::PhysicalOperatorType::HASH_JOIN:
		{
			const auto &hj = static_cast<const PhysicalHashJoin &>(op);
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr)
				return false;
			if (hj.join_type == yaap::JOIN_INNER &&
				PhysicalExprListHasPlanTimeFalseOrNull(hj.conditions))
				return true;
			const bool l_empty = IsPhysicalPlanTimePullUpEmpty(*op.children[0]);
			const bool r_empty = IsPhysicalPlanTimePullUpEmpty(*op.children[1]);
			if (hj.join_type == yaap::JOIN_INNER || hj.join_type == yaap::JOIN_SEMI)
				return l_empty || r_empty;
			if (hj.join_type == yaap::JOIN_LEFT || hj.join_type == yaap::JOIN_ANTI ||
				hj.join_type == yaap::JOIN_MARK || hj.join_type == yaap::JOIN_SINGLE)
				return l_empty;
			if (hj.join_type == yaap::JOIN_RIGHT)
				return r_empty;
			if (hj.join_type == yaap::JOIN_FULL)
				return l_empty && r_empty;
			return false;
		}
		default:
			return false;
	}
}

static bool
IsPhysicalDummyRootedGate(const PhysicalOperator &op)
{
	if (IsPhysicalExplicitOnetimeGate(op))
		return true;
	const PhysicalOperator *cur = &op;
	while (cur != nullptr)
	{
		switch (cur->type)
		{
			case yaap::PhysicalOperatorType::DUMMY_SCAN:
				return true;
			case yaap::PhysicalOperatorType::FILTER:
			case yaap::PhysicalOperatorType::PROJECTION:
				if (cur->children.size() != 1 || cur->children[0] == nullptr)
					return false;
				cur = cur->children[0].get();
				continue;
			case yaap::PhysicalOperatorType::CROSS_PRODUCT:
				return cur->children.size() == 2 &&
					   cur->children[0] != nullptr &&
					   cur->children[1] != nullptr &&
					   IsPhysicalDummyRootedGate(*cur->children[0]) &&
					   IsPhysicalDummyRootedGate(*cur->children[1]);
			case yaap::PhysicalOperatorType::HASH_JOIN:
			{
				const auto &hj = static_cast<const PhysicalHashJoin &>(*cur);
				if (cur->children.size() == 2 && cur->children[0] != nullptr)
				{
					if (hj.join_type == yaap::JOIN_INNER)
					{
						return cur->children[1] != nullptr &&
							   IsPhysicalDummyRootedGate(*cur->children[0]) &&
							   IsPhysicalDummyRootedGate(*cur->children[1]);
					}
					if (hj.join_type == yaap::JOIN_SEMI ||
						hj.join_type == yaap::JOIN_SINGLE ||
						hj.join_type == yaap::JOIN_ANTI ||
						hj.join_type == yaap::JOIN_MARK)
					{
						cur = cur->children[0].get();
						continue;
					}
				}
				return false;
			}
			default:
				return false;
		}
	}
	return false;
}

static bool
IsPhysicalSubtreeNonThrowing(const PhysicalOperator &op)
{
	if (op.type == yaap::PhysicalOperatorType::HASH_JOIN &&
	    static_cast<const PhysicalHashJoin &>(op).join_type == yaap::JOIN_SINGLE)
		return false;
	if (op.type == yaap::PhysicalOperatorType::WINDOW)
	{
		for (const auto &we : static_cast<const PhysicalWindow &>(op).window_exprs)
		{
			if (we.kind == yaap::WindowFunctionKind::NTILE ||
			    we.kind == yaap::WindowFunctionKind::NTH_VALUE ||
			    we.kind == yaap::WindowFunctionKind::SUM ||
			    we.kind == yaap::WindowFunctionKind::AVG)
				return false;
			if (we.frame_mode == yaap::WindowFrameMode::RANGE &&
			    (we.frame_start == yaap::WindowFrameBound::OFFSET_PRECEDING ||
			     we.frame_start == yaap::WindowFrameBound::OFFSET_FOLLOWING ||
			     we.frame_end == yaap::WindowFrameBound::OFFSET_PRECEDING ||
			     we.frame_end == yaap::WindowFrameBound::OFFSET_FOLLOWING))
				return false;
		}
	}
	if (op.type == yaap::PhysicalOperatorType::LIMIT)
	{
		const auto &lim = static_cast<const PhysicalLimit &>(op);
		auto is_nonneg_limit_arg = [](const Expression *e) -> bool {
			if (e == nullptr)
				return true;
			if (e->type != ExpressionType::BOUND_CONSTANT)
				return false;
			const auto *c = static_cast<const BoundConstantExpression *>(e);
			if (c->IsNull())
				return true;
			if (c->val.HasInt64())
				return c->val.GetInt64() >= 0;
			return false;
		};
		if (!is_nonneg_limit_arg(lim.limit_count) || !is_nonneg_limit_arg(lim.limit_offset))
			return false;
	}
	for (const auto &e : op.expression_storage)
	{
		if (!yaap::core::IsGuaranteedNonThrowingExpr(e.get(), true, false))
			return false;
	}
	for (const auto &ch : op.children)
	{
		if (ch != nullptr && !IsPhysicalSubtreeNonThrowing(*ch))
			return false;
	}
	return true;
}

static bool
PhysicalSubtreeHasPullupBarrier(const PhysicalOperator &op) noexcept
{
	const PhysicalOperator *cur = &op;
	while (cur != nullptr)
	{
		switch (cur->type)
		{
			case yaap::PhysicalOperatorType::LIMIT:
			case yaap::PhysicalOperatorType::WINDOW:
			case yaap::PhysicalOperatorType::DISTINCT:
			case yaap::PhysicalOperatorType::HASH_GROUP_BY:
			case yaap::PhysicalOperatorType::SET_OPERATION:
			case yaap::PhysicalOperatorType::VALUES_SCAN:
			case yaap::PhysicalOperatorType::EXPAND_ROWS:
			case yaap::PhysicalOperatorType::MATERIALIZED_CTE:
			case yaap::PhysicalOperatorType::RECURSIVE_CTE:
			case yaap::PhysicalOperatorType::DUMMY_SCAN:
				return true;
			case yaap::PhysicalOperatorType::PROJECTION:
				if (IsPhysicalExplicitOnetimeGate(*cur) ||
					cur->children.size() != 1 || cur->children[0] == nullptr)
					return true;
				cur = cur->children[0].get();
				continue;
			case yaap::PhysicalOperatorType::FILTER:
			case yaap::PhysicalOperatorType::ORDER_BY:
				if (cur->children.size() != 1 || cur->children[0] == nullptr)
					return false;
				cur = cur->children[0].get();
				continue;
			default:
				return false;
		}
	}
	return false;
}

static bool
IsPhysicalPreJoinSubtreeNonThrowing(const PhysicalOperator &op)
{
	if (PhysicalSubtreeHasPullupBarrier(op))
		return false;
	const PhysicalOperator *cur = &op;
	bool unwrapped_proj = false;
	while (cur != nullptr &&
		   cur->type == yaap::PhysicalOperatorType::PROJECTION &&
		   !IsPhysicalExplicitOnetimeGate(*cur) &&
		   cur->children.size() == 1 &&
		   cur->children[0] != nullptr)
	{
		unwrapped_proj = true;
		cur = cur->children[0].get();
	}
	return unwrapped_proj && cur != nullptr && IsPhysicalSubtreeNonThrowing(*cur);
}

bool
CompileCrossProductNode(const PhysicalCrossProduct &join,
						LoweringContext &lctx,
						CompiledStream &out)
{
	if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr ||
		lctx.builder == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer cross product rejected: invalid children/builder");
		return false;
	}

	const bool left_is_onetime = IsPhysicalExplicitOnetimeGate(*join.children[0]);
	const bool right_is_onetime = IsPhysicalExplicitOnetimeGate(*join.children[1]);
	const bool left_non_throwing = IsPhysicalSubtreeNonThrowing(*join.children[0]);
	const bool right_non_throwing = IsPhysicalSubtreeNonThrowing(*join.children[1]);
	const bool left_pullup_empty =
		left_non_throwing && IsPhysicalPlanTimePullUpEmpty(*join.children[0]);
	const bool right_pullup_empty =
		right_non_throwing && IsPhysicalPlanTimePullUpEmpty(*join.children[1]);
	const bool left_is_gate =
		left_is_onetime || left_pullup_empty || IsPhysicalDummyRootedGate(*join.children[0]);
	const bool right_is_gate =
		right_is_onetime || right_pullup_empty || IsPhysicalDummyRootedGate(*join.children[1]);
	const bool left_prejoin_safe =
		left_non_throwing || IsPhysicalPreJoinSubtreeNonThrowing(*join.children[0]);
	const bool right_prejoin_safe =
		right_non_throwing || IsPhysicalPreJoinSubtreeNonThrowing(*join.children[1]);
	const size_t left_est = join.children[0]->estimated_cardinality;
	const size_t right_est = join.children[1]->estimated_cardinality;

	bool swap_sides = false;
	if (right_pullup_empty && !left_pullup_empty)
	{
		swap_sides = false;
	}
	else if (left_pullup_empty && !right_pullup_empty)
	{
		swap_sides = true;
	}
	else if (right_is_onetime && !left_is_onetime)
	{
		swap_sides = false;
	}
	else if (left_is_onetime && !right_is_onetime)
	{
		swap_sides = true;
	}
	else if (right_is_gate && !left_is_gate)
	{
		swap_sides = false;
	}
	else if (left_is_gate && !right_is_gate)
	{
		swap_sides = true;
	}
	else if (!left_prejoin_safe || !right_prejoin_safe)
	{
		if (left_prejoin_safe && !right_prejoin_safe)
		{
			/* A runtime-empty safe `left` branch must gate a throwing `right`
			 * branch regardless of `left_est`. */
			swap_sides = true;
		}
		else if (!left_prejoin_safe && right_prejoin_safe)
		{
			/* When `right` is non-throwing and smaller than `left`, building on
			 * `right` (`swap_sides = false`) avoids materializing a huge `left`
			 * while still executing `left` unconditionally because `AddGateChannel`
			 * is skipped when `!swap_sides && !build_is_gate && !probe_non_throwing`. */
			swap_sides = (left_est <= 4096u || left_est <= right_est);
		}
		else
		{
			/* Both sides may throw: preserve Nested-Loop left-to-right order. */
			swap_sides = true;
		}
	}
	else
	{
		swap_sides = (left_est <= right_est);
	}

	const PhysicalOperator &build_op = swap_sides ? *join.children[0] : *join.children[1];
	const PhysicalOperator &probe_op = swap_sides ? *join.children[1] : *join.children[0];

	/* Compile the build/gating side FIRST, then compile the probe side so every
	 * pipeline created inside the probe subtree can depend on and short-circuit
	 * when the build side finalizes with 0 rows. */
	const uint32_t build_first_pid = lctx.builder->NumPipelines();
	CompiledStream build_child;
	if (!CompileOptimizerNode(build_op, lctx, build_child) || !build_child.valid())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer cross product rejected: build child compilation failed");
		return false;
	}
	const uint32_t build_end_pid = lctx.builder->NumPipelines();
	const uint32_t probe_first_pid = build_end_pid;
	CompiledStream probe_child;
	if (!CompileOptimizerNode(probe_op, lctx, probe_child) || !probe_child.valid())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer cross product rejected: probe child compilation failed");
		return false;
	}
	const uint32_t probe_end_pid = lctx.builder->NumPipelines();

	const CompiledStream &left_child = swap_sides ? build_child : probe_child;
	const CompiledStream &right_child = swap_sides ? probe_child : build_child;

	std::vector<ColumnRef> raw_output_cols = left_child.cols;
	raw_output_cols.insert(raw_output_cols.end(), right_child.cols.begin(), right_child.cols.end());
	std::vector<yaap::PhysicalOperator::OutputColumn> raw_output_bindings = left_child.outputs;
	raw_output_bindings.insert(raw_output_bindings.end(), right_child.outputs.begin(), right_child.outputs.end());

	std::vector<ColumnRef> output_cols;
	for (const auto &oc : join.outputs)
	{
		for (const ColumnRef &cand : raw_output_cols)
		{
			if (oc.binding == cand)
			{
				AppendUniqueColumnRef(cand, output_cols);
				break;
			}
		}
	}
	if (output_cols.empty())
		output_cols = raw_output_cols;

	TupleDataLayoutSpec build_layout;
	if (!BuildColumnOnlyLayout(build_child.schema, build_layout))
		return false;

	std::vector<HashJoinOutputColumnDesc> output_mappings;
	std::vector<ColumnSchema> output_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> output_bindings;
	if (!BuildHashJoinOutputMappings(output_cols,
			probe_child.cols,
			probe_child.schema,
			build_child.cols,
			build_child.schema,
			output_mappings,
			output_schema))
		return false;
	if (output_mappings.empty())
		return false;
	if (!BuildOrderedOutputBindingsForRefs(output_cols, raw_output_cols, raw_output_bindings, output_bindings))
		output_bindings = join.outputs;

	auto &arena = lctx.builder->arena();
	const yaap::core::RelOffset build_layout_off = PackTupleDataLayout(arena, build_layout);
	const auto output_columns_slice = arena.AppendSlice(output_mappings.data(), output_mappings.size());
	if (build_layout_off.empty() || output_columns_slice.empty())
		return false;

	pipeline::OpDescriptor cp_desc{};
	cp_desc.kind = pipeline::OpKind::CROSS_PRODUCT;
	cp_desc.body.cross_product.right_payload_layout = build_layout_off;
	cp_desc.body.cross_product.output_columns = output_columns_slice;
	cp_desc.body.cross_product.output_column_count = static_cast<uint16_t>(output_mappings.size());
	cp_desc.body.cross_product.max_rows = EstimateHashJoinBuildRows(build_op.estimated_cardinality);
	const pipeline::OperatorId cp_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId cp_ch_id = lctx.builder->AllocChannel(cp_op_id);
	cp_desc.operator_id = cp_op_id;
	cp_desc.shared_channel_id = cp_ch_id;
	cp_desc.secondary_channel_id = pipeline::kInvalidRuntimeId;
	const bool build_is_gate = swap_sides ? left_is_gate : right_is_gate;
	const bool probe_non_throwing = swap_sides ? right_prejoin_safe : left_prejoin_safe;
	lctx.builder->SetSinkPrebuilt(build_child.pipeline_id, cp_desc);
	if (build_is_gate)
		lctx.builder->RegisterDummyGateChannel(cp_ch_id, build_child.pipeline_id);
	if (!swap_sides && build_is_gate)
	{
		/* Preserve inner-to-outer One-Time Filter evaluation order (e.g. pulled-up
		 * subquery gate `Gate1` before outer query gate `Gate2`) while still letting
		 * both `Gate1` and `Gate2` short-circuit the probe scan before scanning rows. */
		const auto &probe_gates = lctx.builder->Pipeline(probe_child.pipeline_id).gate_channels;
		for (const auto &dg : lctx.builder->DummyGateChannels())
		{
			if (dg.build_pipeline_id < probe_first_pid || dg.build_pipeline_id >= probe_end_pid)
				continue;
			if (std::find(probe_gates.begin(), probe_gates.end(), dg.channel_id) == probe_gates.end())
				continue;
			for (uint32_t bpid = build_first_pid; bpid < build_end_pid; ++bpid)
			{
				if (bpid == dg.build_pipeline_id ||
					lctx.builder->DependsOnMeta(dg.build_pipeline_id, bpid))
					continue;
				lctx.builder->AddDependency(bpid, dg.build_pipeline_id);
				lctx.builder->AddGateChannel(bpid, dg.channel_id);
			}
		}
	}
	lctx.builder->AddDependency(probe_child.pipeline_id, build_child.pipeline_id);
	for (uint32_t pid = probe_first_pid; pid < probe_end_pid; ++pid)
	{
		if (pid == build_child.pipeline_id ||
		    lctx.builder->DependsOnMeta(build_child.pipeline_id, pid))
			continue;
		lctx.builder->AddDependency(pid, build_child.pipeline_id);
		if (swap_sides || build_is_gate || probe_non_throwing)
			lctx.builder->AddGateChannel(pid, cp_ch_id);
	}
	lctx.builder->AppendMidOpPrebuilt(probe_child.pipeline_id, cp_desc);

	out.pipeline_id = probe_child.pipeline_id;
	out.cols = std::move(output_cols);
	out.schema = std::move(output_schema);
	out.outputs = std::move(output_bindings);
	out.estimated_groups = 0;
	return true;
}

}  // namespace pg_yaap::compiler_detail
