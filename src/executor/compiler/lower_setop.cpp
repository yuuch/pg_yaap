#include "compiler/pipeline_compiler_internal.hpp"

#include <algorithm>

namespace pg_yaap::compiler_detail {

bool
CompileDistinctNode(const PhysicalDistinct &distinct,
					LoweringContext &lctx,
					CompiledStream &out)
{
	if (distinct.children.size() != 1 || distinct.children[0] == nullptr ||
		lctx.builder == nullptr)
		return false;

	CompiledStream child;
	if (!CompileOptimizerNode(*distinct.children[0], lctx, child) ||
		!child.valid())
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
			ColumnSchema schema{};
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
				if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
					pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer distinct rejected: group expr not found in child");
				return false;
			}
			ColumnSchema merged_schema = *col;
			if (col_expr->return_type.IsValid() &&
				col_expr->return_type.id == merged_schema.logical_type.id &&
				col_expr->return_type.StoragePhysicalType() == merged_schema.logical_type.StoragePhysicalType())
			{
				const uint16_t preserved_single_byte = merged_schema.logical_type.flags & yaap::core::kFlagBpcharSingleByte;
				merged_schema.logical_type.collation_tag = col_expr->return_type.collation_tag;
				merged_schema.logical_type.capabilities = col_expr->return_type.capabilities;
				merged_schema.logical_type.flags = static_cast<uint16_t>(
					(col_expr->return_type.flags & ~yaap::core::kFlagBpcharSingleByte) | preserved_single_byte);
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
			resolved_exprs.push_back(ResolvedDistinctExpr{ref, merged_schema, matched_output});
		}
		for (const auto &oc : distinct.outputs)
		{
			const ResolvedDistinctExpr *resolved_match = nullptr;
			for (const auto &r : resolved_exprs)
			{
				if (r.ref == oc.binding)
				{
					resolved_match = &r;
					break;
				}
			}
			bool matched = false;
			for (size_t i = 0; i < child.outputs.size() && i < child.cols.size() && i < child.schema.size(); ++i)
			{
				if (child.outputs[i].binding == oc.binding)
				{
					append_group_ref(child.cols[i],
									 resolved_match != nullptr ? resolved_match->schema : child.schema[i],
									 &oc);
					matched = true;
					break;
				}
			}
			if (!matched)
			{
				const ColumnRef ref = oc.binding;
				const ColumnSchema *col = nullptr;
				if (LookupRawColumn(ref, child.cols, child.schema, col) && col != nullptr)
					append_group_ref(ref,
									 resolved_match != nullptr ? resolved_match->schema : *col,
									 &oc);
			}
		}
		for (const auto &resolved : resolved_exprs)
			append_group_ref(resolved.ref, resolved.schema, resolved.output);
	}

	if (group_cols.empty())
		return false;

	TupleDataLayoutSpec hash_layout{};
	if (!BuildHashGroupLayout(group_cols,
							  group_cols,
							  group_schemas,
							  {}, {}, {},
							  hash_layout))
		return false;

	const yaap::core::RelOffset hash_layout_off = PackTupleDataLayout(lctx.builder->arena(), hash_layout);
	if (hash_layout_off.empty())
		return false;

	pipeline::OpDescriptor agg_desc{};
	agg_desc.kind = pipeline::OpKind::HASH_AGGREGATE;
	agg_desc.body.hash_agg.layout = hash_layout_off;
	agg_desc.body.hash_agg.max_groups = std::max<uint32_t>(1024u, static_cast<uint32_t>(distinct.estimated_cardinality));
	agg_desc.body.hash_agg.perfect_hash_capacity = 0;

	out.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, agg_desc);
	out.cols = group_cols;
	out.schema = group_schemas;
	for (size_t i = 0; i < out.schema.size(); ++i)
		out.schema[i].chunk_slot = static_cast<uint16_t>(i);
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
CompileSetOperationNode(const PhysicalSetOperation &setop,
						LoweringContext &lctx,
						CompiledStream &out)
{
	if (setop.setop_type != yaap::SetOperationType::UNION || !setop.all ||
		setop.children.size() != 2 || setop.outputs.empty() ||
		lctx.builder == nullptr)
		return false;

	std::vector<const PhysicalOperator *> branch_nodes;
	CollectUnionAllBranches(&setop, branch_nodes);
	if (branch_nodes.size() < 2)
		return false;

	std::vector<CompiledStream> branch_outs;
	branch_outs.resize(branch_nodes.size());
	const size_t ncols = setop.outputs.size();
	for (size_t b = 0; b < branch_nodes.size(); ++b)
	{
		if (!CompileOptimizerNode(*branch_nodes[b], lctx, branch_outs[b]) ||
			!branch_outs[b].valid() ||
			branch_outs[b].schema.size() != ncols ||
			branch_outs[b].cols.size() != ncols)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer union rejected: branch %zu translation/width mismatch (got %zu expected %zu)",
					 b, branch_outs[b].schema.size(), ncols);
			return false;
		}
	}

	auto schema_numeric_scale = [](const ColumnSchema &s) -> int8_t {
		if (!pg_yaap::pipeline::ColumnSchemaIsDecimal(s))
			return 0;
		if (s.logical_type.IsValid() && s.logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
			return s.logical_type.scale;
		return s.codec.scale;
	};

	const auto &reg = lctx.type_registry;
	std::vector<ColumnSchema> target_schema(ncols);
	for (size_t c = 0; c < ncols; ++c)
	{
		const yaap::core::LogicalType &out_lt = setop.outputs[c].logical_type;
		if (!out_lt.IsValid() ||
			!MapProjectedExprSchema(out_lt, reg, static_cast<uint16_t>(c), target_schema[c]))
			return false;
	}

	std::vector<ColumnRef> target_cols;
	target_cols.reserve(ncols);
	for (size_t c = 0; c < ncols; ++c)
		target_cols.push_back(setop.outputs[c].binding);

	auto column_needs_cast = [&](const ColumnSchema &src, const ColumnSchema &dst) -> bool {
		const int8_t src_scale = schema_numeric_scale(src);
		const int8_t dst_scale = schema_numeric_scale(dst);
		const bool src_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(src);
		const bool dst_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(dst);
		const bool src_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(src);
		const bool dst_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(dst);
		return !(src.storage_phys == dst.storage_phys &&
		         src_is_dec == dst_is_dec &&
		         src_is_char1 == dst_is_char1 &&
		         src_scale == dst_scale);
	};

	/* DuckDB-style direct UNION ALL fusion: normalize every branch's output
	 * columns into canonical chunk slots 0..ncols-1 and merge all branches into
	 * one MetaPipeline so downstream operators/sinks consume them directly with
	 * zero intermediate MATERIALIZE breaker. Fall back to MATERIALIZE only if a
	 * wide branch lacks enough staging slots in DataChunk. */
	bool can_direct_fuse = (ncols <= kDataChunkMaxSlots);
	for (size_t b = 0; b < branch_outs.size() && can_direct_fuse; ++b)
	{
		const auto &bo = branch_outs[b];
		size_t needed_temp_slots = 0;
		for (size_t c = 0; c < ncols; ++c)
		{
			const ColumnSchema &src = bo.schema[c];
			const ColumnSchema &dst = target_schema[c];
			if (column_needs_cast(src, dst) || src.chunk_slot != static_cast<uint16_t>(c))
				++needed_temp_slots;
		}
		const size_t temp_base = std::max<size_t>(NextFreeSlot(bo.schema), ncols);
		if (temp_base + needed_temp_slots > kDataChunkMaxSlots)
			can_direct_fuse = false;
	}

	if (can_direct_fuse)
	{
		for (size_t b = 0; b < branch_outs.size(); ++b)
		{
			auto &bo = branch_outs[b];
			yaap::core::ExprProgram norm_prog;
			std::vector<uint16_t> stage_slots(ncols, UINT16_MAX);
			uint16_t temp_slot = static_cast<uint16_t>(
				std::max<size_t>(NextFreeSlot(bo.schema), ncols));

			auto emit_copy_slot = [&](uint16_t from_slot,
			                          const yaap::core::LogicalType &from_lt,
			                          uint16_t to_slot,
			                          const yaap::core::LogicalType &to_lt,
			                          int8_t to_scale) {
				const uint16_t first_step = static_cast<uint16_t>(norm_prog.steps.size());
				yaap::core::SerializedExprStep step{};
				step.kind = yaap::core::StepKind::COPY_SLOT;
				step.out = yaap::core::MakeStepOperand(to_slot, to_lt);
				std::vector<yaap::core::StepOperand> args{
					yaap::core::MakeStepOperand(from_slot, from_lt)};
				norm_prog.AppendStep(step, &args);
				norm_prog.exprs.push_back(yaap::core::BoundExprDesc{
					first_step, 1, to_slot, to_scale, 0});
			};

			/* Pass 1: stage any cast or relocated column into non-overlapping temp slots. */
			for (size_t c = 0; c < ncols; ++c)
			{
				const ColumnSchema &src = bo.schema[c];
				const ColumnSchema &dst = target_schema[c];
				const bool needs_cast = column_needs_cast(src, dst);
				const bool needs_move = (src.chunk_slot != static_cast<uint16_t>(c));
				if (!needs_cast && !needs_move)
					continue;

				const uint16_t stg = temp_slot++;
				stage_slots[c] = stg;
				if (needs_cast)
				{
					if (!AppendColumnCastStep(src, dst, stg, norm_prog))
					{
						if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
							pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer union rejected: unsupported column cast phys %d -> %d on col %zu",
								 static_cast<int>(src.storage_phys), static_cast<int>(dst.storage_phys), c);
						return false;
					}
				}
				else
				{
					emit_copy_slot(src.chunk_slot, SchemaLogicalType(src),
					               stg, SchemaLogicalType(dst),
					               schema_numeric_scale(dst));
				}
			}

			/* Pass 2: move staged columns into canonical slots 0..ncols-1. */
			for (size_t c = 0; c < ncols; ++c)
			{
				if (stage_slots[c] == UINT16_MAX)
					continue;
				const ColumnSchema &dst = target_schema[c];
				const yaap::core::LogicalType dst_lt = SchemaLogicalType(dst);
				emit_copy_slot(stage_slots[c], dst_lt,
				               static_cast<uint16_t>(c), dst_lt,
				               schema_numeric_scale(dst));
			}

			if (!norm_prog.exprs.empty())
			{
				pipeline::OpDescriptor proj_desc{};
				proj_desc.kind = pipeline::OpKind::PROJECTION;
				proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(norm_prog);
				lctx.builder->AppendMidOp(bo.pipeline_id, proj_desc, false);
			}
		}

		std::vector<uint32_t> union_branch_pids;
		union_branch_pids.reserve(branch_outs.size());
		for (const auto &bo : branch_outs)
			union_branch_pids.push_back(bo.pipeline_id);
		lctx.builder->MergeMetaPipelinesIntoFirst(union_branch_pids);

		out.pipeline_id = union_branch_pids.front();
		out.cols = std::move(target_cols);
		out.schema = std::move(target_schema);
		out.outputs = setop.outputs;
		out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, setop.estimated_cardinality));
		return true;
	}

	/* Wide-table fallback when staging slots would exceed kDataChunkMaxSlots. */
	TupleDataLayoutSpec output_layout{};
	if (!BuildHashGroupLayout(target_cols, target_cols, target_schema, {}, {}, {}, output_layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&output_layout);
	const yaap::core::RelOffset output_layout_off = PackTupleDataLayout(lctx.builder->arena(), output_layout);
	if (output_layout_off.empty())
		return false;

	const pipeline::OperatorId union_src_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId union_ch_id = lctx.builder->AllocChannel(
		union_src_op_id, pipeline::SharedPayloadKind::MATERIALIZE);
	pipeline::OpDescriptor union_src{};
	union_src.kind = pipeline::OpKind::MATERIALIZE;
	union_src.operator_id = union_src_op_id;
	union_src.shared_channel_id = union_ch_id;
	union_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
	union_src.body.materialize.layout = output_layout_off;
	const uint32_t consumer_pid = lctx.builder->EmitSourcePrebuilt(union_src);

	for (size_t b = 0; b < branch_outs.size(); ++b)
	{
		auto &bo = branch_outs[b];
		yaap::core::ExprProgram cast_prog;
		std::vector<ColumnSchema> effective_schema = bo.schema;
		uint16_t next_slot = NextFreeSlot(bo.schema);

		for (size_t c = 0; c < ncols; ++c)
		{
			const ColumnSchema &src = bo.schema[c];
			const ColumnSchema &dst = target_schema[c];
			if (!column_needs_cast(src, dst))
			{
				effective_schema[c].codec.host_type_mod = dst.host_type_mod();
				effective_schema[c].logical_type.precision = dst.logical_type.precision;
				continue;
			}

			if (next_slot >= kDataChunkMaxSlots)
				return false;
			const uint16_t dst_slot = next_slot++;
			if (!AppendColumnCastStep(src, dst, dst_slot, cast_prog))
			{
				if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
					pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer union rejected: unsupported column cast phys %d -> %d on col %zu",
						 static_cast<int>(src.storage_phys), static_cast<int>(dst.storage_phys), c);
				return false;
			}

			effective_schema[c] = dst;
			effective_schema[c].chunk_slot = dst_slot;
		}

		if (!cast_prog.exprs.empty())
		{
			pipeline::OpDescriptor proj_desc{};
			proj_desc.kind = pipeline::OpKind::PROJECTION;
			proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(cast_prog);
			lctx.builder->AppendMidOp(bo.pipeline_id, proj_desc, false);
		}

		TupleDataLayoutSpec branch_layout{};
		if (!BuildHashGroupLayout(bo.cols, bo.cols, effective_schema, {}, {}, {}, branch_layout))
			return false;
		pipeline::TupleDataLayoutEnableValidity(&branch_layout);
		const yaap::core::RelOffset branch_layout_off = PackTupleDataLayout(lctx.builder->arena(), branch_layout);
		if (branch_layout_off.empty())
			return false;

		pipeline::OpDescriptor branch_sink{};
		branch_sink.kind = pipeline::OpKind::MATERIALIZE;
		branch_sink.operator_id = lctx.builder->AllocOperatorId();
		branch_sink.shared_channel_id = union_ch_id;
		branch_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
		branch_sink.body.materialize.layout = branch_layout_off;
		lctx.builder->SetSinkPrebuilt(bo.pipeline_id, branch_sink);
	}

	std::vector<uint32_t> union_branch_pids;
	union_branch_pids.reserve(branch_outs.size());
	for (const auto &bo : branch_outs)
		union_branch_pids.push_back(bo.pipeline_id);
	lctx.builder->MergeMetaPipelinesIntoFirst(union_branch_pids);
	lctx.builder->AddDependency(consumer_pid, union_branch_pids.front());

	out.pipeline_id = consumer_pid;
	out.cols = std::move(target_cols);
	out.schema = std::move(target_schema);
	out.outputs = setop.outputs;
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, setop.estimated_cardinality));
	return true;
}

}  // namespace pg_yaap::compiler_detail
