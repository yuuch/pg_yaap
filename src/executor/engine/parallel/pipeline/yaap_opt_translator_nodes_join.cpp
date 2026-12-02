#include "parallel/pipeline/yaap_pipeline_init_internal.hpp"

namespace pg_yaap::optimizer_translator_detail {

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
				build_schema[i].decode_kind != input.source_decode_kind)
				continue;
			found = true;
			bool exists = false;
			for (const ColumnRef &existing : build_payload_refs)
			{
				if (SameColumnRef(existing, build_cols[i]))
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

static size_t
CountSourceOutputMatches(const PhysicalOperator *source_op,
						 const std::vector<ColumnRef> *required_refs)
{
	if (source_op == nullptr || required_refs == nullptr || required_refs->empty())
		return 0;
	size_t matched_count = 0;
	for (const ColumnRef &required_ref : *required_refs)
	{
		for (const auto &output : source_op->outputs)
		{
			if (SameColumnRef(required_ref, BindingToColumnRef(output.binding)))
			{
				++matched_count;
				break;
			}
		}
	}
	return matched_count;
}

static bool IsScalarPhysicalNode(const PhysicalOperator *op);

static bool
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
	if ((op->type == PhysicalOperatorType::FILTER ||
		 op->type == PhysicalOperatorType::PROJECTION ||
		 op->type == PhysicalOperatorType::ORDER_BY ||
		 op->type == PhysicalOperatorType::LIMIT) &&
		op->children.size() == 1 && op->children[0] != nullptr)
	{
		return IsScalarPhysicalNode(op->children[0].get());
	}
	return false;
}

bool
TranslateHashJoinNode(const PhysicalHashJoin &join,
					  QueryDesc *queryDesc,
					  PgYaapQueryState *state,
					  const std::vector<ColumnRef> *required_output_cols,
					  OptimizerNodeTranslation &out)
{
	if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr || state == nullptr || state->runtime_dsa == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer hash join rejected: invalid children/state");
		return false;
	}
	const bool single_join = join.join_type == yaap::JOIN_SINGLE;
	const bool scalar_delim_join = join.delim_join && single_join;
	const bool semi_or_anti_join = join.join_type == yaap::JOIN_SEMI || join.join_type == yaap::JOIN_ANTI;
	const bool mark_join = join.join_type == yaap::JOIN_MARK;
	const ColumnRef mark_output_ref = BindingToColumnRef(
		yaap::ColumnBinding{join.mark_index, yaap::ProjectionIndex{0}});
	const bool mark_output_requested = mark_join &&
		required_output_cols != nullptr &&
		std::find(required_output_cols->begin(), required_output_cols->end(), mark_output_ref) != required_output_cols->end();
	const bool left_outer_single =
		scalar_delim_join &&
		!join.correlated_columns.empty() &&
		join.conditions.size() == join.correlated_columns.size();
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
	const bool left_join_output_matches =
		semi_or_anti_join &&
		join.children[0] != nullptr &&
		OutputBindingsMatch(join.outputs, join.children[0]->outputs);
	const bool right_join_output_matches =
		semi_or_anti_join &&
		join.children[1] != nullptr &&
		OutputBindingsMatch(join.outputs, join.children[1]->outputs);
	const size_t left_required_match_count =
		semi_or_anti_join &&
		CountSourceOutputMatches(join.children[0].get(), required_output_cols);
	const size_t right_required_match_count =
		semi_or_anti_join &&
		CountSourceOutputMatches(join.children[1].get(), required_output_cols);
	const bool use_required_output_side =
		semi_or_anti_join &&
		(left_required_match_count != right_required_match_count) &&
		(left_required_match_count > 0 || right_required_match_count > 0);
	const bool use_join_output_side =
		semi_or_anti_join &&
		join.join_type == yaap::JOIN_SEMI &&
		(left_join_output_matches != right_join_output_matches);
	const bool right_output_semi_or_anti =
		semi_or_anti_join &&
		(use_required_output_side
			 ? (right_required_match_count > left_required_match_count)
			 : (use_join_output_side
					? right_join_output_matches
					: false));
	if (pg_yaap_trace_hooks && semi_or_anti_join)
		elog(LOG,
			 "pg_yaap: semi/anti routing join_type=%d left_req=%zu right_req=%zu left_join=%d right_join=%d use_required=%d use_join=%d right_output=%d delim=%d corr=%zu",
			 join.join_type,
			 left_required_match_count,
			 right_required_match_count,
			 left_join_output_matches ? 1 : 0,
			 right_join_output_matches ? 1 : 0,
			 use_required_output_side ? 1 : 0,
			 use_join_output_side ? 1 : 0,
			 right_output_semi_or_anti ? 1 : 0,
			 join.delim_join ? 1 : 0,
			 join.correlated_columns.size());

	std::vector<ColumnRef> join_condition_required_cols;
	for (Expression *expr : join.conditions)
		CollectReferencedColumns(expr, join_condition_required_cols);

	std::vector<ColumnRef> left_required_cols = join_condition_required_cols;
	std::vector<ColumnRef> right_required_cols = join_condition_required_cols;
	std::vector<ColumnRef> effective_required_cols;
	if (required_output_cols != nullptr && !required_output_cols->empty())
	{
		effective_required_cols = *required_output_cols;
	}
	else
	{
		for (const auto &out_col : join.outputs)
			AppendUniqueColumnRef(BindingToColumnRef(out_col.binding), effective_required_cols);
	}
	if (!semi_or_anti_join && !mark_join)
	{
		for (const ColumnRef &ref : effective_required_cols)
		{
			AppendUniqueColumnRef(ref, left_required_cols);
			AppendUniqueColumnRef(ref, right_required_cols);
		}
	}
	if (semi_or_anti_join)
	{
		auto &output_required_cols = right_output_semi_or_anti ? right_required_cols : left_required_cols;
		for (const ColumnRef &ref : effective_required_cols)
			AppendUniqueColumnRef(ref, output_required_cols);
	}
	if (mark_join)
	{
		for (const ColumnRef &ref : effective_required_cols)
			if (!(ref == mark_output_ref))
				AppendUniqueColumnRef(ref, left_required_cols);
	}
	if (mark_join)
		for (const auto &output : join.children[0]->outputs)
			AppendUniqueColumnRef(BindingToColumnRef(output.binding), left_required_cols);
	if (!semi_or_anti_join && !mark_join && required_output_cols == nullptr)
	{
		for (const auto &output : join.children[0]->outputs)
			AppendUniqueColumnRef(BindingToColumnRef(output.binding), left_required_cols);
		for (const auto &output : join.children[1]->outputs)
			AppendUniqueColumnRef(BindingToColumnRef(output.binding), right_required_cols);
	}
	const bool left_child_scalar = join.children[0] != nullptr && IsScalarPhysicalNode(join.children[0].get());
	const bool right_child_scalar = join.children[1] != nullptr && IsScalarPhysicalNode(join.children[1].get());
	if (left_child_scalar || right_child_scalar)
	{
		left_required_cols.clear();
		right_required_cols.clear();
	}

	auto translate_children = [&](OptimizerNodeTranslation &left_out,
								  OptimizerNodeTranslation &right_out) -> bool
	{

        if (!TranslateOptimizerNode(*join.children[0], queryDesc, state,
                left_required_cols.empty() ? nullptr : &left_required_cols, left_out) || !left_out.op)
            return false;
        pipeline::PhysicalMaterialize *producer = nullptr;
        if (join.delim_join) {
            TupleDataLayout layout{};
            if (!BuildHashGroupLayout(left_out.cols,left_out.cols,left_out.schema,{}, {}, {},layout))
                return false;
            pipeline::TupleDataLayoutEnableValidity(&layout);
            const auto layout_dp = SerializeTupleDataLayout(layout,state->runtime_dsa);
            const auto payload_dp = pipeline::CreateMaterializeShared(state->runtime_dsa);
            auto spool=std::make_unique<pipeline::PhysicalMaterialize>(layout_dp,payload_dp,nullptr,
                pipeline::CreateMaterializeScan(state->runtime_dsa));
            spool->AddChild(std::move(left_out.op));
            producer=spool.get(); left_out.op=std::move(spool);
        }
        DelimMaterializeContext context(join.delim_join ? join.children[0].get() : nullptr,&left_out,producer);
        if (!TranslateOptimizerNode(*join.children[1],queryDesc,state,
                right_required_cols.empty() ? nullptr : &right_required_cols,right_out) || !right_out.op)
            return false;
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
		[&](const OptimizerNodeTranslation &left_input,
			const OptimizerNodeTranslation &right_input,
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

	OptimizerNodeTranslation left_child;
	OptimizerNodeTranslation right_child;
	if (!translate_children(left_child, right_child))
		return false;
	const size_t left_rows = join.children[0]->estimated_cardinality;
	const size_t right_rows = join.children[1]->estimated_cardinality;
	const bool build_left = join.build_left;
	/* `swap_sides` makes the logical left input the hash build side. The
	 * executor normally emits SEMI/ANTI matches from the probe side. When the
	 * preserved output side is also the smaller build side, use a bitmap-backed
	 * build-output mode so a large correlated subquery can be streamed as probe. */
	const bool swap_sides = build_left;
	const bool semi_anti_output_right = right_output_semi_or_anti;
	const bool semi_anti_output_on_build = semi_or_anti_join &&
		(build_left != semi_anti_output_right);
	const bool preserve_probe_side =
		(left_outer_join && !swap_sides) || (right_outer_join && swap_sides);
	const pg_yaap::pipeline::HashJoinMatchMode join_mode =
		mark_join ? (join.invert_result && !mark_output_requested
			? pg_yaap::pipeline::HashJoinMatchMode::MARK_FILTER_NOT
			: pg_yaap::pipeline::HashJoinMatchMode::MARK) :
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

	/* Materialize expression equi-join keys (e.g. d_week_seq1 = d_week_seq2 - 53
	 * or substr(s_zip, 1, 2) = substr(ca_zip, 1, 2)) via PipelineProjection on the
	 * respective join input so they execute as O(N) hash equi-joins instead of
	 * cross-products. */
	constexpr size_t kSyntheticJoinKeyTableBase = 0x7F000000u;
	std::vector<std::unique_ptr<BoundFunctionExpression>> synthetic_eq_exprs;
	auto materialize_expr_equi_keys = [&]() {
		auto all_refs_in_side = [](const std::vector<ColumnRef> &refs, const OptimizerNodeTranslation &side) -> bool {
			if (refs.empty())
				return false;
			for (const ColumnRef &ref : refs)
			{
				const ColumnSchema *cs = nullptr;
				if (!LookupRawColumn(ref, side.cols, side.schema, cs) || cs == nullptr)
					return false;
			}
			return true;
		};
		struct PendingSideExpr {
			size_t cond_idx;
			const Expression *expr;
			yaap::ColumnBinding binding{};
			yaap::core::LogicalType type{};
		};
		struct RewriteEntry {
			size_t cond_idx;
			bool has_left_synth = false;
			size_t left_synth_idx = 0;
			yaap::ColumnBinding left_direct_binding{};
			bool has_right_synth = false;
			size_t right_synth_idx = 0;
			yaap::ColumnBinding right_direct_binding{};
		};
		std::vector<PendingSideExpr> left_pending;
		std::vector<PendingSideExpr> right_pending;
		std::vector<RewriteEntry> entries;

		for (size_t i = 0; i < rewritten_join_conditions.size(); ++i)
		{
			Expression *expr = rewritten_join_conditions[i];
			if (expr == nullptr || expr->type != ExpressionType::BOUND_FUNCTION)
				continue;
			auto *fn = static_cast<BoundFunctionExpression *>(expr);
			if (fn->function_name != "=" || fn->children.size() != 2 ||
				fn->children[0] == nullptr || fn->children[1] == nullptr)
				continue;
			const bool lhs_is_col = fn->children[0]->type == ExpressionType::BOUND_COLUMN_REF;
			const bool rhs_is_col = fn->children[1]->type == ExpressionType::BOUND_COLUMN_REF;
			if (lhs_is_col && rhs_is_col)
				continue;
			std::vector<ColumnRef> lhs_refs;
			std::vector<ColumnRef> rhs_refs;
			CollectReferencedColumns(fn->children[0].get(), lhs_refs);
			CollectReferencedColumns(fn->children[1].get(), rhs_refs);
			const Expression *left_expr = nullptr;
			const Expression *right_expr = nullptr;
			if (all_refs_in_side(lhs_refs, left_child) && all_refs_in_side(rhs_refs, right_child))
			{
				left_expr = fn->children[0].get();
				right_expr = fn->children[1].get();
			}
			else if (all_refs_in_side(lhs_refs, right_child) && all_refs_in_side(rhs_refs, left_child))
			{
				left_expr = fn->children[1].get();
				right_expr = fn->children[0].get();
			}
			else
			{
				continue;
			}
			RewriteEntry entry{};
			entry.cond_idx = i;
			if (left_expr->type == ExpressionType::BOUND_COLUMN_REF)
			{
				entry.left_direct_binding = static_cast<const BoundColumnRefExpression *>(left_expr)->binding;
			}
			else
			{
				entry.has_left_synth = true;
				entry.left_synth_idx = left_pending.size();
				left_pending.push_back(PendingSideExpr{i, left_expr, {}});
			}
			if (right_expr->type == ExpressionType::BOUND_COLUMN_REF)
			{
				entry.right_direct_binding = static_cast<const BoundColumnRefExpression *>(right_expr)->binding;
			}
			else
			{
				entry.has_right_synth = true;
				entry.right_synth_idx = right_pending.size();
				right_pending.push_back(PendingSideExpr{i, right_expr, {}});
			}
			entries.push_back(entry);
		}
		if (entries.empty())
			return;

		uint32_t synth_seq = 0;
		const auto &reg = CurrentTypeRegistry();
		auto apply_side = [&](OptimizerNodeTranslation &side, std::vector<PendingSideExpr> &pending) -> bool {
			if (pending.empty())
				return true;
			uint8_t next_slot = NextFreeSlot(side.schema);
			yaap::core::ExprProgram prog;
			std::vector<ColumnRef> new_cols = side.cols;
			std::vector<ColumnSchema> new_schema = side.schema;
			std::vector<yaap::PhysicalOperator::OutputColumn> new_outputs = side.outputs;
			for (PendingSideExpr &p : pending)
			{
				ExprCompileResult comp_res{};
				if (!CompileOptimizerExpr(p.expr, prog, next_slot, &side.outputs,
										  side.cols, side.schema, nullptr,
										  comp_res, false, false))
					return false;
				ColumnSchema mapped{};
				if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
					return false;
				mapped.src_attno = static_cast<int16_t>(comp_res.slot + 1);
				yaap::ColumnBinding binding{yaap::TableIndex{kSyntheticJoinKeyTableBase + synth_seq++}, yaap::ProjectionIndex{0}};
				p.binding = binding;
				p.type = comp_res.type;
				new_cols.push_back(BindingToColumnRef(binding));
				new_schema.push_back(mapped);
				new_outputs.push_back(yaap::PhysicalOperator::OutputColumn{binding, "expr_key", "key", comp_res.type});
			}
			if (!prog.exprs.empty())
			{
				dsa_pointer in_schema_dp = BuildSchemaDescriptorFromColumns(side.schema, state->runtime_dsa);
				dsa_pointer out_schema_dp = BuildSchemaDescriptorFromColumns(new_schema, state->runtime_dsa);
				if (!DsaPointerIsValid(in_schema_dp) || !DsaPointerIsValid(out_schema_dp))
					return false;
				auto proj = std::make_unique<PipelineProjection>(
					in_schema_dp,
					out_schema_dp,
					std::move(prog));
				proj->AddChild(std::move(side.op));
				side.op = std::move(proj);
			}
			side.cols = std::move(new_cols);
			side.schema = std::move(new_schema);
			side.outputs = std::move(new_outputs);
			return true;
		};

		if (!apply_side(left_child, left_pending) || !apply_side(right_child, right_pending))
			return;
		auto resolve_binding_type = [](const OptimizerNodeTranslation &side,
									   const yaap::ColumnBinding &b) -> yaap::core::LogicalType {
			for (const auto &oc : side.outputs)
			{
				if (oc.binding.table_index.index == b.table_index.index &&
					oc.binding.column_index.index == b.column_index.index &&
					oc.logical_type.IsValid())
					return oc.logical_type;
			}
			ColumnRef ref{};
			const ColumnSchema *cs = nullptr;
			if (LookupBindingColumn(b, side.cols, side.schema, ref, cs) && cs != nullptr)
				return SchemaLogicalType(*cs);
			return yaap::core::LogicalType::Invalid();
		};
		for (const RewriteEntry &entry : entries)
		{
			yaap::ColumnBinding lb = entry.has_left_synth ? left_pending[entry.left_synth_idx].binding : entry.left_direct_binding;
			yaap::ColumnBinding rb = entry.has_right_synth ? right_pending[entry.right_synth_idx].binding : entry.right_direct_binding;
			yaap::core::LogicalType lhs_lt = entry.has_left_synth
				? left_pending[entry.left_synth_idx].type
				: resolve_binding_type(left_child, lb);
			yaap::core::LogicalType rhs_lt = entry.has_right_synth
				? right_pending[entry.right_synth_idx].type
				: resolve_binding_type(right_child, rb);
			auto eq = std::make_unique<BoundFunctionExpression>("=");
			eq->return_type = yaap::core::LogicalType::Boolean();
			eq->children.push_back(std::make_unique<BoundColumnRefExpression>(lb, "expr_key", "lhs", lhs_lt));
			eq->children.push_back(std::make_unique<BoundColumnRefExpression>(rb, "expr_key", "rhs", rhs_lt));
			rewritten_join_conditions[entry.cond_idx] = eq.get();
			synthetic_eq_exprs.push_back(std::move(eq));
		}
	};
	materialize_expr_equi_keys();

	/* Widen INT32_INT4 / INT32_DATE / INT32_CHAR join keys to INT64_INT8 when the matching
	 * key on the opposite side is INT64_INT8 (e.g., MIN(EventDate) = EventDate). */
	auto widen_int32_join_keys = [&]() {
		std::vector<size_t> widen_left_indices;
		std::vector<size_t> widen_right_indices;
		std::function<void(const Expression *)> scan_eq = [&](const Expression *expr) {
			if (expr == nullptr)
				return;
			if (expr->type == ExpressionType::BOUND_CONJUNCTION)
			{
				const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
				if (conj->conjunction_kind == yaap::ConjunctionKind::AND)
					for (const auto &ch : conj->children)
						scan_eq(ch.get());
				return;
			}
			if (expr->type != ExpressionType::BOUND_FUNCTION)
				return;
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->function_name != "=" || fn->children.size() != 2)
				return;
			const auto *lhs = dynamic_cast<const BoundColumnRefExpression *>(fn->children[0].get());
			const auto *rhs = dynamic_cast<const BoundColumnRefExpression *>(fn->children[1].get());
			if (lhs == nullptr || rhs == nullptr)
				return;
			ColumnRef lr{}, rr{};
			const ColumnSchema *ls = nullptr;
			const ColumnSchema *rs = nullptr;
			bool lhs_on_left = LookupNamedExprInputColumn(lhs, &left_child.outputs, left_child.cols, left_child.schema, lr, ls);
			bool rhs_on_right = LookupNamedExprInputColumn(rhs, &right_child.outputs, right_child.cols, right_child.schema, rr, rs);
			if (!(lhs_on_left && rhs_on_right))
			{
				lhs_on_left = LookupNamedExprInputColumn(rhs, &left_child.outputs, left_child.cols, left_child.schema, lr, ls);
				rhs_on_right = LookupNamedExprInputColumn(lhs, &right_child.outputs, right_child.cols, right_child.schema, rr, rs);
			}
			if (!(lhs_on_left && rhs_on_right && ls != nullptr && rs != nullptr))
				return;
			if (ls->decode_kind == rs->decode_kind)
				return;
			auto is_int32_widenable = [](const ColumnSchema *a, const ColumnSchema *b) {
				if (b->decode_kind != ColumnDecodeKind::INT64_INT8)
					return false;
				const bool b_is_date =
					(b->logical_type.id == yaap::core::LogicalTypeId::DATE || b->type_oid == DATEOID);
				const bool b_is_ts =
					(b->logical_type.id == yaap::core::LogicalTypeId::TIMESTAMP ||
					 b->logical_type.id == yaap::core::LogicalTypeId::TIMESTAMPTZ ||
					 b->type_oid == TIMESTAMPOID || b->type_oid == TIMESTAMPTZOID);
				if (a->decode_kind == ColumnDecodeKind::INT32_DATE && b_is_date)
					return true;
				if (a->decode_kind == ColumnDecodeKind::INT32_CHAR && b->logical_type.IsSingleByteChar())
					return true;
				if (a->decode_kind == ColumnDecodeKind::INT32_INT4 && !b_is_date && !b_is_ts)
					return true;
				return false;
			};
			if (is_int32_widenable(ls, rs))
			{
				for (size_t i = 0; i < left_child.cols.size(); ++i)
					if (SameColumnRef(left_child.cols[i], lr))
					{
						if (std::find(widen_left_indices.begin(), widen_left_indices.end(), i) == widen_left_indices.end())
							widen_left_indices.push_back(i);
						break;
					}
			}
			else if (is_int32_widenable(rs, ls))
			{
				for (size_t i = 0; i < right_child.cols.size(); ++i)
					if (SameColumnRef(right_child.cols[i], rr))
					{
						if (std::find(widen_right_indices.begin(), widen_right_indices.end(), i) == widen_right_indices.end())
							widen_right_indices.push_back(i);
						break;
					}
			}
		};
		for (Expression *expr : rewritten_join_conditions)
			scan_eq(expr);

		auto apply_widen = [&](OptimizerNodeTranslation &side, const std::vector<size_t> &indices) {
			if (indices.empty())
				return;
			uint8_t next_slot = NextFreeSlot(side.schema);
			yaap::core::ExprProgram prog;
			std::vector<ColumnSchema> new_schema = side.schema;
			const auto &reg = CurrentTypeRegistry();
			for (size_t idx : indices)
			{
				if (next_slot >= kDataChunkMaxSlots)
					return;
				const uint8_t dst_slot = next_slot++;
				const uint16_t first = static_cast<uint16_t>(prog.steps.size());
				const yaap::core::LogicalType src_lt = SchemaLogicalType(side.schema[idx]);
				const yaap::core::StepOperand src_op{
					side.schema[idx].chunk_slot, yaap::core::BatchVectorBank::INT32, 0, 0, src_lt};
				const bool keep_logical =
					(src_lt.id == yaap::core::LogicalTypeId::DATE ||
					 src_lt.IsSingleByteChar());
				const yaap::core::LogicalType dst_lt = keep_logical
					? src_lt
					: yaap::core::LogicalType::Bigint();
				const yaap::core::StepOperand dst_op{
					dst_slot, yaap::core::BatchVectorBank::INT64, 0, 0, dst_lt};
				yaap::core::SerializedExprStep step{};
				if (src_lt.id == yaap::core::LogicalTypeId::UINTEGER)
				{
					const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
						yaap::core::NativeKernelId::kCastIntToInt,
						"cast",
						{yaap::core::LogicalTypeId::UINTEGER},
						yaap::core::LogicalTypeId::BIGINT);
					step.kind = yaap::core::StepKind::CALL_SCALAR;
					step.func_binding_idx = prog.AddFuncBinding(bf);
					step.out = dst_op;
					step.op_param = bf.op_param;
				}
				else
				{
					step.kind = yaap::core::StepKind::COPY_SLOT;
					step.out = dst_op;
				}
				std::vector<yaap::core::StepOperand> args{src_op};
				prog.AppendStep(step, &args);
				prog.exprs.push_back(yaap::core::BoundExprDesc{first, 1, dst_slot, 0, 0});

				if (!keep_logical)
				{
					ColumnSchema widened_cs{};
					if (MapLogicalTypeToColumnSchema(
							dst_lt, reg, dst_slot, new_schema[idx].src_attno, widened_cs))
						new_schema[idx] = widened_cs;
				}
				else
				{
					new_schema[idx].decode_kind = ColumnDecodeKind::INT64_INT8;
					new_schema[idx].chunk_slot = dst_slot;
				}
			}
			dsa_pointer in_schema_dp = BuildSchemaDescriptorFromColumns(side.schema, state->runtime_dsa);
			dsa_pointer out_schema_dp = BuildSchemaDescriptorFromColumns(new_schema, state->runtime_dsa);
			if (!DsaPointerIsValid(in_schema_dp) || !DsaPointerIsValid(out_schema_dp))
				return;
			auto proj = std::make_unique<PipelineProjection>(
				in_schema_dp,
				out_schema_dp,
				std::move(prog));
			proj->AddChild(std::move(side.op));
			side.op = std::move(proj);
			side.schema = std::move(new_schema);
		};
		apply_widen(left_child, widen_left_indices);
		apply_widen(right_child, widen_right_indices);
	};
	widen_int32_join_keys();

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
	if (mark_join && (left_keys.size() != 1 || right_keys.size() != 1 || !residuals.empty()))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: MARK hash join requires one equality key and no residual predicates");
		return false;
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
	const bool residual_only_semi_anti_join =
		semi_or_anti_join &&
		left_keys.empty() &&
		right_keys.empty() &&
		!residuals.empty();
	if ((!scalar_residual_join && !scalar_zero_key_join && !residual_only_semi_anti_join && left_keys.empty()) ||
		left_keys.size() != right_keys.size())
	{
		if (pg_yaap_trace_hooks)
		{
			for (size_t i = 0; i < left_child.cols.size(); ++i)
				elog(LOG,
					 "pg_yaap: optimizer hash join left_col[%zu]=(%u,%d)",
					 i,
					 left_child.cols[i].varno,
					 left_child.cols[i].attno);
			for (size_t i = 0; i < right_child.cols.size(); ++i)
				elog(LOG,
					 "pg_yaap: optimizer hash join right_col[%zu]=(%u,%d)",
					 i,
					 right_child.cols[i].varno,
					 right_child.cols[i].attno);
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
	if (!synthetic_eq_exprs.empty())
	{
		raw_output_cols.erase(
			std::remove_if(raw_output_cols.begin(), raw_output_cols.end(),
				[&](const ColumnRef &ref) {
					return ref.varno >= static_cast<Index>(kSyntheticJoinKeyTableBase + 1);
				}),
			raw_output_cols.end());
	}
	if (pg_yaap_trace_hooks && scalar_delim_join)
	{
		elog(LOG,
			 "pg_yaap: scalar delim join probe_cols=%zu build_cols=%zu raw_output_cols=%zu required_output_cols=%zu",
			 probe_cols.size(),
			 build_cols.size(),
			 raw_output_cols.size(),
			 required_output_cols != nullptr ? required_output_cols->size() : 0);
		for (size_t i = 0; i < raw_output_cols.size(); ++i)
			elog(LOG,
				 "pg_yaap: scalar delim join raw_output_col[%zu]=(%u,%d)",
				 i,
				 raw_output_cols[i].varno,
				 raw_output_cols[i].attno);
		if (required_output_cols != nullptr)
		{
			for (size_t i = 0; i < required_output_cols->size(); ++i)
				elog(LOG,
					 "pg_yaap: scalar delim join required_output_col[%zu]=(%u,%d)",
					 i,
					 (*required_output_cols)[i].varno,
					 (*required_output_cols)[i].attno);
		}
	}
	std::vector<ColumnRef> requested_output_cols;
	if (scalar_delim_join || semi_or_anti_join)
		requested_output_cols = raw_output_cols;
	else
	{
		FilterRequestedColumns(raw_output_cols, required_output_cols, requested_output_cols);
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
	if (!synthetic_eq_exprs.empty())
	{
		raw_output_bindings.erase(
			std::remove_if(raw_output_bindings.begin(), raw_output_bindings.end(),
				[&](const yaap::PhysicalOperator::OutputColumn &out_col) {
					return out_col.binding.table_index.index >= kSyntheticJoinKeyTableBase;
				}),
			raw_output_bindings.end());
	}
	TupleDataLayout probe_key_layout;
	TupleDataLayout build_key_layout;
	TupleDataLayout probe_payload_layout;
	TupleDataLayout build_payload_layout;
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

	std::vector<HashJoinFilterInputDesc> filter_inputs;
	std::vector<FilterExprDesc> filter_exprs;
	std::vector<FilterStep> filter_steps;
	std::vector<char> filter_string_consts;
	uint16_t filter_bool_regs = 0;
	std::vector<Expression *> deferred_post_join_filters;
	if (!LowerJoinFilters(residuals,
						  probe_source_op,
						  build_source_op,
						  &probe_outputs,
						  probe_cols, probe_schema,
						  &build_outputs,
						  build_cols, build_schema,
						  filter_inputs, filter_exprs, filter_steps, filter_string_consts, filter_bool_regs))
	{
		if (join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER && !residuals.empty())
		{
			filter_inputs.clear();
			filter_exprs.clear();
			filter_steps.clear();
			filter_string_consts.clear();
			filter_bool_regs = 0;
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
					if (SameColumnRef(req, rref)) { present = true; break; }
				if (present)
					continue;
				for (const ColumnRef &raw : raw_output_cols)
				{
					if (SameColumnRef(raw, rref))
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
			 "pg_yaap: scalar residual filter counts inputs=%zu exprs=%zu steps=%zu bool_regs=%u residuals=%zu",
			 filter_inputs.size(),
			 filter_exprs.size(),
			 filter_steps.size(),
			 filter_bool_regs,
			 residuals.size());

	for (const ColumnRef &candidate : build_cols)
	{
		for (const ColumnRef &requested_ref : requested_output_cols)
		{
			if (SameColumnRef(candidate, requested_ref))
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
	build_payload_schema = &build_payload_schema_storage;

	dsa_pointer left_schema_dp = BuildSchemaDescriptorFromColumns(probe_schema, state->runtime_dsa);
	dsa_pointer right_schema_dp = BuildSchemaDescriptorFromColumns(*build_payload_schema, state->runtime_dsa);
	dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(output_schema, state->runtime_dsa);
	dsa_pointer left_key_layout_dp = SerializeTupleDataLayout(probe_key_layout, state->runtime_dsa);
	dsa_pointer right_key_layout_dp = SerializeTupleDataLayout(build_key_layout, state->runtime_dsa);
	dsa_pointer left_payload_layout_dp = SerializeTupleDataLayout(probe_payload_layout, state->runtime_dsa);
	dsa_pointer right_payload_layout_dp = SerializeTupleDataLayout(build_payload_layout, state->runtime_dsa);
	dsa_pointer output_columns_dp = BuildFilterArray(state->runtime_dsa, output_mappings.data(), sizeof(HashJoinOutputColumnDesc), output_mappings.size());
	dsa_pointer filter_inputs_dp = BuildFilterArray(state->runtime_dsa, filter_inputs.data(), sizeof(HashJoinFilterInputDesc), filter_inputs.size());
	dsa_pointer filter_exprs_dp = BuildFilterArray(state->runtime_dsa, filter_exprs.data(), sizeof(FilterExprDesc), filter_exprs.size());
	dsa_pointer filter_steps_dp = BuildFilterArray(state->runtime_dsa, filter_steps.data(), sizeof(FilterStep), filter_steps.size());
	dsa_pointer filter_string_consts_dp = BuildCharArray(state->runtime_dsa, filter_string_consts);
	if (!DsaPointerIsValid(left_schema_dp) || !DsaPointerIsValid(right_schema_dp) ||
		!DsaPointerIsValid(output_schema_dp) || !DsaPointerIsValid(left_key_layout_dp) ||
		!DsaPointerIsValid(right_key_layout_dp) || !DsaPointerIsValid(left_payload_layout_dp) ||
		!DsaPointerIsValid(right_payload_layout_dp) || !DsaPointerIsValid(output_columns_dp))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: optimizer hash join rejected: DSA publish failed left_schema=%d right_schema=%d output_schema=%d left_key=%d right_key=%d left_payload=%d right_payload=%d output_cols=%d output_mappings=%zu output_schema_cols=%zu",
				 DsaPointerIsValid(left_schema_dp) ? 1 : 0,
				 DsaPointerIsValid(right_schema_dp) ? 1 : 0,
				 DsaPointerIsValid(output_schema_dp) ? 1 : 0,
				 DsaPointerIsValid(left_key_layout_dp) ? 1 : 0,
				 DsaPointerIsValid(right_key_layout_dp) ? 1 : 0,
				 DsaPointerIsValid(left_payload_layout_dp) ? 1 : 0,
				 DsaPointerIsValid(right_payload_layout_dp) ? 1 : 0,
				 DsaPointerIsValid(output_columns_dp) ? 1 : 0,
				 output_mappings.size(),
				 output_schema.size());
		return false;
	}

	auto join_op = std::make_unique<pg_yaap::pipeline::PhysicalHashJoin>(
		left_schema_dp,
		right_schema_dp,
		output_schema_dp,
		left_key_layout_dp,
		right_key_layout_dp,
		left_payload_layout_dp,
		right_payload_layout_dp,
		output_columns_dp,
		static_cast<uint16_t>(output_mappings.size()),
		filter_inputs_dp,
		filter_exprs_dp,
		filter_steps_dp,
		filter_string_consts_dp,
		static_cast<uint16_t>(filter_inputs.size()),
		static_cast<uint16_t>(filter_exprs.size()),
		static_cast<uint16_t>(filter_steps.size()),
		filter_bool_regs,
		join_mode,
		static_cast<uint32_t>(filter_string_consts.size()),
		InvalidDsaPointer,
		static_cast<uint16_t>(probe_keys.size()),
		static_cast<uint16_t>(build_keys.size()),
		EstimateHashJoinBuildRows(swap_sides ? left_rows : right_rows));
	join_op->set_null_keys_match(join.null_keys_match);
	if (swap_sides)
	{
		join_op->AddChild(std::move(right_child.op));
		join_op->AddChild(std::move(left_child.op));
	}
	else
	{
		join_op->AddChild(std::move(left_child.op));
		join_op->AddChild(std::move(right_child.op));
	}

	/* Push a runtime Bloom + Min/Max filter from build key #0 to the probe-side
	 * PhysicalSeqScan whenever join semantics allow dropping unmatched probe rows. */
	const bool runtime_filter_safe_mode =
		!join.null_keys_match && (
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::INNER ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::SEMI ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::BUILD_SEMI ||
		join_mode == pg_yaap::pipeline::HashJoinMatchMode::BUILD_ANTI);
	if (runtime_filter_safe_mode &&
		!probe_keys.empty() && !build_keys.empty() &&
		probe_key_layout.column_count >= 1 && build_key_layout.column_count >= 1 &&
		probe_key_layout.columns[0].kind == build_key_layout.columns[0].kind)
	{
		const ColumnSchema *probe_key_col = nullptr;
		const ColumnSchema *build_key_col = nullptr;
		if (LookupRawColumn(probe_keys[0], probe_cols, probe_schema, probe_key_col) &&
			LookupRawColumn(build_keys[0], build_cols, build_schema, build_key_col) &&
			probe_key_col != nullptr && build_key_col != nullptr &&
			probe_key_col->decode_kind == build_key_col->decode_kind &&
			(probe_key_col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
			 probe_key_col->decode_kind == ColumnDecodeKind::INT32_DATE ||
			 probe_key_col->decode_kind == ColumnDecodeKind::INT64_INT8))
		{
			const PhysicalOperator *opt_cur = probe_source_op;
			PipelineOperator *pipe_cur = join_op->children()[0].get();
			ColumnRef key_ref = probe_keys[0];
			while (opt_cur != nullptr && pipe_cur != nullptr)
			{
				if (opt_cur->type == PhysicalOperatorType::TABLE_SCAN &&
					pipe_cur->type() == pg_yaap::pipeline::PhysicalOperatorType::SEQ_SCAN)
				{
					const auto *opt_scan = static_cast<const PhysicalTableScan *>(opt_cur);
					auto *pipe_scan = static_cast<PipelineSeqScan *>(pipe_cur);
					if (pipe_scan->relid() == opt_scan->relid &&
						key_ref.varno == static_cast<Index>(opt_scan->table_index.index + 1) &&
						key_ref.attno >= 1)
					{
						dsa_pointer rf_dp = dsa_allocate_extended(
							state->runtime_dsa,
							sizeof(pg_yaap::pipeline::HashJoinRuntimeFilter),
							DSA_ALLOC_ZERO | DSA_ALLOC_NO_OOM);
						if (DsaPointerIsValid(rf_dp))
						{
							auto *rf = static_cast<pg_yaap::pipeline::HashJoinRuntimeFilter *>(
								dsa_get_address(state->runtime_dsa, rf_dp));
							SpinLockInit(&rf->mutex);
							pg_atomic_init_u32(&rf->ready, 0);
							rf->key_is_int64 = (probe_key_col->decode_kind == ColumnDecodeKind::INT64_INT8) ? 1 : 0;
							rf->estimated_rows = swap_sides ? left_rows : right_rows;
							rf->min_val = INT64_MAX;
							rf->max_val = INT64_MIN;
							rf->words_dp = InvalidDsaPointer;
							pg_yaap::pipeline::SeqScanRuntimeFilterDesc desc{};
							desc.filter_dp = rf_dp;
							desc.attno = static_cast<uint16_t>(key_ref.attno);
							desc.decode_kind = probe_key_col->decode_kind;
							if (pipe_scan->AttachRuntimeFilter(desc))
							{
								join_op->SetRuntimeFilter(rf_dp);
								if (pg_yaap_trace_hooks)
									elog(LOG,
										 "pg_yaap: attached runtime filter relid=%u attno=%u est_rows=%llu mode=%d",
										 pipe_scan->relid(),
										 static_cast<unsigned>(desc.attno),
										 static_cast<unsigned long long>(rf->estimated_rows),
										 static_cast<int>(join_mode));
							}
							else
								dsa_free(state->runtime_dsa, rf_dp);
						}
					}
					break;
				}
				if (opt_cur->type == PhysicalOperatorType::FILTER && opt_cur->children.size() == 1)
				{
					if (pipe_cur->type() == pg_yaap::pipeline::PhysicalOperatorType::FILTER &&
						!pipe_cur->children().empty())
						pipe_cur = pipe_cur->children()[0].get();
					opt_cur = opt_cur->children[0].get();
					continue;
				}
				if (opt_cur->type == PhysicalOperatorType::PROJECTION && opt_cur->children.size() == 1)
				{
					const auto *opt_proj = static_cast<const PhysicalProjection *>(opt_cur);
					if (key_ref.varno == static_cast<Index>(opt_proj->table_index.index + 1))
					{
						if (key_ref.attno < 1 ||
							static_cast<size_t>(key_ref.attno) > opt_proj->select_list.size())
							break;
						const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(
							opt_proj->select_list[static_cast<size_t>(key_ref.attno - 1)]);
						if (cr == nullptr)
							break;
						key_ref = BindingToColumnRef(cr->binding);
					}
					if (pipe_cur->type() == pg_yaap::pipeline::PhysicalOperatorType::PROJECTION &&
						!pipe_cur->children().empty())
						pipe_cur = pipe_cur->children()[0].get();
					opt_cur = opt_cur->children[0].get();
					continue;
				}
				if (opt_cur->type == PhysicalOperatorType::HASH_JOIN &&
					opt_cur->children.size() == 2 &&
					pipe_cur->type() == pg_yaap::pipeline::PhysicalOperatorType::HASH_JOIN &&
					pipe_cur->children().size() == 2)
				{
					const auto *inner_pipe_join = static_cast<const PipelineHashJoin *>(pipe_cur);
					if (inner_pipe_join->join_mode() != pg_yaap::pipeline::HashJoinMatchMode::INNER &&
						inner_pipe_join->join_mode() != pg_yaap::pipeline::HashJoinMatchMode::SEMI)
						break;
					const auto *inner_opt_join = static_cast<const PhysicalHashJoin *>(opt_cur);
					opt_cur = inner_opt_join->build_left
						? inner_opt_join->children[1].get()
						: inner_opt_join->children[0].get();
					pipe_cur = pipe_cur->children()[0].get();
					continue;
				}
				break;
			}
		}
	}

	std::vector<ColumnRef> parent_facing_cols =
		BuildParentFacingOutputCols(requested_output_cols, required_output_cols);
	out.op = std::move(join_op);
	out.cols = std::move(parent_facing_cols);
	out.schema = std::move(output_schema);
	out.outputs = std::move(output_bindings);
	out.final_sort_keys.clear();
	out.limit_count = 0;
	out.estimated_groups = 0;
	if (!deferred_post_join_filters.empty())
	{
		if (!ApplyProjectionBackedFilters(std::move(out), deferred_post_join_filters, state, out))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer hash join rejected: deferred post-join filter lowering failed (%zu residuals)",
					 deferred_post_join_filters.size());
			return false;
		}
	}
	return true;
}

bool
TranslateCrossProductNode(const PhysicalCrossProduct &join,
						  QueryDesc *queryDesc,
						  PgYaapQueryState *state,
						  const std::vector<ColumnRef> *required_output_cols,
						  OptimizerNodeTranslation &out)
{
	(void) queryDesc;
	if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr ||
		state == nullptr || state->runtime_dsa == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer cross product rejected: invalid children/state");
		return false;
	}

	std::vector<ColumnRef> left_required_cols;
	std::vector<ColumnRef> right_required_cols;
	if (required_output_cols != nullptr)
	{
		for (const ColumnRef &ref : *required_output_cols)
		{
			AppendUniqueColumnRef(ref, left_required_cols);
			AppendUniqueColumnRef(ref, right_required_cols);
		}
	}
	else
	{
		for (const auto &output : join.outputs)
		{
			ColumnRef ref = BindingToColumnRef(output.binding);
			AppendUniqueColumnRef(ref, left_required_cols);
			AppendUniqueColumnRef(ref, right_required_cols);
		}
	}

	OptimizerNodeTranslation left_child;
	OptimizerNodeTranslation right_child;
	if (!TranslateOptimizerNode(*join.children[0],
			queryDesc,
			state,
			left_required_cols.empty() ? nullptr : &left_required_cols,
			left_child) ||
		!TranslateOptimizerNode(*join.children[1],
			queryDesc,
			state,
			right_required_cols.empty() ? nullptr : &right_required_cols,
			right_child) ||
		left_child.op == nullptr || right_child.op == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer cross product rejected: child translation failed");
		return false;
	}

	std::vector<ColumnRef> raw_output_cols = left_child.cols;
	raw_output_cols.insert(raw_output_cols.end(), right_child.cols.begin(), right_child.cols.end());
	std::vector<yaap::PhysicalOperator::OutputColumn> raw_output_bindings = left_child.outputs;
	raw_output_bindings.insert(raw_output_bindings.end(), right_child.outputs.begin(), right_child.outputs.end());

	std::vector<ColumnRef> output_cols;
	FilterRequestedColumns(raw_output_cols, required_output_cols, output_cols);
	if (output_cols.empty())
		output_cols = raw_output_cols;

	TupleDataLayout right_layout;
	if (!BuildColumnOnlyLayout(right_child.schema, right_layout))
		return false;

	std::vector<HashJoinOutputColumnDesc> output_mappings;
	std::vector<ColumnSchema> output_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> output_bindings;
	if (!BuildHashJoinOutputMappings(output_cols,
			left_child.cols,
			left_child.schema,
			right_child.cols,
			right_child.schema,
			output_mappings,
			output_schema))
		return false;
	if (output_mappings.empty())
		return false;
	if (!BuildOrderedOutputBindingsForRefs(output_cols, raw_output_cols, raw_output_bindings, output_bindings))
		output_bindings = join.outputs;

	dsa_pointer left_input_schema_dp = BuildSchemaDescriptorFromColumns(left_child.schema, state->runtime_dsa);
	dsa_pointer right_input_schema_dp = BuildSchemaDescriptorFromColumns(right_child.schema, state->runtime_dsa);
	dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(output_schema, state->runtime_dsa);
	dsa_pointer right_layout_dp = SerializeTupleDataLayout(right_layout, state->runtime_dsa);
	dsa_pointer output_columns_dp = BuildFilterArray(state->runtime_dsa,
		output_mappings.data(),
		sizeof(HashJoinOutputColumnDesc),
		output_mappings.size());
	auto cross_product_op = std::make_unique<PipelineCrossProduct>(
		left_input_schema_dp,
		right_input_schema_dp,
		output_schema_dp,
		right_layout_dp,
		output_columns_dp,
		static_cast<uint16_t>(output_mappings.size()),
		InvalidDsaPointer,
		EstimateHashJoinBuildRows(join.children[1]->estimated_cardinality));
	cross_product_op->AddChild(std::move(left_child.op));
	cross_product_op->AddChild(std::move(right_child.op));

	out.op = std::move(cross_product_op);
	out.cols = BuildParentFacingOutputCols(output_cols, required_output_cols);
	out.schema = std::move(output_schema);
	out.outputs = std::move(output_bindings);
	out.final_sort_keys.clear();
	out.limit_count = 0;
	out.estimated_groups = 0;
	return true;
}

bool
BuildAllProjectionColumnRefs(const PhysicalProjection &projection,
							 const PhysicalTableScan &scan,
							 std::vector<ColumnRef> &out_cols)
{
	out_cols.clear();
	for (Expression *expr : projection.select_list)
	{
		const auto *colref = dynamic_cast<const BoundColumnRefExpression *>(expr);
		if (colref == nullptr || colref->binding.table_index.index != scan.table_index.index)
			return false;
		out_cols.push_back(BindingToColumnRef(colref->binding));
	}
	return !out_cols.empty();
}

bool
ExtractScanShape(const PhysicalOperator &op,
				 const PhysicalTableScan *&out_scan,
				 std::vector<ColumnRef> &out_cols)
{
	out_scan = nullptr;
	switch (op.type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
			out_scan = static_cast<const PhysicalTableScan *>(&op);
			return BuildProjectedTableColumnRefs(out_scan->relid,
												 static_cast<Index>(out_scan->table_index.index + 1),
												 out_scan->projected_columns,
												 out_cols);
		case PhysicalOperatorType::PROJECTION:
		{
			const auto &projection = static_cast<const PhysicalProjection &>(op);
			if (projection.children.size() != 1 || projection.children[0] == nullptr ||
				projection.children[0]->type != PhysicalOperatorType::TABLE_SCAN)
				return false;
			out_scan = static_cast<const PhysicalTableScan *>(projection.children[0].get());
			return BuildAllProjectionColumnRefs(projection, *out_scan, out_cols);
		}
		default:
			return false;
	}
}

}  // namespace pg_yaap::optimizer_translator_detail
