#include "compiler/pipeline_compiler_internal.hpp"

#include <algorithm>
#include <limits>

namespace pg_yaap::compiler_detail {

static bool
MapWindowFuncKind(yaap::WindowFunctionKind kind, pg_yaap::pipeline::WindowFuncKind &out_kind) noexcept
{
	switch (kind)
	{
		case yaap::WindowFunctionKind::ROW_NUMBER:   out_kind = pg_yaap::pipeline::WindowFuncKind::ROW_NUMBER; return true;
		case yaap::WindowFunctionKind::RANK:         out_kind = pg_yaap::pipeline::WindowFuncKind::RANK; return true;
		case yaap::WindowFunctionKind::DENSE_RANK:   out_kind = pg_yaap::pipeline::WindowFuncKind::DENSE_RANK; return true;
		case yaap::WindowFunctionKind::LAG:          out_kind = pg_yaap::pipeline::WindowFuncKind::LAG; return true;
		case yaap::WindowFunctionKind::LEAD:         out_kind = pg_yaap::pipeline::WindowFuncKind::LEAD; return true;
		case yaap::WindowFunctionKind::SUM:          out_kind = pg_yaap::pipeline::WindowFuncKind::SUM; return true;
		case yaap::WindowFunctionKind::COUNT:
		case yaap::WindowFunctionKind::COUNT_STAR:   out_kind = pg_yaap::pipeline::WindowFuncKind::COUNT; return true;
		case yaap::WindowFunctionKind::AVG:          out_kind = pg_yaap::pipeline::WindowFuncKind::AVG; return true;
		case yaap::WindowFunctionKind::MIN:          out_kind = pg_yaap::pipeline::WindowFuncKind::MIN; return true;
		case yaap::WindowFunctionKind::MAX:          out_kind = pg_yaap::pipeline::WindowFuncKind::MAX; return true;
		case yaap::WindowFunctionKind::FIRST_VALUE:  out_kind = pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE; return true;
		case yaap::WindowFunctionKind::LAST_VALUE:   out_kind = pg_yaap::pipeline::WindowFuncKind::LAST_VALUE; return true;
		case yaap::WindowFunctionKind::NTH_VALUE:    out_kind = pg_yaap::pipeline::WindowFuncKind::NTH_VALUE; return true;
		case yaap::WindowFunctionKind::NTILE:        out_kind = pg_yaap::pipeline::WindowFuncKind::NTILE; return true;
		case yaap::WindowFunctionKind::PERCENT_RANK: out_kind = pg_yaap::pipeline::WindowFuncKind::PERCENT_RANK; return true;
		case yaap::WindowFunctionKind::CUME_DIST:    out_kind = pg_yaap::pipeline::WindowFuncKind::CUME_DIST; return true;
		case yaap::WindowFunctionKind::UNKNOWN:      break;
	}
	return false;
}

static bool
MapCanonicalWindowFuncName(const std::string &name, pg_yaap::pipeline::WindowFuncKind &out_kind) noexcept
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
		if (yaap::core::IsBoundCastLikeFunction(fn) && fn->return_type.IsIntegral())
			return ExtractWindowIntConstant(fn->children[0].get(), out_val);
	}
	return false;
}

bool
CompileWindowNode(const PhysicalWindow &window,
				  LoweringContext &lctx,
				  CompiledStream &out)
{
	if (window.children.size() != 1 || window.children[0] == nullptr ||
		lctx.builder == nullptr)
		return false;

	const size_t n_wfuncs = !window.window_exprs.empty()
		? window.window_exprs.size()
		: window.function_names.size();
	if (n_wfuncs == 0)
		return false;

	CompiledStream child;
	if (!CompileOptimizerNode(*window.children[0], lctx, child) || !child.valid())
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer window rejected: child translation failed");
		return false;
	}

	/*
	 * Derive pass-through child outputs directly from PhysicalWindow::outputs,
	 * and buffer in the Window TDC layout only:
	 *   1. pass-through child columns exposed in window.outputs, plus
	 *   2. direct child column references in partitions / orders / window_exprs.
	 * Raw child columns consumed exclusively by window.pre_projections are
	 * evaluated in the streaming pre-projection mid-op ahead of the breaker and
	 * do not enter the Window TDC layout.
	 */
	std::vector<ColumnRef> out_child_cols;
	std::vector<ColumnSchema> out_child_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> out_child_outputs;
	if (window.outputs.empty())
	{
		out_child_cols = child.cols;
		out_child_schema = child.schema;
		out_child_outputs = child.outputs;
	}
	else
	{
		auto is_pass_through = [&](const ColumnRef &b) {
			for (const auto &oc : window.outputs)
			{
				if (oc.binding.table_index != window.table_index && oc.binding == b)
					return true;
			}
			return false;
		};
		for (size_t i = 0; i < child.cols.size() && i < child.schema.size(); ++i)
		{
			if (is_pass_through(child.cols[i]))
			{
				out_child_cols.push_back(child.cols[i]);
				out_child_schema.push_back(child.schema[i]);
				if (i < child.outputs.size())
					out_child_outputs.push_back(child.outputs[i]);
			}
		}
	}

	std::vector<ColumnRef> kept_child_cols = out_child_cols;
	std::vector<ColumnSchema> kept_child_schema = out_child_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> kept_child_outputs = out_child_outputs;
	auto add_direct_child_ref = [&](const Expression *expr) {
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr);
		if (col_expr == nullptr)
			return;
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!((LookupNamedExprInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, col) && col != nullptr) ||
		      (LookupBindingColumn(col_expr->binding, child.cols, child.schema, ref, col) && col != nullptr)))
			return;
		for (const auto &existing : kept_child_cols)
		{
			if (existing == ref)
				return;
		}
		for (size_t i = 0; i < child.cols.size() && i < child.schema.size(); ++i)
		{
			if (child.cols[i] == ref)
			{
				kept_child_cols.push_back(child.cols[i]);
				kept_child_schema.push_back(child.schema[i]);
				if (i < child.outputs.size())
					kept_child_outputs.push_back(child.outputs[i]);
				return;
			}
		}
	};
	for (const Expression *p : window.partitions)
		add_direct_child_ref(p);
	for (const Expression *o : window.orders)
		add_direct_child_ref(o);
	for (const auto &we : window.window_exprs)
	{
		for (const Expression *a : we.args)
			add_direct_child_ref(a);
		add_direct_child_ref(we.filter_expr);
	}

	/*
	 * TupleDataLayout requires >= 1 column (non-zero row_width). When a 0-key,
	 * 0-arg window such as ROW_NUMBER() OVER () passes through zero child
	 * columns and has no pre-projections, retain a single narrowest fixed-width
	 * child column for TDC row framing without buffering wide/string columns.
	 */
	if (kept_child_cols.empty() && window.pre_projections.empty() &&
	    !child.cols.empty() && !child.schema.empty())
	{
		auto phys_width_rank = [](yaap::core::PhysicalType pt) noexcept -> int {
			switch (pt)
			{
				case yaap::core::PhysicalType::BOOL:
				case yaap::core::PhysicalType::INT8:    return 1;
				case yaap::core::PhysicalType::INT16:   return 2;
				case yaap::core::PhysicalType::INT32:
				case yaap::core::PhysicalType::UINT32:
				case yaap::core::PhysicalType::FLOAT32: return 4;
				case yaap::core::PhysicalType::INT64:
				case yaap::core::PhysicalType::FLOAT64: return 8;
				case yaap::core::PhysicalType::INT128:  return 16;
				case yaap::core::PhysicalType::STRING:  return 1000;
				default:                                return 500;
			}
		};
		size_t best_idx = 0;
		int best_rank = phys_width_rank(child.schema[0].storage_phys);
		for (size_t i = 1; i < child.cols.size() && i < child.schema.size(); ++i)
		{
			const int r = phys_width_rank(child.schema[i].storage_phys);
			if (r < best_rank)
			{
				best_rank = r;
				best_idx = i;
			}
		}
		kept_child_cols.push_back(child.cols[best_idx]);
		kept_child_schema.push_back(child.schema[best_idx]);
		if (best_idx < child.outputs.size())
			kept_child_outputs.push_back(child.outputs[best_idx]);
	}

	std::vector<ColumnRef> effective_cols = kept_child_cols;
	std::vector<ColumnSchema> effective_schema = kept_child_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> effective_outputs = kept_child_outputs;
	yaap::core::ExprProgram project_prog;
	std::vector<MaterializedOptExpr> materialized_exprs;
	uint16_t next_slot = NextFreeSlot(child.schema);
	const auto &reg = lctx.type_registry;

	for (const auto &pp : window.pre_projections)
	{
		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(pp.expr,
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
			return false;
		if (pp.expr != nullptr && pp.expr->type != ExpressionType::BOUND_COLUMN_REF)
		{
			materialized_exprs.push_back(MaterializedOptExpr{
				pp.expr, comp_res.type, comp_res.phys, comp_res.numeric_scale, comp_res.slot});
		}
		ColumnSchema mapped{};
		if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
			return false;
		effective_cols.push_back(pp.binding);
		effective_schema.push_back(mapped);
		effective_outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			pp.binding, "win_pre", "in", comp_res.type});
	}

	auto ensure_expr_in_layout = [&](Expression *expr, uint16_t &out_layout_idx) -> bool
	{
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr);
		if (col_expr == nullptr)
			return false;
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if ((LookupNamedExprInputColumn(col_expr, &effective_outputs, effective_cols, effective_schema, ref, col) && col != nullptr) ||
			(LookupBindingColumn(col_expr->binding, effective_cols, effective_schema, ref, col) && col != nullptr))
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
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer window rejected: missing column binding (%zu,%zu)",
				 col_expr->binding.table_index.index, col_expr->binding.column_index.index);
		return false;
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
		const bool mapped = (w < window.window_exprs.size() &&
							 window.window_exprs[w].kind != yaap::WindowFunctionKind::UNKNOWN)
			? MapWindowFuncKind(window.window_exprs[w].kind, kind)
			: MapCanonicalWindowFuncName(fname, kind);
		if (!mapped)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer window rejected: unsupported function %s", fname.c_str());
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
			Oid resolved_oid = static_cast<Oid>(pg_yaap::host_ops::PgTypeOidForLogicalType(ok_cs.logical_type));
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
			if (!we.return_type.IsValid())
				return false;
			if (we.frame_mode == yaap::WindowFrameMode::GROUPS && window.orders.empty())
				return false;
			if (we.frame_mode == yaap::WindowFrameMode::GROUPS ||
				we.frame_mode == yaap::WindowFrameMode::ROWS)
			{
				if ((we.frame_start == yaap::WindowFrameBound::OFFSET_PRECEDING ||
					 we.frame_start == yaap::WindowFrameBound::OFFSET_FOLLOWING) &&
					we.start_offset < 0)
					return false;
				if ((we.frame_end == yaap::WindowFrameBound::OFFSET_PRECEDING ||
					 we.frame_end == yaap::WindowFrameBound::OFFSET_FOLLOWING) &&
					we.end_offset < 0)
					return false;
			}
			if (we.frame_mode == yaap::WindowFrameMode::RANGE &&
				(kind == pg_yaap::pipeline::WindowFuncKind::SUM ||
				 kind == pg_yaap::pipeline::WindowFuncKind::COUNT ||
				 kind == pg_yaap::pipeline::WindowFuncKind::AVG ||
				 kind == pg_yaap::pipeline::WindowFuncKind::MIN ||
				 kind == pg_yaap::pipeline::WindowFuncKind::MAX ||
				 kind == pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE ||
				 kind == pg_yaap::pipeline::WindowFuncKind::LAST_VALUE ||
				 kind == pg_yaap::pipeline::WindowFuncKind::NTH_VALUE))
			{
				const bool has_start_off =
					we.frame_start == yaap::WindowFrameBound::OFFSET_PRECEDING ||
					we.frame_start == yaap::WindowFrameBound::OFFSET_FOLLOWING;
				const bool has_end_off =
					we.frame_end == yaap::WindowFrameBound::OFFSET_PRECEDING ||
					we.frame_end == yaap::WindowFrameBound::OFFSET_FOLLOWING;
				if (has_start_off || has_end_off)
				{
					if (window.orders.size() != 1 || window.orders[0] == nullptr)
						return false;
					const yaap::core::LogicalTypeId kid = window.orders[0]->return_type.id;
					auto valid_range_offset = [&](const yaap::WindowRangeOffset &off) noexcept -> bool {
						if (off.is_null || off.is_negative || off.is_nan)
							return false;
						switch (kid)
						{
							case yaap::core::LogicalTypeId::SMALLINT:
							case yaap::core::LogicalTypeId::INTEGER:
							case yaap::core::LogicalTypeId::BIGINT:
								return off.kind == yaap::WindowRangeOffsetKind::INT64;
							case yaap::core::LogicalTypeId::DECIMAL:
								return off.kind == yaap::WindowRangeOffsetKind::DECIMAL_WIDE ||
									   off.kind == yaap::WindowRangeOffsetKind::INT64;
							case yaap::core::LogicalTypeId::REAL:
							case yaap::core::LogicalTypeId::DOUBLE:
								return off.kind == yaap::WindowRangeOffsetKind::FLOAT64;
							case yaap::core::LogicalTypeId::DATE:
							case yaap::core::LogicalTypeId::TIMESTAMP:
							case yaap::core::LogicalTypeId::TIMESTAMPTZ:
							case yaap::core::LogicalTypeId::TIME:
								return off.kind == yaap::WindowRangeOffsetKind::INTERVAL;
							default:
								return false;
						}
					};
					if ((has_start_off && !valid_range_offset(we.start_range_offset)) ||
						(has_end_off && !valid_range_offset(we.end_range_offset)))
						return false;
				}
			}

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
				if (we.args.empty() || we.args[0] == nullptr ||
					!ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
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
					if (we.args[2] == nullptr)
						return false;
					const auto &a0 = we.args[0]->return_type;
					const auto &a2 = we.args[2]->return_type;
					if (a0.id != a2.id ||
						a0.StoragePhysicalType() != a2.StoragePhysicalType() ||
						(a0.id == yaap::core::LogicalTypeId::DECIMAL && a0.scale != a2.scale))
						return false;
					if (!ensure_expr_in_layout(we.args[2], desc.default_col_idx))
						return false;
				}
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::NTH_VALUE)
			{
				if (we.args.size() != 2 || we.args[0] == nullptr || we.args[1] == nullptr ||
					!we.args[1]->return_type.IsIntegral() ||
					!ensure_expr_in_layout(we.args[0], desc.arg_col_idx) ||
					!ensure_expr_in_layout(we.args[1], desc.arg2_col_idx))
					return false;
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE ||
					 kind == pg_yaap::pipeline::WindowFuncKind::LAST_VALUE)
			{
				if (we.args.size() != 1 || we.args[0] == nullptr ||
					!ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
					return false;
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::NTILE)
			{
				if (we.args.size() != 1 || we.args[0] == nullptr ||
					!we.args[0]->return_type.IsIntegral() ||
					!ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
					return false;
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::PERCENT_RANK ||
					 kind == pg_yaap::pipeline::WindowFuncKind::CUME_DIST)
			{
				if (!we.args.empty())
					return false;
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::SUM ||
					 kind == pg_yaap::pipeline::WindowFuncKind::COUNT ||
					 kind == pg_yaap::pipeline::WindowFuncKind::AVG ||
					 kind == pg_yaap::pipeline::WindowFuncKind::MIN ||
					 kind == pg_yaap::pipeline::WindowFuncKind::MAX)
			{
				if (kind == pg_yaap::pipeline::WindowFuncKind::SUM ||
					kind == pg_yaap::pipeline::WindowFuncKind::AVG)
				{
					if (we.args.size() != 1 || we.args[0] == nullptr ||
						((!we.args[0]->return_type.IsIntegral() ||
						  we.args[0]->return_type.id == yaap::core::LogicalTypeId::BOOLEAN ||
						  we.args[0]->return_type.id == yaap::core::LogicalTypeId::TINYINT) &&
						 we.args[0]->return_type.id != yaap::core::LogicalTypeId::UINTEGER &&
						 we.args[0]->return_type.id != yaap::core::LogicalTypeId::DECIMAL &&
						 !we.args[0]->return_type.IsFloatingPoint()))
						return false;
				}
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
				if ((kind != pg_yaap::pipeline::WindowFuncKind::SUM &&
					 kind != pg_yaap::pipeline::WindowFuncKind::COUNT &&
					 kind != pg_yaap::pipeline::WindowFuncKind::AVG &&
					 kind != pg_yaap::pipeline::WindowFuncKind::MIN &&
					 kind != pg_yaap::pipeline::WindowFuncKind::MAX) ||
					we.filter_expr->return_type.id != yaap::core::LogicalTypeId::BOOLEAN)
					return false;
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
		const uint16_t out_slot = next_slot++;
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
			const bool want_varnum =
				(w < window.window_exprs.size() &&
				 window.window_exprs[w].return_type.id == yaap::core::LogicalTypeId::VARNUMERIC) ||
				arg_cs.logical_type.id == yaap::core::LogicalTypeId::VARNUMERIC;
			if (arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT32 ||
				arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT64)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Double(), reg, out_slot, 0, out_cs))
					return false;
			}
			else if (want_varnum)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::VarNumeric(), reg, out_slot, 0, out_cs))
					return false;
			}
			else
			{
				int8_t in_scale = 0;
				const bool is_dec_in = pg_yaap::pipeline::ColumnSchemaIsDecimal(arg_cs);
				if (is_dec_in)
					(void) ColumnNumericScale(arg_cs, in_scale);
				int in_prec = is_dec_in ? static_cast<int>(arg_cs.logical_type.precision) : 0;
				if (is_dec_in && in_prec <= 0)
					in_prec = yaap::core::GetNumericPrecisionFromPackedTypmod(arg_cs.typmod);
				const int32 out_scale = static_cast<int32>(
					yaap::core::ComputeAvgDecimalScale(in_prec, static_cast<int>(in_scale), is_dec_in));
				const uint8_t extra_scale = static_cast<uint8_t>(
					std::max<int32>(0, out_scale - static_cast<int32>(in_scale)));
				desc.avg_extra_scale = extra_scale;
				const yaap::core::LogicalType avg_lt =
					yaap::core::LogicalType::Decimal(38, static_cast<int8_t>(out_scale));
				if (!MapLogicalTypeToColumnSchema(avg_lt, reg, out_slot, 0, out_cs))
					return false;
				out_cs.typmod = MakeNumericTypmod(38, out_scale);
				out_cs.codec.host_type_mod = out_cs.typmod;
			}
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::SUM)
		{
			const ColumnSchema &arg_cs = effective_schema[desc.arg_col_idx];
			const bool want_varnum =
				(w < window.window_exprs.size() &&
				 window.window_exprs[w].return_type.id == yaap::core::LogicalTypeId::VARNUMERIC) ||
				arg_cs.logical_type.id == yaap::core::LogicalTypeId::VARNUMERIC;
			if (want_varnum)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::VarNumeric(), reg, out_slot, 0, out_cs))
					return false;
			}
			else if (arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT64)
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
				out_cs.codec.host_type_mod = out_cs.typmod;
			}
			else if (arg_cs.storage_phys == yaap::core::PhysicalType::INT64)
			{
				const yaap::core::LogicalType sum_lt =
					yaap::core::LogicalType::Decimal(38, 0);
				if (!MapLogicalTypeToColumnSchema(sum_lt, reg, out_slot, 0, out_cs))
					return false;
				out_cs.typmod = MakeNumericTypmod(38, 0);
				out_cs.codec.host_type_mod = out_cs.typmod;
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

	auto &arena = lctx.builder->arena();
	const bool has_win_proj = !project_prog.exprs.empty();
	if (has_win_proj)
	{
		pipeline::OpDescriptor proj_desc{};
		proj_desc.kind = pipeline::OpKind::PROJECTION;
		proj_desc.body.project.program = arena.PackExprProgram(project_prog);
		lctx.builder->AppendMidOp(child.pipeline_id, proj_desc, false);
	}

	TupleDataLayoutSpec input_layout{};
	if (!BuildHashGroupLayout(effective_cols, effective_cols, effective_schema, {}, {}, {}, input_layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&input_layout);
	const yaap::core::RelOffset input_layout_off = PackTupleDataLayout(arena, input_layout);
	const auto part_keys_slice = arena.AppendSlice(part_key_indices.data(), part_key_indices.size());
	const auto order_keys_slice = arena.AppendSlice(order_key_descs.data(), order_key_descs.size());
	const auto wf_descs_slice = arena.AppendSlice(wf_descs.data(), wf_descs.size());
	if (input_layout_off.empty() || wf_descs_slice.empty())
		return false;

	auto arg_matches_order_key = [&](const pg_yaap::pipeline::WindowFuncDesc &wf) -> bool {
		if (wf.arg_col_idx == UINT16_MAX)
			return false;
		const bool is_str = (yaap::core::CanonicalBankType(wf.out_storage_phys) == yaap::core::PhysicalType::STRING);
		for (const auto &ok : order_key_descs)
		{
			if (ok.col_idx == wf.arg_col_idx && (!is_str || ok.collation_oid == wf.arg_collation_oid))
				return true;
		}
		return false;
	};
	auto is_streaming_window_eligible = [&]() -> bool {
		if (order_key_descs.empty() || window.rank_limit > 0)
			return false;
		for (const auto &wf : wf_descs)
		{
			if (wf.frame_exclude != pg_yaap::pipeline::WindowFrameExcludeDesc::NO_OTHERS)
				return false;
			switch (wf.kind)
			{
				case pg_yaap::pipeline::WindowFuncKind::ROW_NUMBER:
				case pg_yaap::pipeline::WindowFuncKind::RANK:
				case pg_yaap::pipeline::WindowFuncKind::DENSE_RANK:
					if (wf.filter_col_idx != UINT16_MAX)
						return false;
					break;
				case pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE:
					if (wf.filter_col_idx != UINT16_MAX)
						return false;
					if (wf.frame_start != pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_PRECEDING)
						return false;
					if (wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::CURRENT_ROW &&
					    wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::OFFSET_FOLLOWING &&
					    wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_FOLLOWING)
						return false;
					if (wf.frame_end == pg_yaap::pipeline::WindowFrameBoundDesc::OFFSET_FOLLOWING &&
					    wf.end_offset > (std::numeric_limits<int64_t>::max() / 2))
						return false;
					break;
				case pg_yaap::pipeline::WindowFuncKind::LAG:
					if (wf.filter_col_idx != UINT16_MAX || wf.lag_offset < 0 || wf.lag_offset > 1024)
						return false;
					break;
				case pg_yaap::pipeline::WindowFuncKind::MIN:
				case pg_yaap::pipeline::WindowFuncKind::MAX:
					if (wf.frame_start != pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_PRECEDING ||
					    wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::CURRENT_ROW)
						return false;
					if (wf.frame_mode != pg_yaap::pipeline::WindowFrameModeDesc::ROWS &&
					    !(wf.frame_mode == pg_yaap::pipeline::WindowFrameModeDesc::RANGE &&
					      arg_matches_order_key(wf)))
						return false;
					break;
				case pg_yaap::pipeline::WindowFuncKind::SUM:
				case pg_yaap::pipeline::WindowFuncKind::AVG:
					if (yaap::core::CanonicalBankType(wf.out_storage_phys) == yaap::core::PhysicalType::STRING)
						return false;
					[[fallthrough]];
				case pg_yaap::pipeline::WindowFuncKind::COUNT:
					if (wf.frame_mode != pg_yaap::pipeline::WindowFrameModeDesc::ROWS ||
					    wf.frame_start != pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_PRECEDING ||
					    wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::CURRENT_ROW)
						return false;
					break;
				default:
					return false;
			}
		}
		return true;
	};

	if (is_streaming_window_eligible())
	{
		yaap::core::RelSlice<SortKeyDesc> combined_order_keys_slice = order_keys_slice;
		uint16_t combined_n_order_keys = static_cast<uint16_t>(order_key_descs.size());
		if (!part_key_indices.empty())
		{
			std::vector<SortKeyDesc> combined_order_keys;
			combined_order_keys.reserve(part_key_indices.size() + order_key_descs.size());
			for (size_t i = 0; i < part_key_indices.size(); ++i)
			{
				const uint16_t pidx = part_key_indices[i];
				SortKeyDesc pk{};
				pk.collation_oid = NormalizeSortCollationOid(
					(i < window.partitions.size() && window.partitions[i] != nullptr)
						? window.partitions[i]->return_type
						: yaap::core::LogicalType::Invalid(),
					pidx < effective_schema.size()
						? effective_schema[pidx].logical_type
						: yaap::core::LogicalType::Invalid());
				pk.col_idx = pidx;
				pk.asc = true;
				pk.nulls_first = false;
				combined_order_keys.push_back(pk);
			}
			combined_order_keys.insert(combined_order_keys.end(), order_key_descs.begin(), order_key_descs.end());
			combined_order_keys_slice = arena.AppendSlice(combined_order_keys.data(), combined_order_keys.size());
			combined_n_order_keys = static_cast<uint16_t>(combined_order_keys.size());
		}

		pipeline::OpDescriptor order_desc{};
		order_desc.kind = pipeline::OpKind::ORDER;
		order_desc.body.order.sort_keys = combined_order_keys_slice;
		order_desc.body.order.key_layout = input_layout_off;
		order_desc.body.order.payload_layout = input_layout_off;
		order_desc.body.order.n_sort_keys = combined_n_order_keys;
		order_desc.body.order.has_limit = false;
		order_desc.body.order.limit_count = 0;
		order_desc.body.order.limit_offset = 0;
		order_desc.body.order.limit_with_ties = false;
		order_desc.body.order.limit_param_slot = UINT16_MAX;
		order_desc.body.order.offset_param_slot = UINT16_MAX;
		order_desc.body.order.max_rows = std::max<uint32_t>(
			256u, static_cast<uint32_t>(std::min<size_t>(
				window.estimated_cardinality, std::numeric_limits<uint32_t>::max())));
		const uint32_t ordered_pid = lctx.builder->EmitPipelineBreaker(child.pipeline_id, order_desc);

		pipeline::OpDescriptor swin_desc{};
		swin_desc.kind = pipeline::OpKind::STREAMING_WINDOW;
		swin_desc.body.window.layout = input_layout_off;
		swin_desc.body.window.partition_keys = part_keys_slice;
		swin_desc.body.window.order_keys = combined_order_keys_slice;
		swin_desc.body.window.window_funcs = wf_descs_slice;
		swin_desc.body.window.n_partition_keys = static_cast<uint16_t>(part_key_indices.size());
		swin_desc.body.window.n_order_keys = combined_n_order_keys;
		swin_desc.body.window.n_window_funcs = static_cast<uint16_t>(wf_descs.size());
		swin_desc.body.window.rank_limit = 0;
		lctx.builder->AppendMidOp(ordered_pid, swin_desc, false);
		out.pipeline_id = ordered_pid;
	}
	else
	{
		/* When a window breaker consumes a multi-branch MetaPipeline
		 * (such as UNION ALL), serialize branch completion order so ties
		 * (unordered windows or constant/non-unique ORDER BY keys) preserve
		 * branch sequence deterministically like PostgreSQL's Append -> WindowAgg. */
		{
			const std::vector<uint32_t> members =
				lctx.builder->MetaPipelineMembers(child.pipeline_id);
			for (size_t i = 1; i < members.size(); ++i)
				lctx.builder->AddDependency(members[i], members[i - 1]);
		}
		pipeline::OpDescriptor win_desc{};
		win_desc.kind = pipeline::OpKind::WINDOW;
		win_desc.body.window.layout = input_layout_off;
		win_desc.body.window.partition_keys = part_keys_slice;
		win_desc.body.window.order_keys = order_keys_slice;
		win_desc.body.window.window_funcs = wf_descs_slice;
		win_desc.body.window.n_partition_keys = static_cast<uint16_t>(part_key_indices.size());
		win_desc.body.window.n_order_keys = static_cast<uint16_t>(order_key_descs.size());
		win_desc.body.window.n_window_funcs = static_cast<uint16_t>(wf_descs.size());
		win_desc.body.window.rank_limit = window.rank_limit;
		out.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, win_desc);
	}
	out.cols = std::move(out_child_cols);
	out.schema = std::move(out_child_schema);
	out.outputs = std::move(out_child_outputs);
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

}  // namespace pg_yaap::compiler_detail
