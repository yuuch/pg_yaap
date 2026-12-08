#include "translator/yaap_pipeline_init_internal.hpp"
#include "expression/expr_compiler.hpp"

namespace pg_yaap {

using namespace optimizer_translator_detail;

namespace {

static bool
BuildFinalSortKeys(const PhysicalOrderBy &order,
				   QueryDesc *queryDesc,
				   const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
				   const std::vector<ColumnRef> &cols,
				   const std::vector<ColumnSchema> &schema,
				   std::vector<SortKeyDesc> &out)
{
	out.clear();
	const bool have_ast_dirs = (order.ascending.size() == order.orders.size());
	const std::vector<bool> parsed_dirs = have_ast_dirs
		? std::vector<bool>{}
		: ParseOrderDirections(queryDesc != nullptr ? queryDesc->sourceText : nullptr, order.orders.size());
	for (size_t i = 0; i < order.orders.size(); ++i)
	{
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(order.orders[i]);
		uint16_t output_col_idx = UINT16_MAX;
		if (col_expr == nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer order rejected: order expr %zu is not a column ref", i);
			return false;
		}
		const ColumnSchema *col = nullptr;
		ColumnRef ref{};
		if (LookupNamedExprInputColumn(col_expr, outputs, cols, schema, ref, col) && col != nullptr)
		{
			for (size_t col_idx = 0; col_idx < cols.size() && col_idx < schema.size(); ++col_idx)
			{
				if (cols[col_idx] == ref)
				{
					output_col_idx = static_cast<uint16_t>(col_idx);
					break;
				}
			}
		}
		if (col == nullptr || output_col_idx == UINT16_MAX)
		{
			if (pg_yaap_trace_hooks)
			{
				elog(LOG,
					 "pg_yaap: optimizer order rejected: order expr %zu binding=(%zu,%zu) not found in output cols=%zu schema=%zu",
					 i,
					 col_expr->binding.table_index.index,
					 col_expr->binding.column_index.index,
					 cols.size(),
					 schema.size());
				if (outputs != nullptr)
				{
					for (size_t out_idx = 0; out_idx < outputs->size(); ++out_idx)
						elog(LOG,
							 "pg_yaap: optimizer order output[%zu]=%s.%s binding=(%zu,%zu)",
							 out_idx,
							 (*outputs)[out_idx].table_name.c_str(),
							 (*outputs)[out_idx].column_name.c_str(),
							 (*outputs)[out_idx].binding.table_index.index,
							 (*outputs)[out_idx].binding.column_index.index);
				}
			}
			return false;
		}
		const bool asc = have_ast_dirs ? order.ascending[i] : parsed_dirs[i];
		const bool nf = (i < order.nulls_first.size()) ? order.nulls_first[i] : false;
		const Oid sort_coll = NormalizeSortCollationOid(col_expr->return_type, col->logical_type);
		out.push_back(SortKeyDesc{sort_coll, output_col_idx, asc, nf, 0});
	}
	return true;
}

bool
EvalSqlValueFunction(const yaap::BoundSqlValueExpression *sv,
					 const yaap::core::TypeRegistry &reg,
					 yaap::core::Value &out_val)
{
	if (sv == nullptr)
		return false;
	SQLValueFunction svf{};
	svf.xpr.type = T_SQLValueFunction;
	svf.op = static_cast<SQLValueFunctionOp>(sv->op_tag);
	svf.type = static_cast<Oid>(sv->type_tag);
	svf.typmod = sv->typmod;
	svf.location = -1;

	EState *volatile estate = CreateExecutorState();
	MemoryContext old_mcxt = MemoryContextSwitchTo(estate->es_query_cxt);
	bool ok = false;
	PG_TRY();
	{
		ExprState *exprstate = ExecInitExpr(reinterpret_cast<Expr *>(&svf), nullptr);
		bool isnull = false;
		Datum d = ExecEvalExprSwitchContext(exprstate, GetPerTupleExprContext(estate), &isnull);
		std::string err;
		ok = yaap::postgres::PgEdgeCodec::DatumToValue(
			svf.type, svf.typmod, InvalidOid, d, isnull, reg, nullptr, out_val, &err, &sv->return_type);
		MemoryContextSwitchTo(old_mcxt);
		FreeExecutorState(estate);
		estate = nullptr;
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(old_mcxt);
		if (estate != nullptr)
			FreeExecutorState(estate);
		PG_RE_THROW();
	}
	PG_END_TRY();
	return ok;
}

bool
EvalBoundParam(const yaap::BoundParamExpression *p,
			   ParamListInfo params,
			   const yaap::core::TypeRegistry &reg,
			   yaap::core::Value &out_val)
{
	if (p == nullptr || params == nullptr || p->param_id == 0 ||
		p->param_id > static_cast<uint32_t>(params->numParams))
		return false;

	ParamExternData pdata_buf;
	const ParamExternData *prm = nullptr;
	if (params->paramFetch != nullptr)
		prm = params->paramFetch(params, static_cast<int>(p->param_id), true, &pdata_buf);
	else
		prm = &params->params[static_cast<size_t>(p->param_id - 1)];

	if (prm == nullptr || !OidIsValid(prm->ptype) || prm->ptype != static_cast<Oid>(p->type_tag))
		return false;

	std::string err;
	const bool ok = yaap::postgres::PgEdgeCodec::DatumToValue(
		static_cast<Oid>(p->type_tag),
		p->typmod,
		static_cast<Oid>(p->collation_tag),
		prm->value,
		prm->isnull,
		reg,
		nullptr,
		out_val,
		&err,
		&p->return_type);
	if (!ok && pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: failed to convert runtime param $%u: %s", p->param_id, err.c_str());
	return ok;
}

}  // namespace

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle)
{
	if (bundle.physical_plan == nullptr)
		return "NULL";
	std::string out;
	out += "\n";
	AppendOptimizerPlanNodeTree(*bundle.physical_plan, "", true, true, out);
	if (!out.empty() && out.back() == '\n')
		out.pop_back();
	return out;
}

std::unique_ptr<PipelineOperator>
BuildPipelineFromOptimizerPlan(QueryDesc *queryDesc,
							   PgYaapQueryState *state,
							   const OptimizerPlanBundle &bundle)
{
	return BuildPipelineFromOptimizerPlanWithExternalCtes(queryDesc, state, bundle, nullptr);
}

namespace optimizer_translator_detail {

bool
EvalOptimizerRuntimeExpr(QueryDesc *queryDesc,
						 const yaap::core::TypeRegistry &reg,
						 const yaap::Expression &expr,
						 yaap::core::Value &out_val)
{
	if (expr.type == yaap::ExpressionType::BOUND_SQL_VALUE)
		return EvalSqlValueFunction(
			static_cast<const yaap::BoundSqlValueExpression *>(&expr),
			reg,
			out_val);
	if (expr.type == yaap::ExpressionType::BOUND_PARAM)
		return EvalBoundParam(
			static_cast<const yaap::BoundParamExpression *>(&expr),
			queryDesc != nullptr ? queryDesc->params : nullptr,
			reg,
			out_val);
	return false;
}

std::unique_ptr<PipelineOperator>
BuildPipelineFromOptimizerPlanWithExternalCtes(
	QueryDesc *queryDesc,
	PgYaapQueryState *state,
	const OptimizerPlanBundle &bundle,
	const std::map<size_t, ExternalCteSpool> *external_ctes)
{
	if (queryDesc == nullptr || state == nullptr || bundle.physical_plan == nullptr || state->runtime_dsa == nullptr)
		return nullptr;

	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: optimizer plan matched pipeline builder path");

	OptimizerNodeTranslation node;
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: optimizer pipeline builder entering node lowering");
	yaap::core::RuntimeValueResolver runtime_resolver =
		[&](const yaap::Expression &expr, yaap::core::Value &out_val) -> bool {
			return EvalOptimizerRuntimeExpr(queryDesc, bundle.type_registry, expr, out_val);
		};
	LoweringContext lctx{queryDesc, state, bundle.type_registry, nullptr, nullptr, external_ctes, &runtime_resolver};
	if (!TranslateOptimizerNode(*bundle.physical_plan, lctx, nullptr, node) || node.op == nullptr)
		return nullptr;
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: optimizer pipeline builder built node cols=%zu schema=%zu", node.cols.size(), node.schema.size());

	auto root = BuildOutputContract(node, queryDesc, state);
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: optimizer pipeline builder built output contract root=%p", static_cast<void *>(root.get()));
	return root;
}

bool
TranslateOptimizerNode(const PhysicalOperator &op,
					   LoweringContext &lctx,
					   const std::vector<ColumnRef> *required_output_cols,
					   OptimizerNodeTranslation &out)
{
	QueryDesc *queryDesc = lctx.query_desc;
	PgYaapQueryState *state = lctx.state;
	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: TranslateOptimizerNode op_type=%d required_output_cols=%zu",
			 static_cast<int>(op.type),
			 required_output_cols != nullptr ? required_output_cols->size() : 0);
	switch (op.type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
			return TranslateTableScanNode(static_cast<const PhysicalTableScan &>(op), lctx, required_output_cols, out);
		case PhysicalOperatorType::DUMMY_SCAN:
			return TranslateDummyScanNode(static_cast<const PhysicalDummyScan &>(op), lctx, out);
		case PhysicalOperatorType::VALUES_SCAN:
			return TranslateValuesScanNode(static_cast<const PhysicalValuesScan &>(op), lctx, required_output_cols, out);

		case PhysicalOperatorType::FILTER:
		{
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			if (filter.children.size() != 1 || filter.children[0] == nullptr)
				return false;
			std::vector<ColumnRef> child_required;
			const std::vector<ColumnRef> *child_required_ptr = nullptr;
			if (required_output_cols != nullptr && !required_output_cols->empty())
			{
				for (const ColumnRef &ref : *required_output_cols)
					AppendUniqueColumnRef(ref, child_required);
				for (Expression *expr : filter.expressions)
					CollectReferencedColumns(expr, child_required);
				child_required_ptr = &child_required;
			}
			OptimizerNodeTranslation child;
			if (!TranslateOptimizerNode(*filter.children[0], lctx, child_required_ptr, child))
				return false;
			if (filter.children[0]->type == PhysicalOperatorType::HASH_GROUP_BY)
				return ApplyPostAggregateFilters(std::move(child), static_cast<const PhysicalHashAggregate &>(*filter.children[0]), filter.expressions, state, out, lctx.runtime_resolver);
			return ApplyPipelineFilters(std::move(child), filter.children[0].get(), filter.expressions, state, out, lctx.runtime_resolver);
		}

		case PhysicalOperatorType::PROJECTION:
			return TranslateProjectionNode(static_cast<const PhysicalProjection &>(op), lctx, required_output_cols, out);

		case PhysicalOperatorType::HASH_GROUP_BY:
			return TranslateHashAggregateNode(static_cast<const PhysicalHashAggregate &>(op), lctx, out);

		case PhysicalOperatorType::DISTINCT:
			return TranslateDistinctNode(static_cast<const PhysicalDistinct &>(op), lctx, out);

		case PhysicalOperatorType::SET_OPERATION:
			return TranslateSetOperationNode(static_cast<const PhysicalSetOperation &>(op), lctx, out);

		case PhysicalOperatorType::WINDOW:
			return TranslateWindowNode(static_cast<const PhysicalWindow &>(op), lctx, required_output_cols, out);

		case PhysicalOperatorType::HASH_JOIN:
			return TranslateHashJoinNode(static_cast<const PhysicalHashJoin &>(op), lctx, required_output_cols, out);

		case PhysicalOperatorType::CROSS_PRODUCT:
			return TranslateCrossProductNode(static_cast<const PhysicalCrossProduct &>(op), lctx, required_output_cols, out);

		case PhysicalOperatorType::DELIM_SCAN:
			return TranslateDelimScanNode(static_cast<const PhysicalDelimScan &>(op), lctx, out);

		case PhysicalOperatorType::MATERIALIZED_CTE:
			return TranslateMaterializedCteNode(static_cast<const PhysicalMaterializedCTE &>(op), lctx, required_output_cols, out);

		case PhysicalOperatorType::RECURSIVE_CTE:
		{
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
			if (rec.children.size() != 3 || rec.children[2] == nullptr ||
				lctx.external_ctes == nullptr ||
				lctx.external_ctes->count(rec.table_index.index) == 0)
				return false;
			return TranslateOptimizerNode(*rec.children[2], lctx, required_output_cols, out);
		}

		case PhysicalOperatorType::CTE_SCAN:
			return TranslateCteScanNode(static_cast<const PhysicalCTEScan &>(op), lctx, out);

		case PhysicalOperatorType::ORDER_BY:
		{
			const auto &order = static_cast<const PhysicalOrderBy &>(op);
			if (order.children.size() != 1 || order.children[0] == nullptr)
				return false;
			std::vector<ColumnRef> order_required;
			const std::vector<ColumnRef> *order_required_ptr = required_output_cols;
			if (required_output_cols != nullptr)
			{
				order_required = *required_output_cols;
				for (const auto *node : order.orders)
					CollectReferencedSourceColumns(node, order.children[0].get(), order_required);
				order_required_ptr = order_required.empty() ? nullptr : &order_required;
			}
			OptimizerNodeTranslation child;
			if (!TranslateOptimizerNode(*order.children[0], lctx, order_required_ptr, child) || child.op == nullptr)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer order rejected: child translation failed");
				return false;
			}
			std::vector<SortKeyDesc> sort_keys;
			if (!BuildFinalSortKeys(order, queryDesc, &child.outputs, child.cols, child.schema, sort_keys))
				return false;
			TupleDataLayout payload_layout;
			if (!BuildColumnOnlyLayout(child.schema, payload_layout))
				return false;
			const dsa_pointer payload_layout_dp = SerializeTupleDataLayout(payload_layout, state->runtime_dsa);
			const dsa_pointer sort_keys_dp = BuildFilterArray(state->runtime_dsa,
				sort_keys.data(), sizeof(SortKeyDesc), sort_keys.size());
			if (!DsaPointerIsValid(payload_layout_dp) ||
				(!sort_keys.empty() && !DsaPointerIsValid(sort_keys_dp)))
				return false;
			const uint32_t max_rows = std::max<uint32_t>(256u,
				std::min<uint32_t>(16384u,
					std::max<uint32_t>(
						EstimateInitialResultRows(queryDesc, child.estimated_groups),
						static_cast<uint32_t>(std::min<size_t>(order.estimated_cardinality, 16384u)))));
			auto order_op = std::make_unique<PipelineOrder>(
				sort_keys_dp,
				static_cast<uint16_t>(sort_keys.size()),
				payload_layout_dp,
				payload_layout_dp,
				InvalidDsaPointer,
				max_rows,
				nullptr,
				0,
				0,
				false);
			order_op->AddChild(std::move(child.op));
			child.op = std::move(order_op);
			out = std::move(child);
			return true;
		}

		case PhysicalOperatorType::LIMIT:
		{
			const auto &limit = static_cast<const PhysicalLimit &>(op);
			if (limit.children.size() != 1 || limit.children[0] == nullptr)
				return false;
			bool has_limit = false;
			uint64_t limit_count = 0;
			if (!TryParseLimitCountSpec(limit.limit_count, has_limit, limit_count, lctx.runtime_resolver))
				return false;
			uint64_t limit_offset = 0;
			if (!TryParseLimitOffsetSpec(limit.limit_offset, limit_offset, lctx.runtime_resolver))
				return false;

			if (IsTopNNode(op))
			{
				const auto &order = static_cast<const PhysicalOrderBy &>(*limit.children[0]);
				if (has_limit && limit_count == 0)
				{
					OptimizerNodeTranslation child;
					if (!TranslateOptimizerNode(*order.children[0],
							lctx,
							required_output_cols,
							child) || child.op == nullptr)
						return false;
					const dsa_pointer shared_payload_dp = dsa_allocate0(state->runtime_dsa,
						sizeof(pipeline::LimitSharedPayload));
					if (!DsaPointerIsValid(shared_payload_dp))
						return false;
					auto *shared_payload = static_cast<pipeline::LimitSharedPayload *>(
						dsa_get_address(state->runtime_dsa, shared_payload_dp));
					pg_atomic_init_u64(&shared_payload->claimed_rows, 0);
					auto limit_op = std::make_unique<PipelineLimit>(
						0, limit_offset, shared_payload_dp, nullptr, true);
					limit_op->AddChild(std::move(child.op));
					child.op = std::move(limit_op);
					out = std::move(child);
					return true;
				}
				std::vector<ColumnRef> order_required;
				const std::vector<ColumnRef> *order_required_ptr = required_output_cols;
				if (required_output_cols != nullptr)
				{
					order_required = *required_output_cols;
					for (const auto *node : order.orders)
						CollectReferencedSourceColumns(node, order.children[0].get(), order_required);
					order_required_ptr = order_required.empty() ? nullptr : &order_required;
				}
				OptimizerNodeTranslation child;
				if (!TranslateOptimizerNode(*order.children[0],
						lctx,
						order_required_ptr,
						child) || child.op == nullptr)
					return false;
				std::vector<SortKeyDesc> sort_keys;
				if (!BuildFinalSortKeys(order,
						queryDesc,
						&child.outputs,
						child.cols,
						child.schema,
						sort_keys))
					return false;
				TupleDataLayout payload_layout;
				if (!BuildColumnOnlyLayout(child.schema, payload_layout))
					return false;
				const dsa_pointer payload_layout_dp = SerializeTupleDataLayout(payload_layout, state->runtime_dsa);
				const dsa_pointer sort_keys_dp = BuildFilterArray(state->runtime_dsa,
					sort_keys.data(),
					sizeof(SortKeyDesc),
					sort_keys.size());
				if (!DsaPointerIsValid(payload_layout_dp) ||
					(!sort_keys.empty() && !DsaPointerIsValid(sort_keys_dp)))
					return false;
				const uint64_t keep_rows_u64 = has_limit
					? ((limit_offset <= UINT64_MAX - limit_count)
						? (limit_count + limit_offset)
						: UINT64_MAX)
					: UINT64_MAX;
				if (has_limit && limit_count > 0 && !limit.with_ties && keep_rows_u64 <= 4096)
				{
					const uint32_t keep_rows = static_cast<uint32_t>(keep_rows_u64);
					const dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(child.schema, state->runtime_dsa);
					const dsa_pointer shared_payload_dp = dsa_allocate0(state->runtime_dsa,
						sizeof(pipeline::TopNSharedPayload));
					if (!DsaPointerIsValid(input_schema_dp) ||
						!DsaPointerIsValid(shared_payload_dp))
						return false;
					auto *shared_payload = static_cast<pipeline::TopNSharedPayload *>(
						dsa_get_address(state->runtime_dsa, shared_payload_dp));
					LWLockInitialize(&shared_payload->mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
					shared_payload->sort_indices_dp = InvalidDsaPointer;
					shared_payload->finalized = false;
					shared_payload->offset_rows = static_cast<uint32_t>(limit_offset);
					shared_payload->tdc_dp = pipeline::TupleDataCollectionAllocate(state->runtime_dsa,
						keep_rows,
						payload_layout.row_width,
						TupleDataCollectionDefaultHeapCapacity(&payload_layout, keep_rows));
					auto *global_tdc = static_cast<TupleDataCollection *>(
						dsa_get_address(state->runtime_dsa, shared_payload->tdc_dp));
					TupleDataCollectionInit(global_tdc,
						keep_rows,
						payload_layout.row_width,
						payload_layout_dp,
						TupleDataCollectionDefaultHeapCapacity(&payload_layout, keep_rows));
					auto topn = std::make_unique<PipelineTopN>(
						input_schema_dp,
						payload_layout_dp,
						sort_keys_dp,
						static_cast<uint16_t>(sort_keys.size()),
						shared_payload_dp,
						keep_rows);
					topn->AddChild(std::move(child.op));
					child.op = std::move(topn);
					out = std::move(child);
					return true;
				}
				const uint32_t max_rows = std::max<uint32_t>(256u,
					std::min<uint32_t>(16384u,
						std::max<uint32_t>(
							EstimateInitialResultRows(queryDesc, child.estimated_groups),
							static_cast<uint32_t>(std::min<size_t>(order.estimated_cardinality, 16384u)))));
				auto order_op = std::make_unique<PipelineOrder>(
					sort_keys_dp,
					static_cast<uint16_t>(sort_keys.size()),
					payload_layout_dp,
					payload_layout_dp,
					InvalidDsaPointer,
					max_rows,
					nullptr,
					limit_count,
					limit_offset,
					limit.with_ties,
					has_limit);
				order_op->AddChild(std::move(child.op));
				child.op = std::move(order_op);
				out = std::move(child);
				return true;
			}

			if (limit.with_ties)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer limit rejected: WITH TIES without ORDER BY");
				return false;
			}
			OptimizerNodeTranslation child;
			if (!TranslateOptimizerNode(*limit.children[0], lctx, required_output_cols, child) || child.op == nullptr)
				return false;
			const dsa_pointer shared_payload_dp = dsa_allocate0(state->runtime_dsa,
				sizeof(pipeline::LimitSharedPayload));
			if (!DsaPointerIsValid(shared_payload_dp))
				return false;
			auto *shared_payload = static_cast<pipeline::LimitSharedPayload *>(
				dsa_get_address(state->runtime_dsa, shared_payload_dp));
			pg_atomic_init_u64(&shared_payload->claimed_rows, 0);
			auto limit_op = std::make_unique<PipelineLimit>(
				limit_count, limit_offset, shared_payload_dp, nullptr, has_limit);
			limit_op->AddChild(std::move(child.op));
			child.op = std::move(limit_op);
			out = std::move(child);
			return true;
		}

		case PhysicalOperatorType::EXPAND_ROWS:
		{
			const auto &expand = static_cast<const PhysicalExpandRows &>(op);
			if (expand.children.size() != 1 || expand.children[0] == nullptr ||
				expand.repeat_count == nullptr)
				return false;

			std::vector<ColumnRef> child_req;
			const std::vector<ColumnRef> *child_req_ptr = nullptr;
			if (required_output_cols != nullptr && !required_output_cols->empty())
			{
				child_req = *required_output_cols;
				CollectReferencedColumns(expand.repeat_count, child_req);
				child_req_ptr = &child_req;
			}
			OptimizerNodeTranslation child;
			if (!TranslateOptimizerNode(*expand.children[0], lctx, child_req_ptr, child) ||
				child.op == nullptr)
				return false;

			const auto *cnt_expr = dynamic_cast<const BoundColumnRefExpression *>(expand.repeat_count);
			if (cnt_expr == nullptr)
				return false;
			ColumnRef cnt_ref{};
			const ColumnSchema *cnt_col = nullptr;
			if (!LookupNamedExprInputColumn(cnt_expr, &child.outputs, child.cols, child.schema, cnt_ref, cnt_col) ||
				cnt_col == nullptr ||
				yaap::core::CanonicalBankType(cnt_col->storage_phys) != yaap::core::PhysicalType::INT64)
				return false;

			dsa_pointer schema_dp = BuildSchemaDescriptorFromColumns(child.schema, state->runtime_dsa);
			if (!DsaPointerIsValid(schema_dp))
				return false;

			auto expand_op = std::make_unique<PipelineExpandRows>(
				schema_dp, cnt_col->chunk_slot, nullptr);
			expand_op->AddChild(std::move(child.op));
			child.op = std::move(expand_op);
			out = std::move(child);
			return true;
		}

		default:
			return false;
	}
}

}  // namespace optimizer_translator_detail

}  // namespace pg_yaap
