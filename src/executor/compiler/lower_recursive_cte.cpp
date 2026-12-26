#include "compiler/lower_recursive_cte.hpp"

#include "compiler/pipeline_compiler_internal.hpp"
#include "runtime/operator_factory.hpp"
#include "runtime/recursive/recursive_executor.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace pg_yaap {

using namespace compiler_detail;

namespace {

bool
NodeContainsRecursiveCte(const yaap::PhysicalOperator *op)
{
	if (op == nullptr)
		return false;
	if (op->type == yaap::PhysicalOperatorType::RECURSIVE_CTE)
		return true;
	for (const auto &ch : op->children)
	{
		if (NodeContainsRecursiveCte(ch.get()))
			return true;
	}
	return false;
}

bool
LayoutsCompatible(const TupleDataLayoutSpec &a, const TupleDataLayoutSpec &b) noexcept
{
	if (a.columns.size() != b.columns.size() ||
	    a.aggregates.size() != b.aggregates.size() ||
	    a.row_width != b.row_width ||
	    a.validity_width != b.validity_width)
		return false;
	for (size_t i = 0; i < a.columns.size(); ++i)
	{
		const auto &ca = a.columns[i];
		const auto &cb = b.columns[i];
		if (ca.kind != cb.kind ||
		    ca.offset != cb.offset ||
		    ca.width != cb.width ||
		    ca.numeric_scale != cb.numeric_scale ||
		    ca.flags != cb.flags)
			return false;
	}
	return true;
}

bool
LayoutsExactEqual(const TupleDataLayoutSpec &a, const TupleDataLayoutSpec &b) noexcept
{
	if (!LayoutsCompatible(a, b))
		return false;
	for (size_t i = 0; i < a.columns.size(); ++i)
	{
		if (a.columns[i].src_col_idx != b.columns[i].src_col_idx)
			return false;
	}
	return true;
}

int8_t
SchemaNumericScale(const ColumnSchema &s)
{
	if (!pipeline::ColumnSchemaIsDecimal(s))
		return 0;
	if (s.logical_type.IsValid() &&
	    s.logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
		return s.logical_type.scale;
	return static_cast<int8_t>(yaap::postgres::PgGetNumericScaleFromTypmod(s.typmod));
}

pipeline::ExternalSpoolMap
BuildExternalSpoolMap(const std::map<size_t, ExternalCteSpool> &external_ctes,
                      dsa_pointer epoch_sink_dp = InvalidDsaPointer)
{
	pipeline::ExternalSpoolMap out;
	for (const auto &kv : external_ctes)
		out[kv.second.external_key] = kv.second.payload_dp;
	if (DsaPointerIsValid(epoch_sink_dp))
		out[pipeline::recursive::kEpochOutputSpoolExternalKey] = epoch_sink_dp;
	return out;
}

bool
WrapBranchAsMaterializeSink(CompiledStream &br,
                            PipelineGraphBuilder &builder,
                            const std::vector<yaap::ColumnBinding> &expected_bindings,
                            const std::vector<ColumnSchema> &target_schema,
                            const TupleDataLayoutSpec &scan_layout)
{
	const size_t ncols = target_schema.size();
	if (!br.valid() || expected_bindings.size() != ncols)
		return false;

	std::vector<ColumnSchema> effective_schema;
	effective_schema.reserve(ncols);
	for (size_t c = 0; c < ncols; ++c)
	{
		BoundColumnRefExpression bound_expr(expected_bindings[c], std::string{}, std::string{});
		ColumnRef src_ref{};
		const ColumnSchema *src_col = nullptr;
		if (!LookupNamedExprInputColumn(&bound_expr, &br.outputs, br.cols, br.schema,
		                                src_ref, src_col) ||
		    src_col == nullptr)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				elog(LOG, "pg_yaap: recursive CTE branch failed to resolve binding (%zu,%zu)",
				     expected_bindings[c].table_index.index,
				     expected_bindings[c].column_index.index);
			return false;
		}
		effective_schema.push_back(*src_col);
	}

	yaap::core::ExprProgram cast_prog;
	uint16_t next_slot = NextFreeSlot(br.schema);

	for (size_t c = 0; c < ncols; ++c)
	{
		const ColumnSchema &src = effective_schema[c];
		const ColumnSchema &dst = target_schema[c];

		pipeline::TdcColumnKind src_kind{};
		pipeline::TdcColumnKind dst_kind{};
		if (!pipeline::compiler_layout::ColumnSchemaToTdc(src, src_kind) ||
		    !pipeline::compiler_layout::ColumnSchemaToTdc(dst, dst_kind))
			return false;

		const int8_t src_scale = SchemaNumericScale(src);
		const int8_t dst_scale = SchemaNumericScale(dst);
		const uint8_t src_flags = pipeline::compiler_layout::ColumnSchemaToTdcFlags(src);
		const uint8_t dst_flags = pipeline::compiler_layout::ColumnSchemaToTdcFlags(dst);

		if (src_kind == dst_kind && src_scale == dst_scale && src_flags == dst_flags)
			continue;

		if (next_slot >= kDataChunkMaxSlots)
			return false;

		const uint16_t dst_slot = next_slot++;
		if (!AppendColumnCastStep(src, dst, dst_slot, cast_prog))
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				elog(LOG, "pg_yaap: recursive CTE unsupported column cast phys %d -> %d on col %zu",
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
		proj_desc.body.project.program = builder.arena().PackExprProgram(cast_prog);
		builder.AppendMidOp(br.pipeline_id, proj_desc, false);
	}

	TupleDataLayoutSpec branch_layout{};
	if (!BuildColumnOnlyLayout(effective_schema, branch_layout))
		return false;
	if (!LayoutsCompatible(branch_layout, scan_layout))
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			elog(LOG, "pg_yaap: recursive CTE branch layout mismatch (row_width %u vs %u)",
			     branch_layout.row_width, scan_layout.row_width);
		return false;
	}

	const TupleDataLayoutSpec &chosen_layout =
		LayoutsExactEqual(branch_layout, scan_layout) ? scan_layout : branch_layout;
	const yaap::core::RelOffset layout_off = PackTupleDataLayout(builder.arena(), chosen_layout);
	if (layout_off.empty())
		return false;

	const pipeline::OperatorId sink_op_id = builder.AllocOperatorId();
	const pipeline::SharedChannelId sink_ch_id = builder.AllocChannel(
		sink_op_id,
		pipeline::SharedPayloadKind::EXTERNAL_MATERIALIZE,
		pipeline::recursive::kEpochOutputSpoolExternalKey);
	pipeline::OpDescriptor mat_sink{};
	mat_sink.kind = pipeline::OpKind::MATERIALIZE;
	mat_sink.operator_id = sink_op_id;
	mat_sink.shared_channel_id = sink_ch_id;
	mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_sink.body.materialize.layout = layout_off;
	builder.SetSinkPrebuilt(br.pipeline_id, mat_sink);
	return true;
}

struct RecursiveLoweringSession {
	QueryDesc *query_desc = nullptr;
	PgYaapQueryState *state = nullptr;
	const OptimizerPlanBundle &bundle;
	pipeline::PipelineEpochRunner &runner;
	pipeline::recursive::RecursiveSpoolTracker &tracker;
	const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr;
	std::map<size_t, ExternalCteSpool> external_ctes;
	std::optional<std::vector<yaap::core::RuntimeParamSpec>> published_param_specs;
	std::string compile_error{};
};

bool
RuntimeParamSpecsEqual(const std::vector<yaap::core::RuntimeParamSpec> &a,
                       const std::vector<yaap::core::RuntimeParamSpec> &b) noexcept
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0; i < a.size(); ++i)
	{
		if (a[i].kind != b[i].kind ||
		    a[i].slot_idx != b[i].slot_idx ||
		    a[i].param_id_or_op != b[i].param_id_or_op ||
		    a[i].host_type_tag != b[i].host_type_tag ||
		    a[i].typmod != b[i].typmod ||
		    a[i].collation_tag != b[i].collation_tag ||
		    !a[i].target_type.ExactEquals(b[i].target_type))
			return false;
	}
	return true;
}

bool
EnsureRecursiveParamsPublished(RecursiveLoweringSession &sess,
                               const std::vector<yaap::core::RuntimeParamSpec> &specs)
{
	if (sess.published_param_specs.has_value() &&
	    RuntimeParamSpecsEqual(*sess.published_param_specs, specs))
		return true;
	if (!BindAndPublishRuntimeParams(sess.query_desc, sess.state, sess.bundle.type_registry, specs))
		return false;
	sess.published_param_specs = specs;
	return true;
}

bool MaterializeRecursiveSubtree(const yaap::PhysicalOperator *op, RecursiveLoweringSession &sess);

yaap::core::FrozenCompiledPlan
CompileBranchPlan(const yaap::PhysicalOperator &branch_op,
                  const std::vector<yaap::ColumnBinding> &expected_bindings,
                  const std::vector<ColumnSchema> &target_schema,
                  const TupleDataLayoutSpec &scan_layout,
                  RecursiveLoweringSession &sess)
{
	PipelineGraphBuilder builder;
	CompiledStream br;
	RuntimeParamCollector param_collector;
	if (sess.bundle.precompiled_cache != nullptr)
		param_collector.specs = sess.bundle.precompiled_cache->param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		sess.bundle.type_registry,
		&builder,
		nullptr,
		nullptr,
		&sess.external_ctes,
		sess.runtime_resolver,
		&param_binder,
		sess.bundle.precompiled_cache.get(),
		&sess.compile_error,
		pg_yaap::GetExecRuntimeConfig().parallel_max_workers > 1,
		pg_yaap::GetExecRuntimeConfig().hash_join_partition_probe,
		sess.bundle.runtime_partition_prune_fn};
	if (!CompileOptimizerNode(branch_op, lctx, br) || !br.valid())
		return yaap::core::FrozenCompiledPlan{};
	if (!EnsureRecursiveParamsPublished(sess, param_collector.specs))
		return yaap::core::FrozenCompiledPlan{};

	if (!WrapBranchAsMaterializeSink(br, builder, expected_bindings, target_schema, scan_layout))
		return yaap::core::FrozenCompiledPlan{};

	auto ep_plan = builder.Finalize(br.pipeline_id);
	if (ep_plan.empty())
		return yaap::core::FrozenCompiledPlan{};
	pipeline::AcquireCompiledPlanPartitionLocks(ep_plan);
	return ep_plan;
}

bool
RunCompiledBranchEpoch(const yaap::core::FrozenCompiledPlan &ep_plan,
                       dsa_pointer payload_dp,
                       RecursiveLoweringSession &sess)
{
	const auto spools = BuildExternalSpoolMap(sess.external_ctes, payload_dp);
	return sess.runner.RunEpoch(ep_plan.Clone(), /*is_final_output_epoch=*/false, &spools);
}

bool
LowerAndRunBranchEpoch(const yaap::PhysicalOperator &branch_op,
                       const std::vector<yaap::ColumnBinding> &expected_bindings,
                       const std::vector<ColumnSchema> &target_schema,
                       const TupleDataLayoutSpec &scan_layout,
                       dsa_pointer payload_dp,
                       RecursiveLoweringSession &sess)
{
	auto ep_plan = CompileBranchPlan(branch_op, expected_bindings, target_schema, scan_layout, sess);
	if (ep_plan.empty())
		return false;
	const auto spools = BuildExternalSpoolMap(sess.external_ctes, payload_dp);
	return sess.runner.RunEpoch(std::move(ep_plan), /*is_final_output_epoch=*/false, &spools);
}

bool
MaterializeExternalMaterializedCte(const PhysicalMaterializedCTE &cte,
                                   RecursiveLoweringSession &sess)
{
	if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.output_bindings.empty())
		return false;

	PipelineGraphBuilder builder;
	CompiledStream producer_out;
	RuntimeParamCollector param_collector;
	if (sess.bundle.precompiled_cache != nullptr)
		param_collector.specs = sess.bundle.precompiled_cache->param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		sess.bundle.type_registry,
		&builder,
		nullptr,
		nullptr,
		&sess.external_ctes,
		sess.runtime_resolver,
		&param_binder,
		sess.bundle.precompiled_cache.get(),
		&sess.compile_error,
		pg_yaap::GetExecRuntimeConfig().parallel_max_workers > 1,
		pg_yaap::GetExecRuntimeConfig().hash_join_partition_probe,
		sess.bundle.runtime_partition_prune_fn};
	if (!CompileOptimizerNode(*cte.children[0], lctx, producer_out) || !producer_out.valid())
		return false;
	if (!EnsureRecursiveParamsPublished(sess, param_collector.specs))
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
			return false;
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
	const yaap::core::RelOffset layout_off = PackTupleDataLayout(builder.arena(), layout);
	const dsa_pointer payload_dp = sess.tracker.AllocRetainedSpool(/*owns_segments=*/true);
	if (layout_off.empty() || !DsaPointerIsValid(payload_dp))
		return false;

	const pipeline::OperatorId sink_op_id = builder.AllocOperatorId();
	const pipeline::SharedChannelId sink_ch_id = builder.AllocChannel(
		sink_op_id,
		pipeline::SharedPayloadKind::EXTERNAL_MATERIALIZE,
		pipeline::recursive::kEpochOutputSpoolExternalKey);
	pipeline::OpDescriptor mat_sink{};
	mat_sink.kind = pipeline::OpKind::MATERIALIZE;
	mat_sink.operator_id = sink_op_id;
	mat_sink.shared_channel_id = sink_ch_id;
	mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_sink.body.materialize.layout = layout_off;
	builder.SetSinkPrebuilt(producer_out.pipeline_id, mat_sink);

	auto ep_plan = builder.Finalize(producer_out.pipeline_id);
	if (ep_plan.empty())
		return false;
	pipeline::AcquireCompiledPlanPartitionLocks(ep_plan);
	const auto spools = BuildExternalSpoolMap(sess.external_ctes, payload_dp);
	if (!sess.runner.RunEpoch(std::move(ep_plan), /*is_final_output_epoch=*/false, &spools))
		return false;

	sess.external_ctes[cte.table_index.index] = ExternalCteSpool{
		layout,
		payload_dp,
		static_cast<uint64_t>(cte.table_index.index),
		std::move(cte_output_schema),
		producer_out.estimated_groups};
	return true;
}

bool
IsPurePassThroughProjection(const yaap::PhysicalOperator *op) noexcept
{
	if (op == nullptr || op->type != yaap::PhysicalOperatorType::PROJECTION)
		return false;
	const auto &proj = static_cast<const PhysicalProjection &>(*op);
	for (const yaap::Expression *expr : proj.select_list)
	{
		if (expr == nullptr || expr->type != yaap::ExpressionType::BOUND_COLUMN_REF)
			return false;
	}
	return true;
}

bool
TryExtractDirectOuterCteRowCap(const yaap::PhysicalOperator *consumer,
                               yaap::TableIndex cte_table_idx,
                               uint64_t &out_row_cap) noexcept
{
	const yaap::PhysicalOperator *cur = consumer;
	while (IsPurePassThroughProjection(cur) && cur->children.size() == 1)
		cur = cur->children[0].get();
	if (cur == nullptr || cur->type != yaap::PhysicalOperatorType::LIMIT ||
	    cur->children.size() != 1)
		return false;
	const auto &lim = static_cast<const yaap::PhysicalLimit &>(*cur);
	if (lim.with_ties || yaap::core::IsNullLimitConstantExpr(lim.limit_count))
		return false;
	uint64_t count_val = 0;
	if (!yaap::core::TryParseLimitConstantUInt64(lim.limit_count, count_val))
		return false;
	uint64_t offset_val = 0;
	if (!yaap::core::IsNullLimitConstantExpr(lim.limit_offset))
	{
		if (!yaap::core::TryParseLimitConstantUInt64(lim.limit_offset, offset_val))
			return false;
	}
	if (count_val > std::numeric_limits<uint64_t>::max() - offset_val)
		return false;

	const yaap::PhysicalOperator *below = lim.children[0].get();
	while (IsPurePassThroughProjection(below) && below->children.size() == 1)
		below = below->children[0].get();
	if (below == nullptr || below->type != yaap::PhysicalOperatorType::CTE_SCAN)
		return false;
	const auto &cte_scan = static_cast<const PhysicalCTEScan &>(*below);
	if (cte_scan.cte_index.index != cte_table_idx.index)
		return false;

	out_row_cap = count_val + offset_val;
	return true;
}

bool
LowerAndExecuteRecursiveNode(const PhysicalRecursiveCTE &rec,
                             RecursiveLoweringSession &sess)
{
	if (rec.children.size() != 3 ||
	    rec.children[0] == nullptr ||
	    rec.children[1] == nullptr ||
	    rec.children[2] == nullptr)
		return false;

	if (!MaterializeRecursiveSubtree(rec.children[0].get(), sess) ||
	    !MaterializeRecursiveSubtree(rec.children[1].get(), sess))
		return false;

	const size_t ncols = rec.output_types.size();
	if (ncols == 0 || ncols > kDataChunkMaxSlots ||
	    rec.output_bindings.size() != ncols ||
	    rec.recursive_output_bindings.size() != ncols)
		return false;

	dsa_area *dsa = sess.runner.dsa();

	std::vector<ColumnSchema> scan_schema(ncols);
	for (size_t i = 0; i < ncols; ++i)
	{
		if (!MapLogicalTypeToColumnSchema(
				rec.output_types[i],
				sess.bundle.type_registry,
				static_cast<uint16_t>(i),
				static_cast<int16_t>(i + 1),
				scan_schema[i]))
			return false;
		scan_schema[i].chunk_slot = static_cast<uint16_t>(i);
	}

	TupleDataLayoutSpec scan_layout{};
	if (!BuildColumnOnlyLayout(scan_schema, scan_layout))
		return false;
	const dsa_pointer scan_layout_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return SerializeTupleDataLayout(scan_layout, dsa);
	});
	if (!DsaPointerIsValid(scan_layout_dp))
		return false;
	sess.tracker.TrackDsaAlloc(scan_layout_dp);
	const auto *dsa_scan_layout =
		static_cast<const TupleDataLayout *>(dsa_get_address(dsa, scan_layout_dp));

	const uint32_t est_groups =
		static_cast<uint32_t>(std::max<size_t>(1, rec.estimated_cardinality));
	uint64_t outer_row_cap = 0;
	const bool has_outer_row_cap =
		TryExtractDirectOuterCteRowCap(rec.children[2].get(), rec.table_index, outer_row_cap);

	pipeline::recursive::RecursiveFixpointSpec fp_spec{};
	fp_spec.scan_layout = dsa_scan_layout;
	fp_spec.scan_layout_dp = scan_layout_dp;
	fp_spec.union_all = rec.union_all;
	fp_spec.has_outer_row_cap = has_outer_row_cap;
	fp_spec.outer_row_cap = outer_row_cap;

	pipeline::recursive::RecursiveFixpointCallbacks fp_cbs{};
	fp_cbs.run_anchor_epoch = [&](dsa_pointer round0_dp) -> bool {
		return LowerAndRunBranchEpoch(*rec.children[0], rec.output_bindings,
		                              scan_schema, scan_layout, round0_dp, sess);
	};
	fp_cbs.bind_working_spool = [&](dsa_pointer working_dp) {
		sess.external_ctes[rec.working_table_index.index] = ExternalCteSpool{
			scan_layout,
			working_dp,
			static_cast<uint64_t>(rec.working_table_index.index),
			scan_schema,
			est_groups};
	};
	fp_cbs.unbind_working_spool = [&]() {
		sess.external_ctes.erase(rec.working_table_index.index);
	};
	fp_cbs.compile_recursive_step = [&]() -> yaap::core::FrozenCompiledPlan {
		return CompileBranchPlan(*rec.children[1], rec.recursive_output_bindings,
		                         scan_schema, scan_layout, sess);
	};
	fp_cbs.run_recursive_epoch = [&](const yaap::core::FrozenCompiledPlan &step_plan,
	                                 dsa_pointer out_spool_dp) -> bool {
		return RunCompiledBranchEpoch(step_plan, out_spool_dp, sess);
	};

	dsa_pointer accum_dp = InvalidDsaPointer;
	if (!pipeline::recursive::ExecuteRecursiveFixpoint(fp_spec, sess.tracker, fp_cbs, accum_dp))
		return false;

	sess.external_ctes[rec.table_index.index] = ExternalCteSpool{
		scan_layout,
		accum_dp,
		static_cast<uint64_t>(rec.table_index.index),
		std::move(scan_schema),
		est_groups};

	return MaterializeRecursiveSubtree(rec.children[2].get(), sess);
}

bool
MaterializeRecursiveSubtree(const yaap::PhysicalOperator *op,
                            RecursiveLoweringSession &sess)
{
	if (op == nullptr)
		return true;

	if (op->type == yaap::PhysicalOperatorType::RECURSIVE_CTE)
		return LowerAndExecuteRecursiveNode(static_cast<const PhysicalRecursiveCTE &>(*op), sess);

	if (op->type == yaap::PhysicalOperatorType::MATERIALIZED_CTE)
	{
		const auto &cte = static_cast<const PhysicalMaterializedCTE &>(*op);
		if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr)
			return false;
		if (!MaterializeRecursiveSubtree(cte.children[0].get(), sess))
			return false;
		if (NodeContainsRecursiveCte(cte.children[1].get()) &&
		    sess.external_ctes.count(cte.table_index.index) == 0)
		{
			if (!MaterializeExternalMaterializedCte(cte, sess))
				return false;
		}
		return MaterializeRecursiveSubtree(cte.children[1].get(), sess);
	}

	for (const auto &ch : op->children)
	{
		if (!MaterializeRecursiveSubtree(ch.get(), sess))
			return false;
	}
	return true;
}

}  // namespace

bool
PlanContainsRecursiveCte(const OptimizerPlanBundle &bundle)
{
	return NodeContainsRecursiveCte(bundle.physical_plan.get());
}

bool
ExecuteRecursiveOptimizerPlan(QueryDesc *queryDesc,
                              PgYaapQueryState *state,
                              const OptimizerPlanBundle &bundle,
                              const char **failure_reason)
{
	if (failure_reason != nullptr)
		*failure_reason = nullptr;
	if (queryDesc == nullptr || state == nullptr || bundle.physical_plan == nullptr)
	{
		if (failure_reason != nullptr)
			*failure_reason = "pg_yaap: recursive optimizer execution missing inputs";
		return false;
	}

	const auto spool_ops = pipeline::CreateRecursiveMaterializeSpoolOps();
	return pipeline::recursive::RunRecursiveExecutionSession(
		queryDesc,
		state,
		spool_ops,
		[&](pipeline::PipelineEpochRunner &runner,
		    pipeline::recursive::RecursiveSpoolTracker &tracker) -> bool {
			yaap::core::RuntimeValueResolver runtime_resolver =
				[&](const yaap::Expression &expr, yaap::core::Value &out_val) -> bool {
					return EvalOptimizerRuntimeExpr(queryDesc, bundle.type_registry, expr, out_val);
				};

			RecursiveLoweringSession sess{
				queryDesc, state, bundle, runner, tracker, &runtime_resolver, {}, std::nullopt, {}};

			if (bundle.precompiled_cache != nullptr)
			{
				if (!EnsureRecursiveParamsPublished(sess, bundle.precompiled_cache->param_specs))
				{
					if (failure_reason != nullptr)
						*failure_reason = "pg_yaap: failed to bind runtime parameters for recursive CTE";
					return false;
				}
			}

			if (!MaterializeRecursiveSubtree(bundle.physical_plan.get(), sess))
			{
				if (failure_reason != nullptr && *failure_reason == nullptr)
				{
					if (sess.compile_error.empty())
					{
						*failure_reason = "pg_yaap: failed to execute recursive CTE fixpoint";
					}
					else
					{
						const std::string msg =
							"pg_yaap: failed to execute recursive CTE fixpoint: " + sess.compile_error;
						*failure_reason = yaap::postgres::InvokePgKernelCall([&]() {
							return MemoryContextStrdup(state->context, msg.c_str());
						});
					}
				}
				return false;
			}

			auto final_plan = CompileOptimizerPlanWithExternalCtes(
				queryDesc, state, bundle, &sess.external_ctes, &sess.compile_error);
			if (final_plan.empty())
			{
				if (failure_reason != nullptr && *failure_reason == nullptr)
				{
					if (sess.compile_error.empty())
					{
						*failure_reason = "pg_yaap: failed to compile recursive CTE final consumer pipeline";
					}
					else
					{
						const std::string msg =
							"pg_yaap: failed to compile recursive CTE final consumer pipeline: " + sess.compile_error;
						*failure_reason = yaap::postgres::InvokePgKernelCall([&]() {
							return MemoryContextStrdup(state->context, msg.c_str());
						});
					}
				}
				return false;
			}

			const auto spools = BuildExternalSpoolMap(sess.external_ctes);
			return runner.RunEpoch(std::move(final_plan), /*is_final_output_epoch=*/true, &spools);
		},
		failure_reason);
}

namespace compiler_detail {

bool
DryRunValidateRecursiveCtePlan(const OptimizerPlanBundle &bundle,
                               RuntimeParamCollector &collector,
                               std::string *out_failure_reason)
{
	if (bundle.physical_plan == nullptr)
		return false;

	auto heap_res = yaap::core::ChunkMemoryResource::FromOps(
		&yaap::core::DefaultChunkAllocatorOps(), nullptr);
	const bool multi_worker =
		!bundle.requires_leader_only && pg_yaap::GetExecRuntimeConfig().parallel_max_workers > 1;
	const bool partition_probe = pg_yaap::GetExecRuntimeConfig().hash_join_partition_probe;
	std::map<size_t, ExternalCteSpool> dry_external_ctes;
	std::string compile_err;

	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return collector.Bind(expr, out_slot_idx, out_type);
		};

	auto dry_compile_branch = [&](const yaap::PhysicalOperator &branch_op,
	                              const std::vector<yaap::ColumnBinding> &expected_bindings,
	                              const std::vector<ColumnSchema> &target_schema,
	                              const TupleDataLayoutSpec &scan_layout) -> bool {
		PipelineGraphBuilder builder(heap_res);
		CompiledStream br;
		LoweringContext lctx{
			bundle.type_registry,
			&builder,
			nullptr,
			nullptr,
			&dry_external_ctes,
			nullptr,
			&param_binder,
			nullptr,
			&compile_err,
			multi_worker,
			partition_probe,
			nullptr};
		if (!CompileOptimizerNode(branch_op, lctx, br) || !br.valid())
			return false;
		if (!WrapBranchAsMaterializeSink(br, builder, expected_bindings, target_schema, scan_layout))
			return false;
		return !builder.Finalize(br.pipeline_id).empty();
	};

	auto dry_compile_external_mat_cte = [&](const PhysicalMaterializedCTE &cte) -> bool {
		if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.output_bindings.empty())
			return false;
		PipelineGraphBuilder builder(heap_res);
		CompiledStream producer_out;
		LoweringContext lctx{
			bundle.type_registry,
			&builder,
			nullptr,
			nullptr,
			&dry_external_ctes,
			nullptr,
			&param_binder,
			nullptr,
			&compile_err,
			multi_worker,
			partition_probe,
			nullptr};
		if (!CompileOptimizerNode(*cte.children[0], lctx, producer_out) || !producer_out.valid())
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
			if (!LookupNamedExprInputColumn(&bound_expr, &producer_out.outputs,
			                                producer_out.cols, producer_out.schema,
			                                src_ref, src_col) ||
			    src_col == nullptr)
				return false;
			cte_output_schema.push_back(*src_col);
			AppendUniqueColumnRef(src_ref, materialize_cols);
		}
		TupleDataLayoutSpec layout{};
		if (!BuildHashGroupLayout(materialize_cols, producer_out.cols, producer_out.schema,
		                          {}, {}, {}, layout))
			return false;
		pipeline::TupleDataLayoutEnableValidity(&layout);
		const yaap::core::RelOffset layout_off = PackTupleDataLayout(builder.arena(), layout);
		if (layout_off.empty())
			return false;
		const pipeline::OperatorId sink_op_id = builder.AllocOperatorId();
		const pipeline::SharedChannelId sink_ch_id = builder.AllocChannel(
			sink_op_id,
			pipeline::SharedPayloadKind::EXTERNAL_MATERIALIZE,
			pipeline::recursive::kEpochOutputSpoolExternalKey);
		pipeline::OpDescriptor mat_sink{};
		mat_sink.kind = pipeline::OpKind::MATERIALIZE;
		mat_sink.operator_id = sink_op_id;
		mat_sink.shared_channel_id = sink_ch_id;
		mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
		mat_sink.body.materialize.layout = layout_off;
		builder.SetSinkPrebuilt(producer_out.pipeline_id, mat_sink);
		if (builder.Finalize(producer_out.pipeline_id).empty())
			return false;

		dry_external_ctes[cte.table_index.index] = ExternalCteSpool{
			layout,
			InvalidDsaPointer,
			static_cast<uint64_t>(cte.table_index.index),
			std::move(cte_output_schema),
			producer_out.estimated_groups};
		return true;
	};

	std::function<bool(const yaap::PhysicalOperator *)> walk_recursive =
		[&](const yaap::PhysicalOperator *op) -> bool {
			if (op == nullptr)
				return true;
			if (op->type == yaap::PhysicalOperatorType::RECURSIVE_CTE)
			{
				const auto &rec = static_cast<const PhysicalRecursiveCTE &>(*op);
				if (rec.children.size() != 3 ||
				    rec.children[0] == nullptr ||
				    rec.children[1] == nullptr ||
				    rec.children[2] == nullptr)
					return false;
				if (!walk_recursive(rec.children[0].get()) ||
				    !walk_recursive(rec.children[1].get()))
					return false;
				const size_t ncols = rec.output_types.size();
				if (ncols == 0 || ncols > kDataChunkMaxSlots ||
				    rec.output_bindings.size() != ncols ||
				    rec.recursive_output_bindings.size() != ncols)
					return false;
				std::vector<ColumnSchema> scan_schema(ncols);
				for (size_t i = 0; i < ncols; ++i)
				{
					if (!MapLogicalTypeToColumnSchema(
							rec.output_types[i],
							bundle.type_registry,
							static_cast<uint16_t>(i),
							static_cast<int16_t>(i + 1),
							scan_schema[i]))
						return false;
					scan_schema[i].chunk_slot = static_cast<uint16_t>(i);
				}
				TupleDataLayoutSpec scan_layout{};
				if (!BuildColumnOnlyLayout(scan_schema, scan_layout))
					return false;
				const uint32_t est_groups =
					static_cast<uint32_t>(std::max<size_t>(1, rec.estimated_cardinality));
				if (!dry_compile_branch(*rec.children[0], rec.output_bindings, scan_schema, scan_layout))
					return false;
				dry_external_ctes[rec.working_table_index.index] = ExternalCteSpool{
					scan_layout,
					InvalidDsaPointer,
					static_cast<uint64_t>(rec.working_table_index.index),
					scan_schema,
					est_groups};
				const bool step_ok = dry_compile_branch(
					*rec.children[1], rec.recursive_output_bindings, scan_schema, scan_layout);
				dry_external_ctes.erase(rec.working_table_index.index);
				if (!step_ok)
					return false;
				dry_external_ctes[rec.table_index.index] = ExternalCteSpool{
					scan_layout,
					InvalidDsaPointer,
					static_cast<uint64_t>(rec.table_index.index),
					std::move(scan_schema),
					est_groups};
				return walk_recursive(rec.children[2].get());
			}
			if (op->type == yaap::PhysicalOperatorType::MATERIALIZED_CTE)
			{
				const auto &cte = static_cast<const PhysicalMaterializedCTE &>(*op);
				if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr)
					return false;
				if (!walk_recursive(cte.children[0].get()))
					return false;
				if (NodeContainsRecursiveCte(cte.children[1].get()) &&
				    dry_external_ctes.count(cte.table_index.index) == 0)
				{
					if (!dry_compile_external_mat_cte(cte))
						return false;
				}
				return walk_recursive(cte.children[1].get());
			}
			for (const auto &ch : op->children)
			{
				if (!walk_recursive(ch.get()))
					return false;
			}
			return true;
		};

	if (!walk_recursive(bundle.physical_plan.get()))
	{
		if (out_failure_reason != nullptr)
		{
			*out_failure_reason = !compile_err.empty()
				? std::move(compile_err)
				: "recursive CTE branch failed plan-time dry-run pipeline compilation";
		}
		return false;
	}

	PipelineGraphBuilder root_builder(heap_res);
	CompiledStream root_stream;
	LoweringContext root_lctx{
		bundle.type_registry,
		&root_builder,
		nullptr,
		nullptr,
		&dry_external_ctes,
		nullptr,
		&param_binder,
		nullptr,
		&compile_err,
		multi_worker,
		partition_probe,
		nullptr};
	if (!CompileOptimizerNode(*bundle.physical_plan, root_lctx, root_stream) ||
	    !root_stream.valid() ||
	    !AttachOutputSink(root_stream, root_lctx) ||
	    root_builder.Finalize(root_stream.pipeline_id).empty())
	{
		if (out_failure_reason != nullptr)
		{
			*out_failure_reason = !compile_err.empty()
				? std::move(compile_err)
				: "recursive CTE consumer failed plan-time dry-run pipeline compilation";
		}
		return false;
	}
	return true;
}

}  // namespace compiler_detail

}  // namespace pg_yaap
