#include "compiler/pipeline_compiler_internal.hpp"
#include "compiler/lower_recursive_cte.hpp"
#include "optimizer/physical/physical_plan_printer.hpp"

namespace pg_yaap {

using namespace compiler_detail;

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle)
{
	if (!bundle.cached_explain_text.empty())
		return bundle.cached_explain_text;
	if (bundle.physical_plan.Empty())
		return "NULL";
	std::string out;
	out += "\n";
	out += yaap::FormatPhysicalPlanTree(*bundle.physical_plan.root);
	if (!out.empty() && out.back() == '\n')
		out.pop_back();
	if (bundle.precompiled_cache != nullptr && !bundle.precompiled_cache->cached_plan.empty())
		out += compiler_detail::FormatCompiledPipelineSummary(bundle.precompiled_cache->cached_plan);
	return out;
}

bool
CanReusePrecompiledPlan(const OptimizerPlanBundle &bundle) noexcept
{
	return bundle.precompiled_cache != nullptr &&
	       !bundle.precompiled_cache->cached_plan.empty();
}

std::vector<yaap::core::RuntimeParamSpec>
GetPrecompiledParamSpecs(const OptimizerPlanBundle &bundle)
{
	if (bundle.precompiled_cache == nullptr)
		return {};
	return bundle.precompiled_cache->param_specs;
}

bool
PreCompileOptimizerPlan(OptimizerPlanBundle &bundle,
                        std::string *out_failure_reason,
                        yaap::core::ChunkMemoryResource plan_cache_res,
                        const PrunedScanPartitionMap *pruned_scan_partitions)
{
	if (out_failure_reason != nullptr)
		out_failure_reason->clear();
	if (bundle.physical_plan.Empty())
	{
		if (out_failure_reason != nullptr)
			*out_failure_reason = "physical plan is null";
		return false;
	}

	auto cache = std::make_shared<PreCompiledPlanCache>();
	RuntimeParamCollector collector;
	CollectParamsFromPlan(bundle.physical_plan.root.get(), collector);

	const bool has_recursive_cte = PlanContainsRecursiveCte(bundle);
	const bool requires_runtime_compile =
		has_recursive_cte || PlanRequiresRuntimeCompile(bundle.physical_plan.root.get());

	if (has_recursive_cte)
	{
		if (!compiler_detail::DryRunValidateRecursiveCtePlan(
				bundle, collector, out_failure_reason))
			return false;
	}
	else
	{
		if (plan_cache_res.ops == nullptr)
		{
			plan_cache_res = yaap::core::ChunkMemoryResource::FromOps(
				&yaap::core::DefaultChunkAllocatorOps(), nullptr);
		}
		compiler_detail::PipelineGraphBuilder builder(plan_cache_res);
		compiler_detail::CompiledStream root_stream;
		yaap::core::RuntimeParamBinder param_binder =
			[&](const yaap::Expression &expr,
			    uint32_t &out_slot_idx,
			    yaap::core::LogicalType &out_type) -> bool {
				return collector.Bind(expr, out_slot_idx, out_type);
			};
		std::string compile_reason;
		compiler_detail::LoweringContext lctx{
			bundle.physical_plan.type_registry,
			&builder,
			nullptr,
			nullptr,
			nullptr,
			nullptr,
			&param_binder,
			nullptr,
			&compile_reason,
			requires_runtime_compile ? nullptr : pruned_scan_partitions};
		yaap::core::FrozenCompiledPlan frozen;
		if (compiler_detail::CompileOptimizerNode(*bundle.physical_plan.root, lctx, root_stream) &&
		    root_stream.valid() &&
		    compiler_detail::AttachOutputSink(root_stream, lctx))
		{
			frozen = builder.Finalize(root_stream.pipeline_id);
		}
		if (frozen.empty())
		{
			if (out_failure_reason != nullptr)
			{
				*out_failure_reason = !compile_reason.empty()
					? std::move(compile_reason)
					: "plan-time pipeline lowering produced empty FrozenCompiledPlan";
			}
			return false;
		}
		VerifyCompiledPlanInvariants(
			frozen, root_stream.schema.size(), /*require_output_sink=*/true);
		if (!requires_runtime_compile)
		{
			cache->cached_plan = std::move(frozen);
		}
	}

	cache->param_specs = std::move(collector.specs);
	bundle.precompiled_cache = std::move(cache);
	if (bundle.cached_explain_text.empty())
		bundle.cached_explain_text = DescribeOptimizerPlan(bundle);
	return true;
}

yaap::core::FrozenCompiledPlan
CompileOptimizerPlan(const OptimizerPlanBundle &bundle,
                     const yaap::core::RuntimeValueResolver *runtime_resolver,
                     std::vector<yaap::core::RuntimeParamSpec> &out_param_specs,
                     std::string *out_failure_reason,
                     const PrunedScanPartitionMap *pruned_scan_partitions)
{
	return CompileOptimizerPlanWithExternalCtes(
		bundle,
		runtime_resolver,
		nullptr,
		out_param_specs,
		out_failure_reason,
		pruned_scan_partitions);
}

yaap::core::FrozenCompiledPlan
CompileOptimizerPlanWithExternalCtes(
    const OptimizerPlanBundle &bundle,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    const std::map<size_t, ExternalCteSpool> *external_ctes,
    std::vector<yaap::core::RuntimeParamSpec> &out_param_specs,
    std::string *out_failure_reason,
    const PrunedScanPartitionMap *pruned_scan_partitions)
{
	if (out_failure_reason != nullptr)
		out_failure_reason->clear();
	out_param_specs.clear();
	if (bundle.physical_plan.Empty())
	{
		if (out_failure_reason != nullptr)
			*out_failure_reason = "missing physical plan";
		return yaap::core::FrozenCompiledPlan{};
	}

	std::string local_reason;
	std::string *reason_sink = out_failure_reason != nullptr ? out_failure_reason : &local_reason;

	if (external_ctes == nullptr && CanReusePrecompiledPlan(bundle))
	{
		out_param_specs = bundle.precompiled_cache->param_specs;
		auto cloned = bundle.precompiled_cache->cached_plan.Clone();
		const size_t expected_cols =
			bundle.physical_plan.root != nullptr ? bundle.physical_plan.root->outputs.size() : 0;
		VerifyCompiledPlanInvariants(cloned, expected_cols, /*require_output_sink=*/true);
		return cloned;
	}

	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer plan matched direct pipeline compiler path");

	PipelineGraphBuilder builder;
	CompiledStream node;
	RuntimeParamCollector param_collector;
	if (bundle.precompiled_cache != nullptr)
		param_collector.specs = bundle.precompiled_cache->param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		bundle.physical_plan.type_registry,
		&builder,
		nullptr,
		nullptr,
		external_ctes,
		runtime_resolver,
		&param_binder,
		bundle.precompiled_cache.get(),
		reason_sink,
		pruned_scan_partitions};
	if (!CompileOptimizerNode(*bundle.physical_plan.root, lctx, node) || !node.valid())
	{
		lctx.Fail("root physical operator lowering produced invalid pipeline stream");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (!AttachOutputSink(node, lctx))
	{
		lctx.Fail("failed to attach root OutputSink matching target TupleDesc");
		return yaap::core::FrozenCompiledPlan{};
	}
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		pg_yaap::host_ops::TraceLogf(
			"pg_yaap: pipeline compiler finalized root_pid=%u cols=%zu schema=%zu",
			node.pipeline_id, node.cols.size(), node.schema.size());
	auto frozen = builder.Finalize(node.pipeline_id);
	if (frozen.empty())
	{
		lctx.Fail("PipelineGraphBuilder::Finalize failed (cycle or incomplete pipeline graph)");
		return yaap::core::FrozenCompiledPlan{};
	}
	VerifyCompiledPlanInvariants(frozen, node.schema.size(), /*require_output_sink=*/true);
	out_param_specs = std::move(param_collector.specs);
	return frozen;
}

void
VerifyCompiledPlanInvariants(const yaap::core::FrozenCompiledPlan &plan,
                             size_t expected_output_cols,
                             bool require_output_sink)
{
	auto require_inv = [](bool cond, const char *msg) {
		if (!cond) [[unlikely]]
			throw yaap::InternalPlanInvariantException(msg);
	};

	require_inv(!plan.empty() && plan.data() != nullptr,
	            "VerifyCompiledPlanInvariants: FrozenCompiledPlan is empty");
	const void *base = plan.data();
	const uint32_t total_bytes = plan.size();
	require_inv(reinterpret_cast<uintptr_t>(base) % yaap::core::kCompiledPlanAlignment == 0,
	            "VerifyCompiledPlanInvariants: image base is not 64B-aligned");
	require_inv(total_bytes >= sizeof(pipeline::CompiledPlanHeader) &&
	            (total_bytes % yaap::core::kCompiledPlanAlignment) == 0,
	            "VerifyCompiledPlanInvariants: image size invalid or unaligned");

	const auto *hdr = plan.Header<pipeline::CompiledPlanHeader>();
	require_inv(hdr != nullptr, "VerifyCompiledPlanInvariants: null CompiledPlanHeader");
	require_inv(hdr->magic == yaap::core::kCompiledPlanMagic,
	            "VerifyCompiledPlanInvariants: bad CompiledPlanHeader magic");
	require_inv(hdr->binary_abi_tag == pipeline::kCompiledPlanBinaryAbiTag,
	            "VerifyCompiledPlanInvariants: CompiledPlanHeader binary ABI tag mismatch");
	require_inv(hdr->total_bytes == total_bytes,
	            "VerifyCompiledPlanInvariants: total_bytes mismatch");
	require_inv(hdr->max_alignment == yaap::core::kCompiledPlanAlignment,
	            "VerifyCompiledPlanInvariants: max_alignment mismatch");
	require_inv(hdr->num_pipelines > 0 && hdr->num_meta_pipelines > 0 && hdr->num_events > 0,
	            "VerifyCompiledPlanInvariants: zero pipelines/meta_pipelines/events");
	require_inv(hdr->num_stages >= 2u * hdr->num_pipelines,
	            "VerifyCompiledPlanInvariants: insufficient stage count for pipelines");

	require_inv(hdr->pipelines.count == hdr->num_pipelines,
	            "VerifyCompiledPlanInvariants: pipelines slice count mismatch");
	require_inv(hdr->meta_pipelines.count == hdr->num_meta_pipelines,
	            "VerifyCompiledPlanInvariants: meta_pipelines slice count mismatch");
	require_inv(hdr->events.count == hdr->num_events,
	            "VerifyCompiledPlanInvariants: events slice count mismatch");
	require_inv(hdr->stages.count == hdr->num_stages,
	            "VerifyCompiledPlanInvariants: stages slice count mismatch");
	require_inv(hdr->channels.count == hdr->num_shared_channels,
	            "VerifyCompiledPlanInvariants: channels slice count mismatch");
	require_inv(hdr->runtime_filters.count == hdr->num_runtime_filters,
	            "VerifyCompiledPlanInvariants: runtime_filters slice count mismatch");

	auto resolve_span = [&](const auto &slice, const char *err_msg) {
		try {
			return slice.ResolveSpan(base, total_bytes);
		} catch (const std::exception &) {
			throw yaap::InternalPlanInvariantException(err_msg);
		}
	};

	const auto pipelines = resolve_span(hdr->pipelines,
		"VerifyCompiledPlanInvariants: pipelines RelSlice out of bounds");
	const auto metas = resolve_span(hdr->meta_pipelines,
		"VerifyCompiledPlanInvariants: meta_pipelines RelSlice out of bounds");
	const auto events = resolve_span(hdr->events,
		"VerifyCompiledPlanInvariants: events RelSlice out of bounds");
	const auto stages = resolve_span(hdr->stages,
		"VerifyCompiledPlanInvariants: stages RelSlice out of bounds");
	const auto channels = resolve_span(hdr->channels,
		"VerifyCompiledPlanInvariants: channels RelSlice out of bounds");
	(void) resolve_span(hdr->runtime_filters,
		"VerifyCompiledPlanInvariants: runtime_filters RelSlice out of bounds");

	auto validate_chunk_slot = [&](uint16_t slot, const char *msg) {
		require_inv(slot < yaap::core::kDataChunkMaxSlots, msg);
	};
	auto validate_expr_slot = [&](uint16_t slot, uint16_t max_scratch, const char *msg) {
		if (yaap::core::IsExprScratchSlot(slot))
		{
			require_inv(max_scratch <= yaap::core::kExprMaxScratchSlots &&
			            yaap::core::ExprScratchSlotIndex(slot) < max_scratch,
			            msg);
		}
		else
		{
			require_inv(slot < yaap::core::kDataChunkMaxSlots, msg);
		}
	};
	auto validate_schema = [&](yaap::core::RelOffset off,
	                           bool allow_empty,
	                           const char *msg) -> const pipeline::SchemaDescriptor * {
		if (off.empty())
		{
			require_inv(allow_empty, msg);
			return nullptr;
		}
		const auto *sc = pipeline::ResolveArenaSchema(base, total_bytes, off);
		require_inv(sc != nullptr, msg);
		for (uint16_t c = 0; c < sc->n_columns; ++c)
			validate_chunk_slot(sc->columns[c].chunk_slot,
			                    "VerifyCompiledPlanInvariants: SchemaDescriptor chunk_slot out of range");
		return sc;
	};
	auto validate_layout = [&](yaap::core::RelOffset off,
	                           bool allow_empty,
	                           const char *msg) -> const pipeline::TupleDataLayout * {
		if (off.empty())
		{
			require_inv(allow_empty, msg);
			return nullptr;
		}
		const auto *ly = pipeline::ResolveArenaLayout(base, total_bytes, off);
		require_inv(ly != nullptr, msg);
		const uint64_t cols_end = offsetof(pipeline::TupleDataLayout, columns) +
		                          static_cast<uint64_t>(ly->column_count) * sizeof(pipeline::TdcColumnDesc);
		const uint64_t aggs_end = static_cast<uint64_t>(ly->aggregates_byte_off) +
		                          static_cast<uint64_t>(ly->aggregate_count) * sizeof(pipeline::TdcAggregateDesc);
		const uint64_t ord_end = static_cast<uint64_t>(ly->agg_order_keys_byte_off) +
		                         static_cast<uint64_t>(ly->agg_order_key_count) * sizeof(pipeline::TdcAggOrderKeyDesc);
		const uint64_t dist_end = static_cast<uint64_t>(ly->agg_distinct_byte_off) +
		                          static_cast<uint64_t>(ly->agg_distinct_col_count) * sizeof(pipeline::TdcAggDistinctColDesc);
		require_inv(cols_end <= ly->aggregates_byte_off &&
		            aggs_end <= ly->agg_order_keys_byte_off &&
		            ord_end <= ly->agg_distinct_byte_off &&
		            dist_end <= ly->total_bytes,
		            "VerifyCompiledPlanInvariants: TupleDataLayout internal section offsets corrupted");
		for (uint16_t c = 0; c < ly->column_count; ++c)
		{
			require_inv(ly->columns[c].src_col_idx < yaap::core::kDataChunkMaxSlots ||
			            ly->columns[c].src_col_idx == UINT16_MAX,
			            "VerifyCompiledPlanInvariants: TupleDataLayout src_col_idx out of range");
			require_inv(static_cast<uint64_t>(ly->columns[c].offset) + ly->columns[c].width <= ly->row_width,
			            "VerifyCompiledPlanInvariants: TupleDataLayout column exceeds row_width");
		}
		return ly;
	};
	auto validate_expr_prog = [&](const yaap::core::FlatExprProgramDesc &desc) {
		yaap::core::ExprProgramView view{};
		try {
			view = yaap::core::CompiledPlanArenaBuilder::ResolveExprProgramView(base, total_bytes, desc);
		} catch (const std::exception &) {
			throw yaap::InternalPlanInvariantException(
				"VerifyCompiledPlanInvariants: FlatExprProgramDesc slice out of bounds");
		}
		const uint16_t max_sc = desc.max_scratch_slots;
		for (const auto &ed : view.exprs)
		{
			require_inv(static_cast<uint64_t>(ed.first_step_idx) + ed.n_steps <= view.steps.size(),
			            "VerifyCompiledPlanInvariants: BoundExprDesc step range out of bounds");
			validate_expr_slot(ed.output_slot, max_sc,
			                   "VerifyCompiledPlanInvariants: BoundExprDesc output_slot out of range");
		}
		for (const auto &st : view.steps)
		{
			validate_expr_slot(st.out.slot, max_sc,
			                   "VerifyCompiledPlanInvariants: SerializedExprStep out.slot out of range");
			const uint8_t n_in = st.n_args < yaap::core::kExprStepInlineArgs
				? st.n_args : yaap::core::kExprStepInlineArgs;
			for (uint8_t i = 0; i < n_in; ++i)
			{
				validate_expr_slot(st.inline_args[i].slot, max_sc,
				                   "VerifyCompiledPlanInvariants: SerializedExprStep inline arg slot out of range");
			}
			if (st.n_args > yaap::core::kExprStepInlineArgs)
			{
				const size_t extra_n = static_cast<size_t>(st.n_args - yaap::core::kExprStepInlineArgs);
				require_inv(static_cast<size_t>(st.extra_args_offset) + extra_n <= view.extra_args.size(),
				            "VerifyCompiledPlanInvariants: SerializedExprStep extra_args out of bounds");
				for (size_t i = 0; i < extra_n; ++i)
				{
					validate_expr_slot(view.extra_args[st.extra_args_offset + i].slot, max_sc,
					                   "VerifyCompiledPlanInvariants: SerializedExprStep extra arg slot out of range");
				}
			}
			if (st.kind == yaap::core::StepKind::CONST_BYTES)
			{
				require_inv(static_cast<uint64_t>(st.const_offset) + st.const_len <= view.const_bytes.size(),
				            "VerifyCompiledPlanInvariants: CONST_BYTES out of bounds");
			}
			if (st.kind == yaap::core::StepKind::CALL_SCALAR)
			{
				require_inv(st.func_binding_idx < view.func_bindings.size(),
				            "VerifyCompiledPlanInvariants: CALL_SCALAR func_binding_idx out of bounds");
			}
		}
	};

	auto is_valid_source_kind = [](pipeline::OpKind kind) noexcept -> bool {
		switch (kind)
		{
			case pipeline::OpKind::SEQ_SCAN:
			case pipeline::OpKind::BITMAP_HEAP_SCAN:
			case pipeline::OpKind::INDEX_SCAN:
			case pipeline::OpKind::INDEX_ONLY_SCAN:
			case pipeline::OpKind::DELIM_SCAN:
			case pipeline::OpKind::DUMMY_SCAN:
			case pipeline::OpKind::VALUES_SCAN:
			case pipeline::OpKind::MATERIALIZE:
			case pipeline::OpKind::HASH_AGGREGATE:
			case pipeline::OpKind::PERFECT_HASH_AGGREGATE:
			case pipeline::OpKind::ORDER:
			case pipeline::OpKind::TOP_N:
			case pipeline::OpKind::WINDOW:
			case pipeline::OpKind::HASH_JOIN_SOURCE:
				return true;
			default:
				return false;
		}
	};
	auto is_valid_mid_kind = [](pipeline::OpKind kind) noexcept -> bool {
		switch (kind)
		{
			case pipeline::OpKind::FILTER:
			case pipeline::OpKind::PROJECTION:
			case pipeline::OpKind::LIMIT:
			case pipeline::OpKind::EXPAND_ROWS:
			case pipeline::OpKind::HEAP_FETCH:
			case pipeline::OpKind::STREAMING_WINDOW:
			case pipeline::OpKind::HASH_JOIN:
			case pipeline::OpKind::HASH_JOIN_PROBE:
			case pipeline::OpKind::CROSS_PRODUCT:
			case pipeline::OpKind::RANGE_JOIN:
				return true;
			default:
				return false;
		}
	};
	auto is_valid_sink_kind = [](pipeline::OpKind kind) noexcept -> bool {
		switch (kind)
		{
			case pipeline::OpKind::OUTPUT:
			case pipeline::OpKind::MATERIALIZE:
			case pipeline::OpKind::HASH_AGGREGATE:
			case pipeline::OpKind::PERFECT_HASH_AGGREGATE:
			case pipeline::OpKind::HASH_JOIN:
			case pipeline::OpKind::CROSS_PRODUCT:
			case pipeline::OpKind::RANGE_JOIN:
			case pipeline::OpKind::ORDER:
			case pipeline::OpKind::TOP_N:
			case pipeline::OpKind::WINDOW:
				return true;
			default:
				return false;
		}
	};

	/* 1. Pipeline partition, stage-role placement & dependency bounds */
	uint32_t expected_stage_off = 0;
	for (uint32_t p = 0; p < hdr->num_pipelines; ++p)
	{
		const auto &ps = pipelines[p];
		require_inv(ps.pipeline_id == static_cast<int32_t>(p),
		            "VerifyCompiledPlanInvariants: PipelineSpec pipeline_id mismatch");
		require_inv(ps.stage_count >= 2u && ps.stage_offset == expected_stage_off &&
		            ps.stage_count <= hdr->num_stages - expected_stage_off,
		            "VerifyCompiledPlanInvariants: non-contiguous PipelineSpec stage range");
		const uint32_t stage_end = ps.stage_offset + ps.stage_count;
		require_inv(is_valid_source_kind(stages[ps.stage_offset].kind),
		            "VerifyCompiledPlanInvariants: invalid source OpKind at pipeline start");
		for (uint32_t mid = ps.stage_offset + 1u; mid + 1u < stage_end; ++mid)
		{
			require_inv(is_valid_mid_kind(stages[mid].kind),
			            "VerifyCompiledPlanInvariants: invalid middle OpKind inside pipeline");
		}
		require_inv(is_valid_sink_kind(stages[ps.stage_offset + ps.stage_count - 1u].kind),
		            "VerifyCompiledPlanInvariants: invalid sink OpKind at pipeline end");
		expected_stage_off += ps.stage_count;
		require_inv(ps.meta_pipeline_id < hdr->num_meta_pipelines,
		            "VerifyCompiledPlanInvariants: PipelineSpec meta_pipeline_id out of range");
		const auto deps = resolve_span(ps.depends_on,
			"VerifyCompiledPlanInvariants: PipelineSpec depends_on out of bounds");
		for (uint32_t dep : deps)
		{
			require_inv(dep < hdr->num_pipelines && dep != p,
			            "VerifyCompiledPlanInvariants: invalid PipelineSpec dependency");
		}
		const auto gates = resolve_span(ps.gate_channels,
			"VerifyCompiledPlanInvariants: PipelineSpec gate_channels out of bounds");
		for (uint32_t cid : gates)
		{
			require_inv(cid < hdr->num_shared_channels,
			            "VerifyCompiledPlanInvariants: PipelineSpec gate_channel out of range");
		}
	}
	require_inv(expected_stage_off == hdr->num_stages,
	            "VerifyCompiledPlanInvariants: stage partition does not cover all stages");

	/* 2. Stage & operator-specific arena offset/program bounds */
	for (uint32_t s = 0; s < hdr->num_stages; ++s)
	{
		const auto &st = stages[s];
		require_inv(st.stage_id == s,
		            "VerifyCompiledPlanInvariants: OpDescriptor stage_id mismatch");
		require_inv(st.operator_id < hdr->num_operators,
		            "VerifyCompiledPlanInvariants: OpDescriptor operator_id out of range");
		require_inv(st.shared_channel_id == pipeline::kInvalidRuntimeId ||
		            st.shared_channel_id < hdr->num_shared_channels,
		            "VerifyCompiledPlanInvariants: OpDescriptor shared_channel_id out of range");
		require_inv(st.secondary_channel_id == pipeline::kInvalidRuntimeId ||
		            st.secondary_channel_id < hdr->num_shared_channels,
		            "VerifyCompiledPlanInvariants: OpDescriptor secondary_channel_id out of range");

		switch (st.kind)
		{
			case pipeline::OpKind::SEQ_SCAN:
				(void) validate_schema(st.body.seq_scan.output_schema, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: SEQ_SCAN invalid output_schema");
				(void) resolve_span(st.body.seq_scan.filter_inputs,
				                    "VerifyCompiledPlanInvariants: SEQ_SCAN filter_inputs out of bounds");
				(void) resolve_span(st.body.seq_scan.partitions,
				                    "VerifyCompiledPlanInvariants: SEQ_SCAN partitions out of bounds");
				validate_expr_prog(st.body.seq_scan.filter_program);
				if (st.body.seq_scan.emit_rowref != 0)
					validate_chunk_slot(st.body.seq_scan.rowref_chunk_slot,
					                    "VerifyCompiledPlanInvariants: SEQ_SCAN rowref_chunk_slot out of range");
				break;
			case pipeline::OpKind::HEAP_FETCH:
				(void) validate_schema(st.body.heap_fetch.fetch_schema, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: HEAP_FETCH invalid fetch_schema");
				(void) resolve_span(st.body.heap_fetch.partitions,
				                    "VerifyCompiledPlanInvariants: HEAP_FETCH partitions out of bounds");
				validate_chunk_slot(st.body.heap_fetch.rowref_chunk_slot,
				                    "VerifyCompiledPlanInvariants: HEAP_FETCH rowref_chunk_slot out of range");
				break;
			case pipeline::OpKind::BITMAP_HEAP_SCAN:
				(void) validate_schema(st.body.bitmap_scan.output_schema, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: BITMAP_HEAP_SCAN invalid output_schema");
				(void) resolve_span(st.body.bitmap_scan.bitmap_nodes,
				                    "VerifyCompiledPlanInvariants: BITMAP_HEAP_SCAN bitmap_nodes out of bounds");
				validate_expr_prog(st.body.bitmap_scan.residual_filter_program);
				validate_expr_prog(st.body.bitmap_scan.recheck_filter_program);
				break;
			case pipeline::OpKind::INDEX_SCAN:
			case pipeline::OpKind::INDEX_ONLY_SCAN:
				(void) validate_schema(st.body.index_scan.output_schema, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: INDEX_SCAN invalid output_schema");
				(void) resolve_span(st.body.index_scan.index_keys,
				                    "VerifyCompiledPlanInvariants: INDEX_SCAN index_keys out of bounds");
				validate_expr_prog(st.body.index_scan.residual_filter_program);
				validate_expr_prog(st.body.index_scan.recheck_filter_program);
				break;
			case pipeline::OpKind::VALUES_SCAN:
			{
				(void) validate_schema(st.body.values_scan.output_schema, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: VALUES_SCAN invalid output_schema");
				const auto rps = resolve_span(st.body.values_scan.row_programs,
				                              "VerifyCompiledPlanInvariants: VALUES_SCAN row_programs out of bounds");
				for (const auto &rp : rps)
					validate_expr_prog(rp);
				break;
			}
			case pipeline::OpKind::FILTER:
				validate_expr_prog(st.body.filter.program);
				break;
			case pipeline::OpKind::PROJECTION:
				validate_expr_prog(st.body.project.program);
				break;
			case pipeline::OpKind::HASH_AGGREGATE:
			case pipeline::OpKind::PERFECT_HASH_AGGREGATE:
				(void) validate_layout(st.body.hash_agg.layout, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: HASH_AGGREGATE invalid layout");
				break;
			case pipeline::OpKind::MATERIALIZE:
				(void) validate_layout(st.body.materialize.layout, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: MATERIALIZE invalid layout");
				break;
			case pipeline::OpKind::HASH_JOIN:
			case pipeline::OpKind::HASH_JOIN_PROBE:
			case pipeline::OpKind::HASH_JOIN_SOURCE:
			{
				(void) validate_layout(st.body.hash_join.left_key_layout, /*allow_empty=*/true,
				                       "VerifyCompiledPlanInvariants: HASH_JOIN invalid left_key_layout");
				(void) validate_layout(st.body.hash_join.right_key_layout, /*allow_empty=*/true,
				                       "VerifyCompiledPlanInvariants: HASH_JOIN invalid right_key_layout");
				(void) validate_layout(st.body.hash_join.left_payload_layout, /*allow_empty=*/true,
				                       "VerifyCompiledPlanInvariants: HASH_JOIN invalid left_payload_layout");
				(void) validate_layout(st.body.hash_join.right_payload_layout, /*allow_empty=*/true,
				                       "VerifyCompiledPlanInvariants: HASH_JOIN invalid right_payload_layout");
				const auto outs = resolve_span(st.body.hash_join.output_columns,
				                               "VerifyCompiledPlanInvariants: HASH_JOIN output_columns out of bounds");
				for (const auto &oc : outs)
				{
					if (oc.is_valid())
						validate_chunk_slot(oc.output_chunk_slot,
						                    "VerifyCompiledPlanInvariants: HASH_JOIN output_chunk_slot out of range");
				}
				(void) resolve_span(st.body.hash_join.filter_inputs,
				                    "VerifyCompiledPlanInvariants: HASH_JOIN filter_inputs out of bounds");
				validate_expr_prog(st.body.hash_join.filter_program);
				break;
			}
			case pipeline::OpKind::CROSS_PRODUCT:
			{
				(void) validate_layout(st.body.cross_product.right_payload_layout, /*allow_empty=*/true,
				                       "VerifyCompiledPlanInvariants: CROSS_PRODUCT invalid right_payload_layout");
				const auto outs = resolve_span(st.body.cross_product.output_columns,
				                               "VerifyCompiledPlanInvariants: CROSS_PRODUCT output_columns out of bounds");
				for (const auto &oc : outs)
				{
					if (oc.is_valid())
						validate_chunk_slot(oc.output_chunk_slot,
						                    "VerifyCompiledPlanInvariants: CROSS_PRODUCT output_chunk_slot out of range");
				}
				break;
			}
			case pipeline::OpKind::RANGE_JOIN:
			{
				(void) validate_layout(st.body.range_join.right_payload_layout, /*allow_empty=*/true,
				                       "VerifyCompiledPlanInvariants: RANGE_JOIN invalid right_payload_layout");
				const auto outs = resolve_span(st.body.range_join.output_columns,
				                               "VerifyCompiledPlanInvariants: RANGE_JOIN output_columns out of bounds");
				for (const auto &oc : outs)
				{
					if (oc.is_valid())
						validate_chunk_slot(oc.output_chunk_slot,
						                    "VerifyCompiledPlanInvariants: RANGE_JOIN output_chunk_slot out of range");
				}
				(void) resolve_span(st.body.range_join.filter_inputs,
				                    "VerifyCompiledPlanInvariants: RANGE_JOIN filter_inputs out of bounds");
				validate_expr_prog(st.body.range_join.filter_program);
				break;
			}
			case pipeline::OpKind::ORDER:
				(void) resolve_span(st.body.order.sort_keys,
				                    "VerifyCompiledPlanInvariants: ORDER sort_keys out of bounds");
				(void) validate_layout(st.body.order.key_layout, /*allow_empty=*/true,
				                       "VerifyCompiledPlanInvariants: ORDER invalid key_layout");
				(void) validate_layout(st.body.order.payload_layout, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: ORDER invalid payload_layout");
				break;
			case pipeline::OpKind::TOP_N:
				(void) validate_schema(st.body.top_n.input_schema, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: TOP_N invalid input_schema");
				(void) validate_layout(st.body.top_n.layout, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: TOP_N invalid layout");
				(void) resolve_span(st.body.top_n.sort_keys,
				                    "VerifyCompiledPlanInvariants: TOP_N sort_keys out of bounds");
				break;
			case pipeline::OpKind::WINDOW:
			case pipeline::OpKind::STREAMING_WINDOW:
			{
				(void) validate_layout(st.body.window.layout, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: WINDOW invalid layout");
				(void) resolve_span(st.body.window.partition_keys,
				                    "VerifyCompiledPlanInvariants: WINDOW partition_keys out of bounds");
				(void) resolve_span(st.body.window.order_keys,
				                    "VerifyCompiledPlanInvariants: WINDOW order_keys out of bounds");
				const auto wfs = resolve_span(st.body.window.window_funcs,
				                              "VerifyCompiledPlanInvariants: WINDOW window_funcs out of bounds");
				for (const auto &wf : wfs)
					validate_chunk_slot(wf.out_chunk_slot,
					                    "VerifyCompiledPlanInvariants: WINDOW out_chunk_slot out of range");
				break;
			}
			case pipeline::OpKind::EXPAND_ROWS:
				(void) validate_schema(st.body.expand_rows.schema, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: EXPAND_ROWS invalid schema");
				validate_chunk_slot(st.body.expand_rows.count_slot,
				                    "VerifyCompiledPlanInvariants: EXPAND_ROWS count_slot out of range");
				break;
			case pipeline::OpKind::OUTPUT:
				(void) validate_schema(st.body.output.input_schema, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: OUTPUT invalid input_schema");
				(void) validate_layout(st.body.output.layout, /*allow_empty=*/false,
				                       "VerifyCompiledPlanInvariants: OUTPUT invalid layout");
				break;
			case pipeline::OpKind::DELIM_SCAN:
			case pipeline::OpKind::DUMMY_SCAN:
			case pipeline::OpKind::LIMIT:
				break;
		}
	}

	/* 3. MetaPipeline membership bijection & root sink arity */
	std::vector<uint8_t> pipe_seen_in_meta(hdr->num_pipelines, 0);
	for (uint32_t m = 0; m < hdr->num_meta_pipelines; ++m)
	{
		const auto &ms = metas[m];
		require_inv(ms.meta_pipeline_id == m,
		            "VerifyCompiledPlanInvariants: MetaPipelineSpec meta_pipeline_id mismatch");
		const auto members = resolve_span(ms.pipelines,
			"VerifyCompiledPlanInvariants: MetaPipelineSpec pipelines slice out of bounds");
		require_inv(!members.empty(),
		            "VerifyCompiledPlanInvariants: MetaPipelineSpec has zero member pipelines");
		for (uint32_t pid : members)
		{
			require_inv(pid < hdr->num_pipelines && pipe_seen_in_meta[pid] == 0 &&
			            pipelines[pid].meta_pipeline_id == m,
			            "VerifyCompiledPlanInvariants: MetaPipelineSpec member bijection violated");
			pipe_seen_in_meta[pid] = 1;
		}
		require_inv(ms.sink_pipeline_id == static_cast<int32_t>(members.back()),
		            "VerifyCompiledPlanInvariants: MetaPipelineSpec sink_pipeline_id mismatch");
		const auto &anchor_ps = pipelines[static_cast<uint32_t>(ms.sink_pipeline_id)];
		const auto &anchor_sink = stages[anchor_ps.stage_offset + anchor_ps.stage_count - 1u];
		require_inv(ms.sink_operator_id == anchor_sink.operator_id &&
		            ms.sink_channel_id == anchor_sink.shared_channel_id,
		            "VerifyCompiledPlanInvariants: MetaPipelineSpec sink operator/channel mismatch");
		for (uint32_t pid : members)
		{
			const auto &mps = pipelines[pid];
			const auto &msink = stages[mps.stage_offset + mps.stage_count - 1u];
			require_inv(msink.kind == anchor_sink.kind &&
			            (msink.operator_id == anchor_sink.operator_id ||
			             (msink.shared_channel_id != pipeline::kInvalidRuntimeId &&
			              msink.shared_channel_id == anchor_sink.shared_channel_id)),
			            "VerifyCompiledPlanInvariants: MetaPipeline member pipelines do not share sink");
		}
		require_inv(ms.completion_event_id < hdr->num_events,
		            "VerifyCompiledPlanInvariants: MetaPipelineSpec completion_event_id out of range");
	}
	for (uint32_t p = 0; p < hdr->num_pipelines; ++p)
		require_inv(pipe_seen_in_meta[p] == 1,
		            "VerifyCompiledPlanInvariants: pipeline missing from MetaPipelineSpec");

	{
		const uint32_t root_sink_pid = static_cast<uint32_t>(metas[0].sink_pipeline_id);
		const auto &root_ps = pipelines[root_sink_pid];
		const auto &root_sink = stages[root_ps.stage_offset + root_ps.stage_count - 1u];
		if (require_output_sink)
		{
			require_inv(root_sink.kind == pipeline::OpKind::OUTPUT,
			            "VerifyCompiledPlanInvariants: root MetaPipeline sink is not OUTPUT");
			if (expected_output_cols > 0)
			{
				const auto *sc = pipeline::ResolveArenaSchema(
					base, total_bytes, root_sink.body.output.input_schema);
				const auto *ly = pipeline::ResolveArenaLayout(
					base, total_bytes, root_sink.body.output.layout);
				require_inv(sc != nullptr && ly != nullptr &&
				            sc->n_columns == expected_output_cols &&
				            ly->column_count == expected_output_cols,
				            "VerifyCompiledPlanInvariants: root OUTPUT sink column count mismatch");
			}
		}
		else
		{
			require_inv(root_sink.kind == pipeline::OpKind::MATERIALIZE,
			            "VerifyCompiledPlanInvariants: epoch plan root sink is not MATERIALIZE");
			if (expected_output_cols > 0)
			{
				const auto *ly = pipeline::ResolveArenaLayout(
					base, total_bytes, root_sink.body.materialize.layout);
				require_inv(ly != nullptr && ly->column_count == expected_output_cols,
				            "VerifyCompiledPlanInvariants: epoch MATERIALIZE sink column count mismatch");
			}
		}
	}

	/* 4. SharedChannel bounds */
	for (uint32_t c = 0; c < hdr->num_shared_channels; ++c)
	{
		const auto &ch = channels[c];
		require_inv(ch.owner_operator_id < hdr->num_operators,
		            "VerifyCompiledPlanInvariants: SharedChannelSpec owner_operator_id out of range");
		require_inv(ch.producer_stage_id == pipeline::kInvalidRuntimeId ||
		            ch.producer_stage_id < hdr->num_stages,
		            "VerifyCompiledPlanInvariants: SharedChannelSpec producer_stage_id out of range");
		require_inv(ch.last_consumer_stage_id == pipeline::kInvalidRuntimeId ||
		            ch.last_consumer_stage_id < hdr->num_stages,
		            "VerifyCompiledPlanInvariants: SharedChannelSpec last_consumer_stage_id out of range");
	}

	/* 5. Explicit Event DAG initial_deps parity & Kahn acyclicity */
	std::vector<uint32_t> computed_indeg(hdr->num_events, 0);
	for (uint32_t e = 0; e < hdr->num_events; ++e)
	{
		const auto &ev = events[e];
		require_inv(ev.event_id == e,
		            "VerifyCompiledPlanInvariants: EventSpec event_id mismatch");
		require_inv(ev.pipeline_id >= 0 && static_cast<uint32_t>(ev.pipeline_id) < hdr->num_pipelines,
		            "VerifyCompiledPlanInvariants: EventSpec pipeline_id out of range");
		const auto &ev_ps = pipelines[static_cast<uint32_t>(ev.pipeline_id)];
		require_inv(ev.meta_pipeline_id == ev_ps.meta_pipeline_id,
		            "VerifyCompiledPlanInvariants: EventSpec meta_pipeline_id mismatch");
		require_inv(ev.target_stage_id >= ev_ps.stage_offset &&
		            ev.target_stage_id < ev_ps.stage_offset + ev_ps.stage_count,
		            "VerifyCompiledPlanInvariants: EventSpec target_stage_id outside owning pipeline");
		require_inv(ev.operator_id == stages[ev.target_stage_id].operator_id,
		            "VerifyCompiledPlanInvariants: EventSpec operator_id mismatch");
		const auto succs = resolve_span(ev.successors,
			"VerifyCompiledPlanInvariants: EventSpec successors slice out of bounds");
		for (size_t i = 0; i < succs.size(); ++i)
		{
			const uint32_t succ = succs[i];
			require_inv(succ < hdr->num_events && succ != e,
			            "VerifyCompiledPlanInvariants: EventSpec invalid or self successor");
			for (size_t j = i + 1; j < succs.size(); ++j)
				require_inv(succs[j] != succ,
				            "VerifyCompiledPlanInvariants: EventSpec duplicate successor edge");
			computed_indeg[succ] += 1u;
		}
	}

	std::vector<uint32_t> ready;
	ready.reserve(hdr->num_events);
	for (uint32_t e = 0; e < hdr->num_events; ++e)
	{
		require_inv(computed_indeg[e] == events[e].initial_deps,
		            "VerifyCompiledPlanInvariants: EventSpec initial_deps does not match incoming edges");
		if (computed_indeg[e] == 0)
			ready.push_back(e);
	}
	for (size_t r = 0; r < ready.size(); ++r)
	{
		const auto succs = events[ready[r]].successors.ResolveSpan(base, total_bytes);
		for (uint32_t nxt : succs)
		{
			if (--computed_indeg[nxt] == 0)
				ready.push_back(nxt);
		}
	}
	require_inv(ready.size() == hdr->num_events,
	            "VerifyCompiledPlanInvariants: cycle detected in compiled Event DAG");
}

namespace compiler_detail {

namespace {

bool
CompileOptimizerNodeImpl(const PhysicalOperator &op,
                         LoweringContext &lctx,
                         CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
		pg_yaap::host_ops::TraceLogf(
			"pg_yaap: CompileOptimizerNode op_type=%d outputs=%zu",
			static_cast<int>(op.type),
			op.outputs.size());
	switch (op.type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
			return CompileTableScanNode(static_cast<const PhysicalTableScan &>(op), lctx, out);
		case PhysicalOperatorType::HEAP_FETCH:
			return CompileHeapFetchNode(static_cast<const PhysicalHeapFetch &>(op), lctx, out);
		case PhysicalOperatorType::DUMMY_SCAN:
			return CompileDummyScanNode(static_cast<const PhysicalDummyScan &>(op), lctx, out);
		case PhysicalOperatorType::VALUES_SCAN:
			return CompileValuesScanNode(static_cast<const PhysicalValuesScan &>(op), lctx, out);

		case PhysicalOperatorType::FILTER:
		{
			const auto &filter = static_cast<const PhysicalFilter &>(op);
			if (filter.children.size() != 1 || filter.children[0] == nullptr)
				return false;
			CompiledStream child;
			if (!CompileOptimizerNode(*filter.children[0], lctx, child) || !child.valid())
				return false;
			return ApplyCompiledFilters(std::move(child), filter.expressions, lctx, out);
		}

		case PhysicalOperatorType::PROJECTION:
			return CompileProjectionNode(static_cast<const PhysicalProjection &>(op), lctx, out);

		case PhysicalOperatorType::HASH_GROUP_BY:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileHashAggregateNode(static_cast<const PhysicalHashAggregate &>(op), lctx, out);
		}

		case PhysicalOperatorType::DISTINCT:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileDistinctNode(static_cast<const PhysicalDistinct &>(op), lctx, out);
		}

		case PhysicalOperatorType::SET_OPERATION:
			return CompileSetOperationNode(static_cast<const PhysicalSetOperation &>(op), lctx, out);

		case PhysicalOperatorType::WINDOW:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileWindowNode(static_cast<const PhysicalWindow &>(op), lctx, out);
		}

		case PhysicalOperatorType::HASH_JOIN:
			return CompileHashJoinNode(static_cast<const PhysicalHashJoin &>(op), lctx, out);

		case PhysicalOperatorType::RANGE_JOIN:
			return CompileRangeJoinNode(static_cast<const PhysicalRangeJoin &>(op), lctx, out);

		case PhysicalOperatorType::CROSS_PRODUCT:
			return CompileCrossProductNode(static_cast<const PhysicalCrossProduct &>(op), lctx, out);

		case PhysicalOperatorType::DELIM_SCAN:
			return CompileDelimScanNode(static_cast<const PhysicalDelimScan &>(op), lctx, out);

		case PhysicalOperatorType::MATERIALIZED_CTE:
			return CompileMaterializedCteNode(static_cast<const PhysicalMaterializedCTE &>(op), lctx, out);

		case PhysicalOperatorType::RECURSIVE_CTE:
		{
			const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
			if (rec.children.size() != 3 || rec.children[2] == nullptr ||
			    lctx.external_ctes == nullptr ||
			    lctx.external_ctes->count(rec.table_index.index) == 0)
				return false;
			return CompileOptimizerNode(*rec.children[2], lctx, out);
		}

		case PhysicalOperatorType::CTE_SCAN:
			return CompileCteScanNode(static_cast<const PhysicalCTEScan &>(op), lctx, out);

		case PhysicalOperatorType::ORDER_BY:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileOrderByNode(static_cast<const PhysicalOrderBy &>(op), lctx, out);
		}

		case PhysicalOperatorType::TOP_N:
		{
			ScopedBoolOverride reset_limit(lctx.under_streaming_limit, false);
			return CompileTopNNode(static_cast<const PhysicalTopN &>(op), lctx, out);
		}

		case PhysicalOperatorType::LIMIT:
			return CompileLimitNode(static_cast<const PhysicalLimit &>(op), lctx, out);

		case PhysicalOperatorType::EXPAND_ROWS:
			return CompileExpandRowsNode(static_cast<const PhysicalExpandRows &>(op), lctx, out);

		default:
			return false;
	}
}

}  // namespace

bool
CompileOptimizerNode(const PhysicalOperator &op,
                     LoweringContext &lctx,
                     CompiledStream &out)
{
	if (CompileOptimizerNodeImpl(op, lctx, out) && out.valid())
		return true;
	lctx.Fail(std::string("failed to lower operator ") + OptimizerOpTypeName(op));
	return false;
}

}  // namespace compiler_detail

}  // namespace pg_yaap
