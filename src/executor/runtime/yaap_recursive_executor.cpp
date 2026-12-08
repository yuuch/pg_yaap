#include "runtime/yaap_recursive_executor.hpp"
#include "translator/yaap_pipeline_init_internal.hpp"
#include "runtime/pipeline_leader.hpp"
#include "runtime/sink.hpp"
#include "runtime/source.hpp"
#include "vector/chunk_pool.hpp"

extern "C" {
#include "miscadmin.h"
}

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

namespace pg_yaap {

using namespace optimizer_translator_detail;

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
LayoutsCompatible(const TupleDataLayout &a, const TupleDataLayout &b) noexcept
{
	if (a.column_count != b.column_count ||
		a.aggregate_count != b.aggregate_count ||
		a.row_width != b.row_width ||
		a.validity_width != b.validity_width)
		return false;
	for (uint16_t i = 0; i < a.column_count; ++i)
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
LayoutsExactEqual(const TupleDataLayout &a, const TupleDataLayout &b) noexcept
{
	if (!LayoutsCompatible(a, b))
		return false;
	for (uint16_t i = 0; i < a.column_count; ++i)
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

bool
IsIntOrUintCol(const ColumnSchema &cs) noexcept
{
	using yaap::core::PhysicalType;
	if (pipeline::ColumnSchemaIsDecimal(cs) ||
		pipeline::ColumnSchemaIsSingleByteChar(cs) ||
		cs.logical_type.id == yaap::core::LogicalTypeId::BOOLEAN ||
		cs.logical_type.IsDateOrTimestamp())
		return false;
	return cs.storage_phys == PhysicalType::INT16 ||
		   cs.storage_phys == PhysicalType::INT32 ||
		   cs.storage_phys == PhysicalType::UINT32 ||
		   cs.storage_phys == PhysicalType::INT64 ||
		   cs.storage_phys == PhysicalType::INT128;
}

/*
 * Wrap a lowered branch with cast projections if needed so that its positional
 * columns produce the exact same row encoding (TdcColumnKind, scale, flags) as
 * `target_schema` / `scan_layout`. Resolves `expected_bindings` positionally so
 * duplicate output bindings remain distinct columns.
 */
std::unique_ptr<PipelineOperator>
WrapBranchAsMaterializeSink(OptimizerNodeTranslation &br,
							const std::vector<yaap::ColumnBinding> &expected_bindings,
							const std::vector<ColumnSchema> &target_schema,
							const TupleDataLayout &scan_layout,
							dsa_pointer scan_layout_dp,
							dsa_area *dsa,
							dsa_pointer payload_dp,
							dsa_pointer &out_owned_branch_layout_dp)
{
	using yaap::core::PhysicalType;

	out_owned_branch_layout_dp = InvalidDsaPointer;
	const size_t ncols = target_schema.size();
	if (!br.op || expected_bindings.size() != ncols || dsa == nullptr)
		return nullptr;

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
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: recursive CTE branch failed to resolve binding (%zu,%zu)",
					 expected_bindings[c].table_index.index,
					 expected_bindings[c].column_index.index);
			return nullptr;
		}
		effective_schema.push_back(*src_col);
	}

	yaap::core::ExprProgram cast_prog;
	uint8_t next_slot = NextFreeSlot(br.schema);

	for (size_t c = 0; c < ncols; ++c)
	{
		const ColumnSchema &src = effective_schema[c];
		const ColumnSchema &dst = target_schema[c];

		pipeline::TdcColumnKind src_kind{};
		pipeline::TdcColumnKind dst_kind{};
		if (!pipeline::translator_detail::ColumnSchemaToTdc(src, src_kind) ||
			!pipeline::translator_detail::ColumnSchemaToTdc(dst, dst_kind))
			return nullptr;

		const int8_t src_scale = SchemaNumericScale(src);
		const int8_t dst_scale = SchemaNumericScale(dst);
		const uint8_t src_flags = pipeline::translator_detail::ColumnSchemaToTdcFlags(src);
		const uint8_t dst_flags = pipeline::translator_detail::ColumnSchemaToTdcFlags(dst);

		if (src_kind == dst_kind && src_scale == dst_scale && src_flags == dst_flags)
			continue;

		if (next_slot >= kDataChunkMaxSlots)
			return nullptr;

		const uint16_t first_step = static_cast<uint16_t>(cast_prog.steps.size());
		const uint8_t dst_slot = next_slot++;
		const yaap::core::LogicalType src_lt = SchemaLogicalType(src);
		const yaap::core::LogicalType dst_lt = SchemaLogicalType(dst);
		const yaap::core::StepOperand src_op = yaap::core::MakeStepOperand(src.chunk_slot, src_lt);
		const yaap::core::StepOperand dst_op = yaap::core::MakeStepOperand(dst_slot, dst_lt);

		const bool src_is_dec = pipeline::ColumnSchemaIsDecimal(src);
		const bool dst_is_dec = pipeline::ColumnSchemaIsDecimal(dst);
		const bool src_is_char1 = pipeline::ColumnSchemaIsSingleByteChar(src);

		yaap::core::SerializedExprStep step{};
		if (src_is_char1 && dst.storage_phys == PhysicalType::STRING)
		{
			const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				yaap::core::NativeKernelId::kChar1ByteToStr,
				"char1_to_str",
				{src_lt},
				dst_lt);
			step.kind = yaap::core::StepKind::CALL_SCALAR;
			step.func_binding_idx = cast_prog.AddFuncBinding(bf);
			step.bind_data = bf.bind_data;
		}
		else if (IsIntOrUintCol(src) && IsIntOrUintCol(dst))
		{
			if (dst.storage_phys == PhysicalType::INT128)
			{
				step.kind = yaap::core::StepKind::COPY_SLOT;
			}
			else
			{
				const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
					yaap::core::NativeKernelId::kCastIntToInt,
					"cast",
					{src_lt},
					dst_lt);
				step.kind = yaap::core::StepKind::CALL_SCALAR;
				step.func_binding_idx = cast_prog.AddFuncBinding(bf);
				step.bind_data = bf.bind_data;
			}
		}
		else if (IsIntOrUintCol(src) && dst_is_dec)
		{
			const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				yaap::core::NativeKernelId::kCastIntToDec,
				"cast",
				{src_lt},
				dst_lt);
			step.kind = yaap::core::StepKind::CALL_SCALAR;
			step.func_binding_idx = cast_prog.AddFuncBinding(bf);
			step.bind_data = bf.bind_data;
		}
		else if (src_is_dec && dst_is_dec)
		{
			const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				yaap::core::NativeKernelId::kCastDecToDec,
				"cast",
				{src_lt},
				dst_lt);
			step.kind = yaap::core::StepKind::CALL_SCALAR;
			step.func_binding_idx = cast_prog.AddFuncBinding(bf);
			step.bind_data = bf.bind_data;
		}
		else if (src.storage_phys == PhysicalType::FLOAT32 &&
				 dst.storage_phys == PhysicalType::FLOAT64)
		{
			const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				yaap::core::NativeKernelId::kCastFloatToFloat,
				"cast",
				{yaap::core::LogicalType::Real()},
				yaap::core::LogicalType::Double());
			step.kind = yaap::core::StepKind::CALL_SCALAR;
			step.func_binding_idx = cast_prog.AddFuncBinding(bf);
			step.bind_data = bf.bind_data;
		}
		else if (IsIntOrUintCol(src) &&
				 (dst.storage_phys == PhysicalType::FLOAT32 ||
				  dst.storage_phys == PhysicalType::FLOAT64))
		{
			const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				yaap::core::NativeKernelId::kCastIntToFloat,
				"cast",
				{src_lt},
				dst_lt);
			step.kind = yaap::core::StepKind::CALL_SCALAR;
			step.func_binding_idx = cast_prog.AddFuncBinding(bf);
			step.bind_data = bf.bind_data;
		}
		else if (src_is_dec &&
				 (dst.storage_phys == PhysicalType::FLOAT32 ||
				  dst.storage_phys == PhysicalType::FLOAT64))
		{
			const auto bf = yaap::core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				yaap::core::NativeKernelId::kCastDecToFloat,
				"cast",
				{src_lt},
				dst_lt);
			step.kind = yaap::core::StepKind::CALL_SCALAR;
			step.func_binding_idx = cast_prog.AddFuncBinding(bf);
			step.bind_data = bf.bind_data;
		}
		else
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: recursive CTE unsupported column cast phys %d -> %d on col %zu",
					 static_cast<int>(src.storage_phys), static_cast<int>(dst.storage_phys), c);
			return nullptr;
		}

		step.out = dst_op;
		std::vector<yaap::core::StepOperand> args{src_op};
		cast_prog.AppendStep(step, &args);
		cast_prog.exprs.push_back(yaap::core::BoundExprDesc{
			first_step, 1, dst_slot, dst_scale, 0});

		effective_schema[c] = dst;
		effective_schema[c].chunk_slot = dst_slot;
	}

	std::unique_ptr<PipelineOperator> branch_pipe = std::move(br.op);
	if (!cast_prog.exprs.empty())
	{
		const dsa_pointer input_schema_dp = BuildSchemaDescriptorFromColumns(br.schema, dsa);
		if (!DsaPointerIsValid(input_schema_dp))
			return nullptr;
		auto proj_op = std::make_unique<PipelineProjection>(
			input_schema_dp,
			InvalidDsaPointer,
			std::move(cast_prog));
		proj_op->AddChild(std::move(branch_pipe));
		branch_pipe = std::move(proj_op);
	}

	TupleDataLayout branch_layout{};
	if (!BuildColumnOnlyLayout(effective_schema, branch_layout))
		return nullptr;
	if (!LayoutsCompatible(branch_layout, scan_layout))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: recursive CTE branch layout mismatch (row_width %u vs %u)",
				 branch_layout.row_width, scan_layout.row_width);
		return nullptr;
	}

	dsa_pointer use_layout_dp = scan_layout_dp;
	if (!LayoutsExactEqual(branch_layout, scan_layout))
	{
		out_owned_branch_layout_dp = SerializeTupleDataLayout(branch_layout, dsa);
		if (!DsaPointerIsValid(out_owned_branch_layout_dp))
			return nullptr;
		use_layout_dp = out_owned_branch_layout_dp;
	}

	auto sink = std::make_unique<pipeline::PhysicalMaterialize>(
		use_layout_dp,
		payload_dp,
		nullptr,
		InvalidDsaPointer,
		nullptr,
		/*sink_only=*/true);
	sink->AddChild(std::move(branch_pipe));
	return sink;
}

/*
 * Leader-local open-addressing hash set backed by palloc'd TupleDataCollection
 * blocks in a dedicated child MemoryContext for WITH RECURSIVE ... UNION dedup.
 */
class SeenRowSet {
public:
	struct Entry {
		uint64_t hash = 0;
		uint32_t block_idx = 0;
		uint32_t row_idx = UINT32_MAX;
	};

	SeenRowSet(MemoryContext mcxt, const TupleDataLayout &layout, dsa_pointer layout_dp)
		: mcxt_(mcxt),
		  layout_(layout),
		  layout_dp_(layout_dp),
		  blocks_(PgMemoryContextAllocator<pipeline::TupleDataCollection *>(mcxt)),
		  table_(PgMemoryContextAllocator<Entry>(mcxt))
	{
		ResizeTable(1024);
	}

	bool InsertIfNovel(const pipeline::PipelineChunk &chunk,
					   uint16_t chunk_row_idx,
					   pipeline::TupleDataCollection **out_blk,
					   const uint8_t **out_row_ptr)
	{
		const uint64_t h = pipeline::HashGroup(&layout_, chunk, chunk_row_idx);
		const size_t mask = table_.size() - 1u;
		size_t pos = static_cast<size_t>(h) & mask;

		for (;;)
		{
			const Entry &e = table_[pos];
			if (e.row_idx == UINT32_MAX)
				break;
			if (e.hash == h)
			{
				const auto *blk = blocks_[e.block_idx];
				const uint8_t *rp = pipeline::TupleDataCollectionGetRowConst(blk, e.row_idx);
				if (pipeline::MatchGroup(&layout_, blk, rp, chunk, chunk_row_idx))
					return false;
			}
			pos = (pos + 1u) & mask;
		}

		const uint32_t req_heap =
			pipeline::TupleDataCollectionRequiredHeapBytesForChunkRow(&layout_, chunk, chunk_row_idx);
		EnsureBlockCapacity(req_heap);

		const uint32_t blk_idx = static_cast<uint32_t>(blocks_.size() - 1u);
		pipeline::TupleDataCollection *blk = blocks_[blk_idx];
		uint8_t *dst_ptr = nullptr;
		const uint32_t row_idx = pipeline::TupleDataCollectionAppendRow(blk, &dst_ptr);
		if (row_idx == pipeline::TDC_INVALID_ROW_INDEX || dst_ptr == nullptr)
			elog(ERROR, "pg_yaap: recursive UNION dedup block full unexpectedly");

		pipeline::Scatter(&layout_, blk, dst_ptr, chunk, chunk_row_idx);

		table_[pos] = Entry{h, blk_idx, row_idx};
		++size_;
		if (size_ * 10u >= table_.size() * 7u)
			ResizeTable(table_.size() * 2u);

		if (out_blk != nullptr)
			*out_blk = blk;
		if (out_row_ptr != nullptr)
			*out_row_ptr = dst_ptr;
		return true;
	}

private:
	void EnsureBlockCapacity(uint32_t req_heap)
	{
		if (!blocks_.empty() &&
			pipeline::TupleDataCollectionHasSpaceForAppend(blocks_.back(), req_heap))
			return;

		constexpr uint32_t kDefaultBlockRows = 4096u;
		uint32_t row_cap = kDefaultBlockRows;
		uint32_t heap_cap = pipeline::TupleDataCollectionDefaultHeapCapacity(&layout_, row_cap);
		if (req_heap > heap_cap / 2u)
		{
			const uint64_t wanted = static_cast<uint64_t>(req_heap) * 2u + 4096u;
			heap_cap = wanted > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(wanted);
		}
		row_cap = pipeline::TupleDataCollectionClampRowCapacity(
			row_cap, layout_.row_width, heap_cap, 1u);
		const size_t alloc_bytes = pipeline::TupleDataCollectionCheckedAllocSize(
			row_cap, layout_.row_width, heap_cap);

		auto *blk = static_cast<pipeline::TupleDataCollection *>(
			MemoryContextAllocZero(mcxt_, alloc_bytes));
		pipeline::TupleDataCollectionInit(
			blk, row_cap, layout_.row_width, layout_dp_, heap_cap);
		blocks_.push_back(blk);
	}

	void ResizeTable(size_t new_cap)
	{
		pg_yaap::PgVector<Entry> next{PgMemoryContextAllocator<Entry>(mcxt_)};
		next.assign(new_cap, Entry{0, 0, UINT32_MAX});
		const size_t mask = new_cap - 1u;
		for (const Entry &e : table_)
		{
			if (e.row_idx == UINT32_MAX)
				continue;
			size_t pos = static_cast<size_t>(e.hash) & mask;
			while (next[pos].row_idx != UINT32_MAX)
				pos = (pos + 1u) & mask;
			next[pos] = e;
		}
		table_.swap(next);
	}

	MemoryContext mcxt_;
	TupleDataLayout layout_;
	dsa_pointer layout_dp_;
	pg_yaap::PgVector<pipeline::TupleDataCollection *> blocks_;
	pg_yaap::PgVector<Entry> table_;
	size_t size_ = 0;
};

/*
 * Helper driving lazy accumulation into `dst_payload_dp` across one or more
 * Fixpoint rounds, calling FinishLocalSink exactly once before readers consume it.
 */
class LazyMaterializeWriter {
public:
	LazyMaterializeWriter(pipeline::ExecCtx &ctx,
						  dsa_pointer layout_dp,
						  dsa_pointer payload_dp)
		: ctx_(ctx), layout_dp_(layout_dp), payload_dp_(payload_dp) {}

	void WriteChunk(pipeline::PipelineChunk &chunk)
	{
		if (chunk.count == 0)
			return;
		EnsureInit();
		pipeline::OperatorSinkInput in{*gs_, *ls_};
		(void) op_->SinkChunk(ctx_, chunk, in);
	}

	void Finish()
	{
		if (!initialized_)
			return;
		pipeline::OperatorSinkCombineInput comb{ls_.get(), *gs_, UINT32_MAX};
		(void) op_->FinishLocalSink(ctx_, comb);
		ls_.reset();
		gs_.reset();
		op_.reset();
		initialized_ = false;
	}

private:
	void EnsureInit()
	{
		if (initialized_)
			return;
		op_ = std::make_unique<pipeline::PhysicalMaterialize>(
			layout_dp_, payload_dp_, nullptr, InvalidDsaPointer, nullptr, /*sink_only=*/true);
		gs_ = op_->GetGlobalSinkState(ctx_);
		ls_ = op_->GetLocalSinkState(ctx_, *gs_);
		initialized_ = true;
	}

	pipeline::ExecCtx &ctx_;
	dsa_pointer layout_dp_;
	dsa_pointer payload_dp_;
	std::unique_ptr<pipeline::PhysicalMaterialize> op_;
	std::unique_ptr<pipeline::GlobalSinkState> gs_;
	std::unique_ptr<pipeline::LocalSinkState> ls_;
	bool initialized_ = false;
};

struct TrackedSpool {
	dsa_pointer payload_dp = InvalidDsaPointer;
	bool owns_segments = true;
};

struct RecursiveDriverContext {
	QueryDesc *query_desc = nullptr;
	PgYaapQueryState *state = nullptr;
	const OptimizerPlanBundle &bundle;
	pipeline::PipelineEpochRunner &runner;
	const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr;
	std::map<size_t, ExternalCteSpool> external_ctes;
	std::vector<TrackedSpool> tracked_spools;
	bool params_published = false;
	size_t published_param_count = 0;

	dsa_pointer AllocRetainedSpool(bool owns_segments = true)
	{
		dsa_area *dsa = runner.dsa();
		const dsa_pointer dp = pipeline::CreateMaterializeShared(dsa);
		if (!DsaPointerIsValid(dp))
			return InvalidDsaPointer;
		auto *shared = static_cast<pipeline::MaterializeShared *>(dsa_get_address(dsa, dp));
		shared->retain_until_query_end = 1;
		tracked_spools.push_back(TrackedSpool{dp, owns_segments});
		return dp;
	}

	void MarkSpoolBorrowedSegments(dsa_pointer dp)
	{
		for (auto &ts : tracked_spools)
		{
			if (ts.payload_dp == dp)
			{
				ts.owns_segments = false;
				return;
			}
		}
	}

	void RetireSpoolNow(dsa_pointer dp)
	{
		if (!DsaPointerIsValid(dp))
			return;
		dsa_area *dsa = runner.dsa();
		bool owns_segments = true;
		for (size_t i = 0; i < tracked_spools.size(); ++i)
		{
			if (tracked_spools[i].payload_dp == dp)
			{
				owns_segments = tracked_spools[i].owns_segments;
				tracked_spools.erase(tracked_spools.begin() + static_cast<ptrdiff_t>(i));
				break;
			}
		}
		if (owns_segments)
			pipeline::RetireMaterializeShared(runner.leader_ctx(), dp);
		else
			pipeline::FreeMaterializeChainNodesOnly(dsa, dp);
		dsa_free(dsa, dp);
	}

	void RetireAllTracked()
	{
		dsa_area *dsa = runner.dsa();
		for (size_t i = tracked_spools.size(); i-- > 0;)
		{
			const auto &ts = tracked_spools[i];
			if (!DsaPointerIsValid(ts.payload_dp))
				continue;
			if (ts.owns_segments)
				pipeline::RetireMaterializeShared(runner.leader_ctx(), ts.payload_dp);
			else
				pipeline::FreeMaterializeChainNodesOnly(dsa, ts.payload_dp);
			dsa_free(dsa, ts.payload_dp);
		}
		tracked_spools.clear();
		external_ctes.clear();
	}
};

bool MaterializeRecursiveSubtree(const yaap::PhysicalOperator *op, RecursiveDriverContext &rctx);

bool
LowerAndRunBranchEpoch(const yaap::PhysicalOperator &branch_op,
					   const std::vector<yaap::ColumnBinding> &expected_bindings,
					   const std::vector<ColumnSchema> &target_schema,
					   const TupleDataLayout &scan_layout,
					   dsa_pointer scan_layout_dp,
					   dsa_pointer payload_dp,
					   RecursiveDriverContext &rctx)
{
	std::vector<ColumnRef> req_cols;
	req_cols.reserve(expected_bindings.size());
	for (const auto &b : expected_bindings)
		AppendUniqueColumnRef(b, req_cols);

	OptimizerNodeTranslation br;
	RuntimeParamCollector param_collector;
	if (rctx.bundle.precompiled_cache != nullptr)
		param_collector.specs = rctx.bundle.precompiled_cache->param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		rctx.query_desc,
		rctx.state,
		rctx.bundle.type_registry,
		nullptr,
		nullptr,
		&rctx.external_ctes,
		rctx.runtime_resolver,
		&param_binder,
		rctx.bundle.precompiled_cache.get()};
	if (!TranslateOptimizerNode(branch_op, lctx, req_cols.empty() ? nullptr : &req_cols, br) ||
		!br.op)
		return false;
	if (!rctx.params_published || param_collector.specs.size() != rctx.published_param_count)
	{
		if (!BindAndPublishRuntimeParams(rctx.query_desc, rctx.state, rctx.bundle.type_registry, param_collector.specs))
			return false;
		rctx.params_published = true;
		rctx.published_param_count = param_collector.specs.size();
	}

	dsa_pointer owned_branch_layout_dp = InvalidDsaPointer;
	auto sink_op = WrapBranchAsMaterializeSink(
		br, expected_bindings, target_schema, scan_layout, scan_layout_dp,
		rctx.runner.dsa(), payload_dp, owned_branch_layout_dp);
	if (!sink_op)
	{
		if (DsaPointerIsValid(owned_branch_layout_dp))
			dsa_free(rctx.runner.dsa(), owned_branch_layout_dp);
		return false;
	}

	const bool ok = rctx.runner.RunEpoch(std::move(sink_op), /*is_final_output_epoch=*/false);
	if (DsaPointerIsValid(owned_branch_layout_dp))
		dsa_free(rctx.runner.dsa(), owned_branch_layout_dp);
	return ok;
}

bool
MaterializeExternalMaterializedCte(const PhysicalMaterializedCTE &cte, RecursiveDriverContext &rctx)
{
	if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.output_bindings.empty())
		return false;

	dsa_area *dsa = rctx.runner.dsa();
	std::vector<ColumnRef> producer_required;
	producer_required.reserve(cte.output_bindings.size());
	for (const auto &binding : cte.output_bindings)
		AppendUniqueColumnRef(binding, producer_required);

	OptimizerNodeTranslation producer_out;
	RuntimeParamCollector param_collector;
	if (rctx.bundle.precompiled_cache != nullptr)
		param_collector.specs = rctx.bundle.precompiled_cache->param_specs;
	yaap::core::RuntimeParamBinder param_binder =
		[&](const yaap::Expression &expr, uint32_t &out_slot_idx, yaap::core::LogicalType &out_type) -> bool {
			return param_collector.Bind(expr, out_slot_idx, out_type);
		};
	LoweringContext lctx{
		rctx.query_desc,
		rctx.state,
		rctx.bundle.type_registry,
		nullptr,
		nullptr,
		&rctx.external_ctes,
		rctx.runtime_resolver,
		&param_binder,
		rctx.bundle.precompiled_cache.get()};
	if (!TranslateOptimizerNode(*cte.children[0], lctx,
								producer_required.empty() ? nullptr : &producer_required,
								producer_out) ||
		!producer_out.op)
		return false;
	if (!rctx.params_published || param_collector.specs.size() != rctx.published_param_count)
	{
		if (!BindAndPublishRuntimeParams(rctx.query_desc, rctx.state, rctx.bundle.type_registry, param_collector.specs))
			return false;
		rctx.params_published = true;
		rctx.published_param_count = param_collector.specs.size();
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
			return false;
		cte_output_schema.push_back(*src_col);
		AppendUniqueColumnRef(src_ref, materialize_cols);
	}

	TupleDataLayout layout{};
	if (!BuildHashGroupLayout(materialize_cols,
							  producer_out.cols,
							  producer_out.schema,
							  {}, {}, {},
							  layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&layout);
	const dsa_pointer layout_dp = SerializeTupleDataLayout(layout, dsa);
	const dsa_pointer payload_dp = rctx.AllocRetainedSpool(/*owns_segments=*/true);
	if (!DsaPointerIsValid(layout_dp) || !DsaPointerIsValid(payload_dp))
		return false;

	auto spool = std::make_unique<pipeline::PhysicalMaterialize>(
		layout_dp, payload_dp, nullptr, InvalidDsaPointer, nullptr, /*sink_only=*/true);
	spool->AddChild(std::move(producer_out.op));

	if (!rctx.runner.RunEpoch(std::move(spool), /*is_final_output_epoch=*/false))
		return false;

	rctx.external_ctes[cte.table_index.index] = ExternalCteSpool{
		layout_dp,
		payload_dp,
		std::move(cte_output_schema),
		producer_out.estimated_groups};
	return true;
}

bool
ExecuteRecursiveNode(const PhysicalRecursiveCTE &rec, RecursiveDriverContext &rctx)
{
	if (rec.children.size() != 3 ||
		rec.children[0] == nullptr ||
		rec.children[1] == nullptr ||
		rec.children[2] == nullptr)
		return false;

	/* First resolve any nested recursive CTEs inside anchor/recursive subqueries. */
	if (!MaterializeRecursiveSubtree(rec.children[0].get(), rctx) ||
		!MaterializeRecursiveSubtree(rec.children[1].get(), rctx))
		return false;

	const size_t ncols = rec.output_types.size();
	if (ncols == 0 || ncols > kDataChunkMaxSlots ||
		rec.output_bindings.size() != ncols ||
		rec.recursive_output_bindings.size() != ncols)
		return false;

	dsa_area *dsa = rctx.runner.dsa();
	pipeline::ExecCtx &leader_ctx = rctx.runner.leader_ctx();

	std::vector<ColumnSchema> scan_schema(ncols);
	for (size_t i = 0; i < ncols; ++i)
	{
		if (!MapLogicalTypeToColumnSchema(
				rec.output_types[i],
				rctx.bundle.type_registry,
				static_cast<uint8_t>(i),
				static_cast<int16_t>(i + 1),
				scan_schema[i]))
			return false;
		scan_schema[i].chunk_slot = static_cast<uint8_t>(i);
	}

	TupleDataLayout scan_layout{};
	if (!BuildColumnOnlyLayout(scan_schema, scan_layout))
		return false;
	const dsa_pointer scan_layout_dp = SerializeTupleDataLayout(scan_layout, dsa);
	if (!DsaPointerIsValid(scan_layout_dp))
		return false;

	const dsa_pointer accum_dp = rctx.AllocRetainedSpool(/*owns_segments=*/true);
	if (!DsaPointerIsValid(accum_dp))
		return false;

	/* Round 0: materialize non-recursive term. */
	const dsa_pointer round0_dp = rctx.AllocRetainedSpool(/*owns_segments=*/true);
	if (!DsaPointerIsValid(round0_dp))
		return false;
	if (!LowerAndRunBranchEpoch(*rec.children[0], rec.output_bindings, scan_schema,
								scan_layout, scan_layout_dp, round0_dp, rctx))
		return false;

	const uint32_t est_groups = static_cast<uint32_t>(std::max<size_t>(1, rec.estimated_cardinality));
	LazyMaterializeWriter accum_writer(leader_ctx, scan_layout_dp, accum_dp);
	pipeline::LocalChunkPool chunk_pool;

	auto stream_round = [&](dsa_pointer round_dp, auto &&on_chunk) {
		const dsa_pointer src_scan_dp = pipeline::CreateMaterializeScan(dsa);
		{
			pipeline::PhysicalMaterialize src_op(scan_layout_dp, round_dp, nullptr, src_scan_dp);
			auto gs = src_op.GetGlobalSourceState(leader_ctx);
			auto ls = src_op.GetLocalSourceState(leader_ctx, *gs);
			pipeline::OperatorSourceInput src_in{*gs, *ls};
			pipeline::ChunkLease lease = chunk_pool.Acquire();
			for (;;)
			{
				CHECK_FOR_INTERRUPTS();
				lease.chunk->reset();
				if (src_op.GetData(leader_ctx, *lease.chunk, src_in) ==
					pipeline::SourceResultType::FINISHED)
					break;
				if (lease.chunk->count > 0)
					on_chunk(*lease.chunk);
			}
			chunk_pool.Release(&lease);
		}
		dsa_free(dsa, src_scan_dp);
	};

	if (rec.union_all)
	{
		dsa_pointer working_dp = round0_dp;
		for (;;)
		{
			CHECK_FOR_INTERRUPTS();
			auto *ws = static_cast<pipeline::MaterializeShared *>(dsa_get_address(dsa, working_dp));
			const uint64_t r_rows = ws != nullptr ? pg_atomic_read_u64(&ws->total_rows) : 0;
			if (r_rows == 0)
			{
				rctx.RetireSpoolNow(working_dp);
				break;
			}

			bool working_segments_owned = true;
			if (r_rows < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				stream_round(working_dp, [&](pipeline::PipelineChunk &chunk) {
					accum_writer.WriteChunk(chunk);
				});
				working_segments_owned = true;
			}
			else
			{
				pipeline::AppendMaterializeChainsCopy(dsa, accum_dp, working_dp);
				rctx.MarkSpoolBorrowedSegments(working_dp);
				working_segments_owned = false;
			}

			rctx.external_ctes[rec.working_table_index.index] = ExternalCteSpool{
				scan_layout_dp,
				working_dp,
				scan_schema,
				est_groups};

			const dsa_pointer next_raw_dp = rctx.AllocRetainedSpool(/*owns_segments=*/true);
			if (!DsaPointerIsValid(next_raw_dp))
			{
				rctx.external_ctes.erase(rec.working_table_index.index);
				return false;
			}

			const bool ok = LowerAndRunBranchEpoch(
				*rec.children[1], rec.recursive_output_bindings,
				scan_schema, scan_layout, scan_layout_dp, next_raw_dp, rctx);
			rctx.external_ctes.erase(rec.working_table_index.index);
			(void) working_segments_owned;
			rctx.RetireSpoolNow(working_dp);

			if (!ok)
				return false;
			working_dp = next_raw_dp;
		}
	}
	else
	{
		MemoryContext dedup_mcxt = AllocSetContextCreate(
			rctx.runner.leader_mcxt(),
			"pg_yaap recursive union dedup",
			ALLOCSET_DEFAULT_SIZES);
		struct DedupMcxtGuard {
			MemoryContext ctx = nullptr;
			~DedupMcxtGuard()
			{
				if (ctx != nullptr)
					MemoryContextDelete(ctx);
			}
		} dedup_guard{dedup_mcxt};

		bool loop_ok = true;
		{
			SeenRowSet seen(dedup_mcxt, scan_layout, scan_layout_dp);
			dsa_pointer raw_round_dp = round0_dp;
			pipeline::ChunkLease novel_lease = chunk_pool.Acquire();

			for (;;)
			{
				CHECK_FOR_INTERRUPTS();
				auto *rs = static_cast<pipeline::MaterializeShared *>(dsa_get_address(dsa, raw_round_dp));
				const uint64_t r_rows = rs != nullptr ? pg_atomic_read_u64(&rs->total_rows) : 0;
				if (r_rows == 0)
				{
					rctx.RetireSpoolNow(raw_round_dp);
					break;
				}

				const dsa_pointer next_working_dp = rctx.AllocRetainedSpool(/*owns_segments=*/true);
				if (!DsaPointerIsValid(next_working_dp))
				{
					loop_ok = false;
					break;
				}
				LazyMaterializeWriter working_writer(leader_ctx, scan_layout_dp, next_working_dp);
				uint64_t novel_count = 0;

				auto flush_novel = [&]() {
					if (novel_lease.chunk->count == 0)
						return;
					working_writer.WriteChunk(*novel_lease.chunk);
					accum_writer.WriteChunk(*novel_lease.chunk);
					novel_lease.chunk->reset();
				};

				stream_round(raw_round_dp, [&](pipeline::PipelineChunk &in_chunk) {
					if (in_chunk.is_encoded())
						in_chunk.flatten();
					for (uint16_t r = 0; r < in_chunk.count; ++r)
					{
						if ((r & 63u) == 0)
							CHECK_FOR_INTERRUPTS();
						pipeline::TupleDataCollection *blk = nullptr;
						const uint8_t *row_ptr = nullptr;
						if (seen.InsertIfNovel(in_chunk, r, &blk, &row_ptr))
						{
							++novel_count;
							pipeline::Gather(&scan_layout, blk, row_ptr,
											 *novel_lease.chunk, novel_lease.chunk->count, dsa);
							++novel_lease.chunk->count;
							if (novel_lease.chunk->count == PIPELINE_DEFAULT_CHUNK_SIZE)
								flush_novel();
						}
					}
				});

				flush_novel();
				working_writer.Finish();
				rctx.RetireSpoolNow(raw_round_dp);

				if (novel_count == 0)
				{
					rctx.RetireSpoolNow(next_working_dp);
					break;
				}

				rctx.external_ctes[rec.working_table_index.index] = ExternalCteSpool{
					scan_layout_dp,
					next_working_dp,
					scan_schema,
					est_groups};

				const dsa_pointer next_raw_dp = rctx.AllocRetainedSpool(/*owns_segments=*/true);
				if (!DsaPointerIsValid(next_raw_dp))
				{
					rctx.external_ctes.erase(rec.working_table_index.index);
					loop_ok = false;
					break;
				}

				const bool ok = LowerAndRunBranchEpoch(
					*rec.children[1], rec.recursive_output_bindings,
					scan_schema, scan_layout, scan_layout_dp, next_raw_dp, rctx);
				rctx.external_ctes.erase(rec.working_table_index.index);
				rctx.RetireSpoolNow(next_working_dp);

				if (!ok)
				{
					loop_ok = false;
					break;
				}
				raw_round_dp = next_raw_dp;
			}
			chunk_pool.Release(&novel_lease);
		}
		if (!loop_ok)
			return false;
	}

	accum_writer.Finish();

	rctx.external_ctes[rec.table_index.index] = ExternalCteSpool{
		scan_layout_dp,
		accum_dp,
		std::move(scan_schema),
		est_groups};

	return MaterializeRecursiveSubtree(rec.children[2].get(), rctx);
}

bool
MaterializeRecursiveSubtree(const yaap::PhysicalOperator *op, RecursiveDriverContext &rctx)
{
	if (op == nullptr)
		return true;

	if (op->type == yaap::PhysicalOperatorType::RECURSIVE_CTE)
		return ExecuteRecursiveNode(static_cast<const PhysicalRecursiveCTE &>(*op), rctx);

	if (op->type == yaap::PhysicalOperatorType::MATERIALIZED_CTE)
	{
		const auto &cte = static_cast<const PhysicalMaterializedCTE &>(*op);
		if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr)
			return false;
		if (!MaterializeRecursiveSubtree(cte.children[0].get(), rctx))
			return false;
		if (NodeContainsRecursiveCte(cte.children[1].get()) &&
			rctx.external_ctes.count(cte.table_index.index) == 0)
		{
			if (!MaterializeExternalMaterializedCte(cte, rctx))
				return false;
		}
		return MaterializeRecursiveSubtree(cte.children[1].get(), rctx);
	}

	for (const auto &ch : op->children)
	{
		if (!MaterializeRecursiveSubtree(ch.get(), rctx))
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

	auto driver = [&](pipeline::PipelineEpochRunner &runner) -> bool {
		yaap::core::RuntimeValueResolver runtime_resolver =
			[&](const yaap::Expression &expr, yaap::core::Value &out_val) -> bool {
				return EvalOptimizerRuntimeExpr(queryDesc, bundle.type_registry, expr, out_val);
			};

		RecursiveDriverContext rctx{queryDesc, state, bundle, runner, &runtime_resolver, {}, {}, false, 0};
		struct SpoolCleanupGuard {
			RecursiveDriverContext *ctx;
			~SpoolCleanupGuard()
			{
				if (ctx != nullptr)
					ctx->RetireAllTracked();
			}
		} spool_guard{&rctx};

		if (bundle.precompiled_cache != nullptr)
		{
			if (!BindAndPublishRuntimeParams(queryDesc, state, bundle.type_registry, bundle.precompiled_cache->param_specs))
			{
				if (failure_reason != nullptr)
					*failure_reason = "pg_yaap: failed to bind runtime parameters for recursive CTE";
				return false;
			}
			rctx.params_published = true;
			rctx.published_param_count = bundle.precompiled_cache->param_specs.size();
		}

		if (!MaterializeRecursiveSubtree(bundle.physical_plan.get(), rctx))
		{
			if (failure_reason != nullptr && *failure_reason == nullptr)
				*failure_reason = "pg_yaap: failed to execute recursive CTE fixpoint";
			return false;
		}

		auto final_root = BuildPipelineFromOptimizerPlanWithExternalCtes(
			queryDesc, state, bundle, &rctx.external_ctes);
		if (!final_root)
		{
			if (failure_reason != nullptr && *failure_reason == nullptr)
				*failure_reason = "pg_yaap: failed to lower recursive CTE final consumer pipeline";
			return false;
		}

		return runner.RunEpoch(std::move(final_root), /*is_final_output_epoch=*/true);
	};

	return pipeline::PgYaapPipelineRunWithDriver(queryDesc, state, driver, failure_reason);
}

}  // namespace pg_yaap
