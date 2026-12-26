#pragma once

#include <algorithm>
#include <cstdint>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/exec_host_ops.hpp"
#include "common/exec_runtime_config.hpp"
#include "compiler/aggregate_lowering.hpp"
#include "compiler/compiled_expr_cache.hpp"
#include "compiler/compile_layout.hpp"
#include "compiler/optimizer_plan_bundle.hpp"
#include "compiler/pipeline_compiler.hpp"
#include "compiler/pipeline_graph_builder.hpp"
#include "compiler/runtime_param_binding.hpp"
#include "expression/expr_compiler.hpp"
#include "functions/function_registry.hpp"
#include "optimizer/physical/physical_plan.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "types/codec_spec.hpp"
#include "types/decimal.hpp"
#include "vector/allocator.hpp"

namespace pg_yaap {

namespace compiler_detail {

inline int32_t
MakeNumericTypmod(int precision, int scale)
{
	return yaap::core::MakePackedNumericTypmod(precision, scale);
}

using yaap::BoundAggregateExpression;
using yaap::BoundCaseExpression;
using yaap::BoundCastExpression;
using yaap::BoundColumnRefExpression;
using yaap::BoundConjunctionExpression;
using yaap::BoundConstantExpression;
using yaap::BoundFunctionExpression;
using yaap::CaseCheck;
using yaap::Expression;
using yaap::ExpressionType;
using yaap::PhysicalCrossProduct;
using yaap::PhysicalCTEScan;
using yaap::PhysicalDelimScan;
using yaap::PhysicalDistinct;
using yaap::PhysicalDummyScan;
using yaap::PhysicalExpandRows;
using yaap::PhysicalFilter;
using yaap::PhysicalHashAggregate;
using yaap::PhysicalHashJoin;
using yaap::PhysicalHeapFetch;
using yaap::PhysicalLimit;
using yaap::PhysicalMaterializedCTE;
using yaap::PhysicalOperator;
using yaap::PhysicalOperatorType;
using yaap::PhysicalOrderBy;
using yaap::PhysicalProjection;
using yaap::PhysicalRangeJoin;
using yaap::PhysicalRecursiveCTE;
using yaap::PhysicalSetOperation;
using yaap::PhysicalTableScan;
using yaap::PhysicalTopN;
using yaap::PhysicalValuesScan;
using yaap::PhysicalWindow;
using yaap::SetOperationType;

using pg_yaap::pipeline::ColumnSchema;
using pg_yaap::pipeline::FilterInputDesc;
using pg_yaap::pipeline::HashJoinFilterInputDesc;
using pg_yaap::pipeline::HashJoinOutputColumnDesc;
using pg_yaap::pipeline::HashJoinOutputSide;
using pg_yaap::pipeline::SortKeyDesc;
using pg_yaap::pipeline::TdcAggKind;
using pg_yaap::pipeline::PackTupleDataLayout;
using pg_yaap::pipeline::TupleDataLayout;
using pg_yaap::pipeline::TupleDataLayoutSpec;
using pg_yaap::pipeline::compiler_layout::BuildColumnOnlyLayout;
using pg_yaap::pipeline::compiler_layout::BuildColumnOnlyLayoutForRefs;
using pg_yaap::pipeline::compiler_layout::BuildHashGroupLayout;
using pg_yaap::pipeline::compiler_layout::BuildHashJoinOutputMappings;
using pg_yaap::pipeline::compiler_layout::BuildOrderedSeqScanColumnsFromTypes;
using pg_yaap::pipeline::compiler_layout::ColumnNumericScale;
using pg_yaap::pipeline::compiler_layout::PackSchemaDescriptor;
using pg_yaap::pipeline::compiler_layout::ColumnRef;
using pg_yaap::pipeline::compiler_layout::ExtractNumericTypmodScale;
using pg_yaap::pipeline::compiler_layout::LookupRawColumn;
using pg_yaap::pipeline::compiler_layout::MapLogicalTypeToColumnSchema;
using pg_yaap::pipeline::compiler_layout::MapProjectedExprSchema;

using yaap::core::kDataChunkMaxSlots;
using yaap::core::kProjectionConstDivisionScale;
using yaap::core::kProjectionDivisionScale;

using yaap::core::IsTransparentCastExprNode;
using yaap::core::IsTransparentCastSpec;
using yaap::core::UnwrapTransparentCastColumn;
using yaap::core::UnwrapTransparentCastExpr;

inline uint32_t
NormalizeSortCollationOid(const yaap::core::LogicalType &expr_lt,
                          const yaap::core::LogicalType &col_lt) noexcept
{
	if (expr_lt.IsStringLike())
	{
		if (expr_lt.SupportsByteOrder())
			return 0u;
		if (expr_lt.collation_tag != 0)
			return expr_lt.collation_tag;
	}
	if (col_lt.IsStringLike())
	{
		if (col_lt.SupportsByteOrder())
			return 0u;
		if (col_lt.collation_tag != 0)
			return col_lt.collation_tag;
	}
	return 0u;
}

struct CompiledStream {
	uint32_t pipeline_id = kInvalidDraftPipeline;
	std::vector<ColumnRef> cols;
	std::vector<ColumnSchema> schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> outputs;
	uint32_t estimated_groups = 0;

	bool valid() const noexcept { return pipeline_id != kInvalidDraftPipeline; }
};

struct DelimScopeEntry {
	const yaap::PhysicalOperator *outer = nullptr;
	const CompiledStream *stream = nullptr;
	uint32_t producer_pipeline_id = kInvalidDraftPipeline;
	yaap::core::RelOffset layout_off{};
	pipeline::SharedChannelId channel_id = pipeline::kInvalidRuntimeId;
	DelimScopeEntry *previous = nullptr;
};

struct CteScopeEntry {
	size_t cte_index = 0;
	std::vector<ColumnSchema> output_schema;
	uint32_t estimated_groups = 0;
	uint32_t producer_pipeline_id = kInvalidDraftPipeline;
	yaap::core::RelOffset layout_off{};
	pipeline::SharedChannelId channel_id = pipeline::kInvalidRuntimeId;
	CteScopeEntry *previous = nullptr;
};

struct RowRefScanSourceInfo {
	uint32_t relid = 0;
	uint8_t is_partitioned = 0;
	uint32_t n_partitions = 0;
	yaap::core::RelSlice<pg_yaap::pipeline::SeqScanPartitionDesc> partitions{};
};

struct LoweringContext {
	const yaap::core::TypeRegistry &type_registry;
	PipelineGraphBuilder *builder = nullptr;
	DelimScopeEntry *delim_head = nullptr;
	CteScopeEntry *cte_head = nullptr;
	const std::map<size_t, ExternalCteSpool> *external_ctes = nullptr;
	const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr;
	const yaap::core::RuntimeParamBinder *runtime_param_binder = nullptr;
	const PreCompiledPlanCache *expr_cache = nullptr;
	std::string *failure_reason = nullptr;
	bool multi_worker = false;
	bool partition_probe = false;
	RuntimePartitionPruneFn runtime_partition_prune_fn = nullptr;
	bool under_streaming_limit = false;
	std::map<std::pair<size_t, size_t>, RowRefScanSourceInfo> rowref_scan_sources{};

	bool Fail(std::string msg) const
	{
		if (failure_reason != nullptr && failure_reason->empty())
			*failure_reason = std::move(msg);
		return false;
	}
};

struct ScopedBoolOverride {
	bool &slot;
	const bool saved;
	ScopedBoolOverride(bool &target, bool val) noexcept : slot(target), saved(target) { slot = val; }
	~ScopedBoolOverride() noexcept { slot = saved; }
	ScopedBoolOverride(const ScopedBoolOverride &) = delete;
	ScopedBoolOverride &operator=(const ScopedBoolOverride &) = delete;
};

struct ScopedDelimScope {
	LoweringContext &lctx;
	DelimScopeEntry entry;

	ScopedDelimScope(LoweringContext &ctx,
	                 const yaap::PhysicalOperator *outer,
	                 const CompiledStream *stream,
	                 uint32_t producer_pipeline_id,
	                 yaap::core::RelOffset layout_off,
	                 pipeline::SharedChannelId channel_id)
		: lctx(ctx),
		  entry{outer, stream, producer_pipeline_id, layout_off, channel_id, ctx.delim_head}
	{
		lctx.delim_head = &entry;
	}

	~ScopedDelimScope()
	{
		lctx.delim_head = entry.previous;
	}

	ScopedDelimScope(const ScopedDelimScope &) = delete;
	ScopedDelimScope &operator=(const ScopedDelimScope &) = delete;
};

struct ScopedCteScope {
	LoweringContext &lctx;
	CteScopeEntry entry;

	ScopedCteScope(LoweringContext &ctx,
	               size_t cte_index,
	               std::vector<ColumnSchema> output_schema,
	               uint32_t estimated_groups,
	               uint32_t producer_pipeline_id,
	               yaap::core::RelOffset layout_off,
	               pipeline::SharedChannelId channel_id)
		: lctx(ctx),
		  entry{cte_index,
		        std::move(output_schema),
		        estimated_groups,
		        producer_pipeline_id,
		        layout_off,
		        channel_id,
		        ctx.cte_head}
	{
		lctx.cte_head = &entry;
	}

	~ScopedCteScope()
	{
		lctx.cte_head = entry.previous;
	}

	ScopedCteScope(const ScopedCteScope &) = delete;
	ScopedCteScope &operator=(const ScopedCteScope &) = delete;
};

/* Plan printer & join helpers (plan_printer.cpp, compile_join.cpp). */
const char *OptimizerOpTypeName(const PhysicalOperator &op);
bool IsScalarPhysicalNode(const PhysicalOperator *op);
std::string FormatCompiledPipelineSummary(const yaap::core::FrozenCompiledPlan &plan);

/* Common helpers (compile_common.cpp). */
uint32_t EstimateHashJoinBuildRows(size_t estimated_rows);
void AppendUniqueColumnRef(const ColumnRef &ref, std::vector<ColumnRef> &out);
void CollectReferencedColumns(const Expression *expr, std::vector<ColumnRef> &out);
bool LookupBindingColumn(const yaap::ColumnBinding &binding,
                         const std::vector<ColumnRef> &cols,
                         const std::vector<ColumnSchema> &schema,
                         ColumnRef &out_ref,
                         const ColumnSchema *&out_col);
bool LookupNamedExprInputColumn(const BoundColumnRefExpression *expr,
                                const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
                                const std::vector<ColumnRef> &cols,
                                const std::vector<ColumnSchema> &schema,
                                ColumnRef &out_ref,
                                const ColumnSchema *&out_col);
void CollectBoundColumnRefs(const Expression *expr,
                            std::vector<const BoundColumnRefExpression *> &out);
bool TryParseLimitCountSpec(const Expression *expr,
                            bool &out_has_limit,
                            uint64_t &out_count,
                            const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr);
bool TryParseLimitOffsetSpec(const Expression *expr,
                             uint64_t &out_offset,
                             const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr);
bool BuildAllTableColumnRefs(const std::vector<yaap::ColumnTypeInfo> &column_types,
                             yaap::TableIndex table_index,
                             std::vector<ColumnRef> &out_cols);
bool BuildProjectedTableColumnRefs(const std::vector<yaap::ColumnTypeInfo> &column_types,
                                   yaap::TableIndex table_index,
                                   const std::vector<yaap::ProjectionIndex> &projected_columns,
                                   std::vector<ColumnRef> &out_cols);
bool LookupOrAddScanFilterInput(const ColumnSchema &col,
                                std::vector<FilterInputDesc> &inputs,
                                uint16_t &out_idx);

/* Expression & aggregate helpers (compile_exprs.cpp). */
using ExprCompileResult = yaap::core::ExprCompileResult;

yaap::core::LogicalType SchemaLogicalType(const ColumnSchema &col);
bool InferOptimizerExprType(const Expression *expr,
                            const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
                            const std::vector<ColumnRef> &cols,
                            const std::vector<ColumnSchema> &schema,
                            yaap::core::LogicalType &out_type);
bool CompileOptimizerExpr(const Expression *expr,
                          yaap::core::ExprProgram &program,
                          uint16_t &next_output_slot,
                          const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
                          const std::vector<ColumnRef> &cols,
                          const std::vector<ColumnSchema> &schema,
                          const std::vector<MaterializedOptExpr> *cache,
                          ExprCompileResult &out,
                          bool force_new_output_slot = false,
                          const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr,
                          const yaap::core::RuntimeParamBinder *runtime_param_binder = nullptr);
bool CompileOptimizerFilterProgram(const std::vector<Expression *> &filters,
                                   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
                                   const std::vector<ColumnRef> &cols,
                                   const std::vector<ColumnSchema> &schema,
                                   yaap::core::ExprProgram &out_program,
                                   const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr,
                                   const yaap::core::RuntimeParamBinder *runtime_param_binder = nullptr,
                                   const PreCompiledPlanCache *expr_cache = nullptr);
uint16_t NextFreeSlot(const std::vector<ColumnSchema> &schema);
bool AppendColumnCastStep(const ColumnSchema &src,
                          const ColumnSchema &dst,
                          uint16_t dst_slot,
                          yaap::core::ExprProgram &cast_prog);
bool BuildOrderedOutputBindingsForRefs(const std::vector<ColumnRef> &requested_refs,
                                       const std::vector<ColumnRef> &raw_refs,
                                       const std::vector<yaap::PhysicalOperator::OutputColumn> &raw_outputs,
                                       std::vector<yaap::PhysicalOperator::OutputColumn> &out_bindings);

bool ApplyCompiledFilters(CompiledStream node,
                          const std::vector<Expression *> &filters,
                          LoweringContext &lctx,
                          CompiledStream &out);

bool CollectJoinKeys(const Expression *expr,
                     const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
                     const std::vector<ColumnRef> &left_cols,
                     const std::vector<ColumnSchema> &left_schema,
                     const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
                     const std::vector<ColumnRef> &right_cols,
                     const std::vector<ColumnSchema> &right_schema,
                     std::vector<ColumnRef> &left_keys,
                     std::vector<ColumnRef> &right_keys,
                     std::vector<Expression *> &residuals);

bool AttachOutputSink(CompiledStream &node,
                      LoweringContext &lctx);

/* Per-node compilers (strictly 1:1 with PhysicalOperatorType). */
bool CompileProjectionFromStream(const PhysicalProjection &projection,
                                 LoweringContext &lctx,
                                 CompiledStream &child,
                                 CompiledStream &out,
                                 uint16_t min_free_slot = 0);
bool CompileProjectionNode(const PhysicalProjection &projection,
                           LoweringContext &lctx,
                           CompiledStream &out);
bool CompileTableScanNode(const PhysicalTableScan &scan,
                          LoweringContext &lctx,
                          CompiledStream &out);
bool CompileHeapFetchNode(const PhysicalHeapFetch &hf,
                          LoweringContext &lctx,
                          CompiledStream &out);
bool CompileDummyScanNode(const PhysicalDummyScan &scan,
                          LoweringContext &lctx,
                          CompiledStream &out);
bool CompileValuesScanNode(const PhysicalValuesScan &scan,
                           LoweringContext &lctx,
                           CompiledStream &out);
bool CompileHashAggregateNode(const PhysicalHashAggregate &agg,
                              LoweringContext &lctx,
                              CompiledStream &out);
bool CompileDistinctNode(const PhysicalDistinct &distinct,
                         LoweringContext &lctx,
                         CompiledStream &out);
bool CompileSetOperationNode(const PhysicalSetOperation &setop,
                             LoweringContext &lctx,
                             CompiledStream &out);
bool CompileWindowNode(const PhysicalWindow &window,
                       LoweringContext &lctx,
                       CompiledStream &out);
bool CompileDelimScanNode(const PhysicalDelimScan &scan,
                          LoweringContext &lctx,
                          CompiledStream &out);
bool CompileMaterializedCteNode(const PhysicalMaterializedCTE &cte,
                                LoweringContext &lctx,
                                CompiledStream &out);
bool CompileCteScanNode(const PhysicalCTEScan &scan,
                        LoweringContext &lctx,
                        CompiledStream &out);
bool CompileHashJoinNode(const PhysicalHashJoin &join,
                         LoweringContext &lctx,
                         CompiledStream &out);
bool CompileRangeJoinNode(const PhysicalRangeJoin &join,
                          LoweringContext &lctx,
                          CompiledStream &out);
bool CompileCrossProductNode(const PhysicalCrossProduct &join,
                             LoweringContext &lctx,
                             CompiledStream &out);
bool CompileOrderByNode(const PhysicalOrderBy &order,
                        LoweringContext &lctx,
                        CompiledStream &out);
bool CompileTopNNode(const PhysicalTopN &topn,
                     LoweringContext &lctx,
                     CompiledStream &out);
bool CompileLimitNode(const PhysicalLimit &limit,
                      LoweringContext &lctx,
                      CompiledStream &out);
bool CompileExpandRowsNode(const PhysicalExpandRows &expand,
                           LoweringContext &lctx,
                           CompiledStream &out);

bool CompileOptimizerNode(const PhysicalOperator &op,
                          LoweringContext &lctx,
                          CompiledStream &out);

bool DryRunValidateRecursiveCtePlan(const OptimizerPlanBundle &bundle,
                                    RuntimeParamCollector &collector,
                                    std::string *out_failure_reason);

}  // namespace compiler_detail
}  // namespace pg_yaap
