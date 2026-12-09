#pragma once

extern "C" {
#include "postgres.h"
#include "access/table.h"
#include "access/tableam.h"
#include "catalog/namespace.h"
#include "catalog/pg_type_d.h"
#include "datatype/timestamp.h"
#include "executor/executor.h"
#include "fmgr.h"
#include "nodes/miscnodes.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/dsa.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/rel.h"
#include "postgres/compat/pg_compat.h"
}

#include <algorithm>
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

#include "compiler/compiled_expr_cache.hpp"
#include "compiler/compile_layout.hpp"
#include "compiler/pipeline_compiler.hpp"
#include "compiler/pipeline_graph_builder.hpp"
#include "expression/expr_compiler.hpp"
#include "functions/function_registry.hpp"
#include "operators/filter_proj/physical_limit.hpp"
#include "operators/scan/physical_delim_scan.hpp"
#include "operators/sort_window/physical_top_n.hpp"
#include "operators/sort_window/physical_window.hpp"
#include "optimizer/physical/physical_plan.hpp"
#include "postgres/binding/optimizer_plan_bundle.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/types/pg_numeric_layout.h"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "types/decimal.hpp"

namespace pg_yaap {

extern "C" bool pg_yaap_trace_hooks;

namespace compiler_detail {

inline int32
MakeNumericTypmod(int precision, int scale)
{
	return yaap::postgres::PgMakeNumericTypmod(precision, scale);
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
using yaap::PhysicalLimit;
using yaap::PhysicalMaterializedCTE;
using yaap::PhysicalOperator;
using yaap::PhysicalOperatorType;
using yaap::PhysicalOrderBy;
using yaap::PhysicalProjection;
using yaap::PhysicalRecursiveCTE;
using yaap::PhysicalSetOperation;
using yaap::PhysicalTableScan;
using yaap::PhysicalValuesScan;
using yaap::PhysicalWindow;
using yaap::SetOperationType;

using pg_yaap::pipeline::AggFuncDesc;
using pg_yaap::pipeline::ColumnSchema;
using pg_yaap::pipeline::ExprEvalScratchState;
using pg_yaap::pipeline::FilterInputDesc;
using pg_yaap::pipeline::HashJoinFilterInputDesc;
using pg_yaap::pipeline::HashJoinOutputColumnDesc;
using pg_yaap::pipeline::HashJoinOutputSide;
template <typename T>
using PgVector = pg_yaap::PgVector<T>;
using pg_yaap::pipeline::SortKeyDesc;
using pg_yaap::pipeline::TdcAggKind;
using pg_yaap::pipeline::TupleDataCollection;
using pg_yaap::pipeline::TupleDataLayout;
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

using yaap::core::kProjectionConstDivisionScale;
using yaap::core::kProjectionDivisionScale;
constexpr int16_t kAvgNumericExtraScale = 12;

using yaap::core::IsTransparentCastExprNode;
using yaap::core::IsTransparentCastFunctionName;
using yaap::core::IsTransparentCastSpec;
using yaap::core::UnwrapTransparentCastColumn;
using yaap::core::UnwrapTransparentCastExpr;

inline Oid
NormalizeSortCollationOid(const yaap::core::LogicalType &expr_lt,
						  const yaap::core::LogicalType &col_lt)
{
	Oid coll_oid = InvalidOid;
	if (expr_lt.IsStringLike() && expr_lt.collation_tag != 0)
		coll_oid = static_cast<Oid>(expr_lt.collation_tag);
	else if (col_lt.IsStringLike() && col_lt.collation_tag != 0)
		coll_oid = static_cast<Oid>(col_lt.collation_tag);
	if (OidIsValid(coll_oid) && pg_yaap_compat_collation_is_c(coll_oid))
		coll_oid = InvalidOid;
	return coll_oid;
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

struct ExternalCteSpool {
	TupleDataLayout layout{};
	dsa_pointer payload_dp = InvalidDsaPointer;
	uint64_t external_key = 0;
	std::vector<ColumnSchema> output_schema;
	uint32_t estimated_groups = 0;
};

struct RuntimeParamCollector {
	std::vector<yaap::core::RuntimeParamSpec> specs;

	bool Bind(const yaap::Expression &expr,
	          uint32_t &out_slot_idx,
	          yaap::core::LogicalType &out_type);
};

struct LoweringContext {
	QueryDesc *query_desc = nullptr;
	PgYaapQueryState *state = nullptr;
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

	bool Fail(std::string msg) const
	{
		if (failure_reason != nullptr && failure_reason->empty())
			*failure_reason = std::move(msg);
		return false;
	}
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

using MaterializedOptExpr = yaap::core::MaterializedExprSlot;

struct ClassifiedOptimizerAgg {
	AggFuncDesc desc{};
	TdcAggKind kind = TdcAggKind::SUM_INT64;
	pg_yaap::pipeline::TdcListAggSubkind list_subkind = pg_yaap::pipeline::TdcListAggSubkind::NONE;
	int16_t numeric_scale = 0;
	int16_t input_numeric_scale = 0;
	yaap::core::LogicalType out_type = yaap::core::LogicalType::Invalid();
	yaap::core::PhysicalType input_phys = yaap::core::PhysicalType::INT64;
	yaap::core::PhysicalType input2_phys = yaap::core::PhysicalType::INT64;
	yaap::core::PhysicalType output_phys = yaap::core::PhysicalType::INT64;
	bool input_is_string = false;
	uint8_t input_flags = 0;
	uint8_t input2_flags = 0;
	uint16_t agg_flags = 0;
	uint16_t src_col2_idx = UINT16_MAX;
	uint16_t filter_col_idx = UINT16_MAX;
	uint16_t direct_col_idx = UINT16_MAX;
	uint16_t state_width = 0;
	uint16_t state_align = 8;
	Oid collation_oid = InvalidOid;
	Oid elem_type_oid = InvalidOid;
	int32_t elem_typmod = -1;
	uint64_t agg_hash = 0;
	double const_direct_f64 = 0.0;
	std::vector<pg_yaap::pipeline::TdcAggOrderKeyDesc> order_keys;
	std::vector<pg_yaap::pipeline::TdcAggDistinctColDesc> distinct_cols;
};

struct AggBuildState {
	std::vector<AggFuncDesc> agg_funcs;
	std::vector<TdcAggKind> agg_kinds;
	std::vector<int16_t> agg_numeric_scales;
	std::vector<yaap::core::LogicalType> agg_out_types;
	std::vector<yaap::core::PhysicalType> agg_input_phys;
	std::vector<yaap::core::PhysicalType> agg_output_phys;
	std::vector<uint8_t> agg_input_is_string;
	std::vector<uint8_t> agg_input_flags;
	std::vector<uint16_t> agg_state_widths;
	std::vector<uint16_t> agg_state_aligns;
	std::vector<uint64_t> agg_hashes;
	std::vector<Oid> agg_collations;
	std::vector<ClassifiedOptimizerAgg> classified_aggs;
	std::vector<ColumnSchema> group_schemas;
	yaap::core::ExprProgram expr_program;
	std::vector<MaterializedOptExpr> materialized_exprs;
	TupleDataLayout hash_layout{};
	uint32_t perfect_hash_capacity = 0;
};

/* Plan printer helpers (plan_printer.cpp). */
const char *OptimizerJoinOpTypeName(const PhysicalHashJoin &join);
bool IsTopNNode(const PhysicalOperator &op);
const char *OptimizerOpTypeName(const PhysicalOperator &op);
void AppendPlanDetailList(std::string &out, const std::vector<std::string> &details);
const char *OptimizerJoinTypeName(const PhysicalHashJoin &join);
bool IsScalarPhysicalNode(const PhysicalOperator *op);
const char *OptimizerSetOperationName(SetOperationType setop_type);
void CollectReferencedBindings(Expression *expr, std::set<std::pair<size_t, size_t>> &out);
bool HasComplexAggregateInputs(const PhysicalHashAggregate &agg);
bool HasSimpleAggregateInputs(const PhysicalHashAggregate &agg);
std::vector<std::string> SyntheticProjectionDetails(size_t rows, size_t exprs);
bool IsSimplePassThroughProjection(const PhysicalOperator &op);
const PhysicalOperator *StripSimplePassThroughProjections(const PhysicalOperator *op);
const PhysicalOperator *StripSingleExprProjectionOnAggregate(const PhysicalOperator *op);
const PhysicalOperator *UnwrapScalarSubqueryPayload(const PhysicalOperator *op);
void AppendSyntheticPlanNode(const std::string &name,
                             const std::vector<std::string> &details,
                             const std::string &prefix,
                             bool is_last,
                             std::string &out);
std::vector<std::string> OptimizerPlanNodeDetails(const PhysicalOperator &op);
void AppendOptimizerPlanNodeTree(const PhysicalOperator &op,
                                 const std::string &prefix,
                                 bool is_last,
                                 bool is_root,
                                 std::string &out,
                                 const PhysicalOperator *parent = nullptr);

/* Common helpers (compile_common.cpp). */
bool UseInt32CharDecodeForType(Oid type_oid, int32 typmod);
uint32_t EstimateOutputRows(QueryDesc *qd);
uint32_t EstimateResultRows(QueryDesc *qd, uint32_t estimated_groups);
uint32_t EstimateInitialResultRows(QueryDesc *qd, uint32_t estimated_groups);
uint32_t EstimateHashJoinBuildRows(size_t estimated_rows);
void AppendUniqueColumnRef(const ColumnRef &ref, std::vector<ColumnRef> &out);
void CollectReferencedColumns(const Expression *expr, std::vector<ColumnRef> &out);
void CollectReferencedSourceColumns(const Expression *expr,
                                    const PhysicalOperator *source_op,
                                    std::vector<ColumnRef> &out);
void FilterRequestedColumns(const std::vector<ColumnRef> &available,
                            const std::vector<ColumnRef> *required,
                            std::vector<ColumnRef> &out);
bool InferSyntheticParentTableIndex(const std::vector<ColumnRef> *required,
                                    yaap::TableIndex &out_table_index);
std::vector<ColumnRef> BuildParentFacingOutputCols(const std::vector<ColumnRef> &selected_raw_output_cols,
                                                   const std::vector<ColumnRef> *required_output_cols);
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
bool IsComparisonName(const std::string &name);
bool TryParseLimitCountSpec(const Expression *expr,
                            bool &out_has_limit,
                            uint64_t &out_count,
                            const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr);
bool TryParseLimitOffsetSpec(const Expression *expr,
                             uint64_t &out_offset,
                             const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr);
bool BuildAllTableColumnRefs(Oid relid, yaap::TableIndex table_index, std::vector<ColumnRef> &out_cols);
bool BuildProjectedTableColumnRefs(Oid relid,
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
bool ClassifyOptimizerAggregate(const BoundAggregateExpression *agg,
                                const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
                                const std::vector<ColumnRef> &cols,
                                const std::vector<ColumnSchema> &schema,
                                const yaap::core::TypeRegistry &reg,
                                yaap::core::ExprProgram &expr_program,
                                std::vector<MaterializedOptExpr> &materialized_exprs,
                                uint16_t &next_slot,
                                ClassifiedOptimizerAgg &out,
                                const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr,
                                const yaap::core::RuntimeParamBinder *runtime_param_binder = nullptr);
bool BuildOptimizerAggOutput(const PhysicalHashAggregate &agg,
                             const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
                             const std::vector<ColumnRef> &input_cols,
                             const std::vector<ColumnSchema> &input_schema,
                             const AggBuildState &agg_state,
                             const yaap::core::TypeRegistry &reg,
                             std::vector<ColumnRef> &out_cols,
                             std::vector<ColumnSchema> &out_schema);
bool BuildOrderedOutputBindingsForRefs(const std::vector<ColumnRef> &requested_refs,
                                       const std::vector<ColumnRef> &raw_refs,
                                       const std::vector<yaap::PhysicalOperator::OutputColumn> &raw_outputs,
                                       std::vector<yaap::PhysicalOperator::OutputColumn> &out_bindings);

bool ApplyCompiledFilters(CompiledStream node,
                          const std::vector<Expression *> &filters,
                          LoweringContext &lctx,
                          CompiledStream &out);
bool ApplyPostAggregateFilters(CompiledStream node,
                               const PhysicalHashAggregate &source_agg,
                               const std::vector<Expression *> &filters,
                               LoweringContext &lctx,
                               CompiledStream &out);
bool ApplyPipelineFilters(CompiledStream node,
                          const PhysicalOperator *source_op,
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
                      QueryDesc *queryDesc,
                      LoweringContext &lctx);

/* Per-node compilers (compile_scan_agg.cpp, compile_join.cpp, pipeline_compiler.cpp). */
bool CompileProjectionNode(const PhysicalProjection &projection,
                           LoweringContext &lctx,
                           const std::vector<ColumnRef> *required_output_cols,
                           CompiledStream &out);
bool CompileTableScanNode(const PhysicalTableScan &scan,
                          LoweringContext &lctx,
                          const std::vector<ColumnRef> *required_output_cols,
                          CompiledStream &out);
bool CompileDummyScanNode(const PhysicalDummyScan &scan,
                          LoweringContext &lctx,
                          CompiledStream &out);
bool CompileValuesScanNode(const PhysicalValuesScan &scan,
                           LoweringContext &lctx,
                           const std::vector<ColumnRef> *required_output_cols,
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
                       const std::vector<ColumnRef> *required_output_cols,
                       CompiledStream &out);
bool CompileDelimScanNode(const PhysicalDelimScan &scan,
                          LoweringContext &lctx,
                          CompiledStream &out);
bool CompileMaterializedCteNode(const PhysicalMaterializedCTE &cte,
                                LoweringContext &lctx,
                                const std::vector<ColumnRef> *required_output_cols,
                                CompiledStream &out);
bool CompileCteScanNode(const PhysicalCTEScan &scan,
                        LoweringContext &lctx,
                        CompiledStream &out);
bool CompileHashJoinNode(const PhysicalHashJoin &join,
                         LoweringContext &lctx,
                         const std::vector<ColumnRef> *required_output_cols,
                         CompiledStream &out);
bool CompileCrossProductNode(const PhysicalCrossProduct &join,
                             LoweringContext &lctx,
                             const std::vector<ColumnRef> *required_output_cols,
                             CompiledStream &out);

bool EvalOptimizerRuntimeExpr(QueryDesc *queryDesc,
                              const yaap::core::TypeRegistry &reg,
                              const yaap::Expression &expr,
                              yaap::core::Value &out_val);
bool BindAndPublishRuntimeParams(QueryDesc *queryDesc,
                                 PgYaapQueryState *state,
                                 const yaap::core::TypeRegistry &reg,
                                 const std::vector<yaap::core::RuntimeParamSpec> &specs);

yaap::core::FrozenCompiledPlan
CompileOptimizerPlanWithExternalCtes(
    QueryDesc *queryDesc,
    PgYaapQueryState *state,
    const OptimizerPlanBundle &bundle,
    const std::map<size_t, ExternalCteSpool> *external_ctes,
    std::string *out_failure_reason = nullptr);

bool CompileOptimizerNode(const PhysicalOperator &op,
                          LoweringContext &lctx,
                          const std::vector<ColumnRef> *required_output_cols,
                          CompiledStream &out);

}  // namespace compiler_detail
}  // namespace pg_yaap
