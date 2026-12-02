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
#include "utils/rel.h"
#include "adapter/postgres/compat/pg_compat.h"

extern Datum numeric_mul(PG_FUNCTION_ARGS);
extern Datum numeric_int8(PG_FUNCTION_ARGS);
}

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "yaap_pipeline_init.hpp"
#include "expression/expr_executor.hpp"
#include "functions/function_registry.hpp"
#include "optimizer/physical/physical_plan.hpp"
#include "optimizer_registry.hpp"
#include "parallel/pipeline/output_sink.hpp"
#include "parallel/pipeline/physical_delim_scan.hpp"
#include "parallel/pipeline/physical_cross_product.hpp"
#include "parallel/pipeline/physical_filter.hpp"
#include "parallel/pipeline/physical_hash_aggregate.hpp"
#include "parallel/pipeline/physical_hash_join.hpp"
#include "parallel/pipeline/physical_perfect_hash_aggregate.hpp"
#include "parallel/pipeline/physical_projection.hpp"
#include "parallel/pipeline/physical_seq_scan.hpp"
#include "parallel/pipeline/physical_top_n.hpp"
#include "parallel/pipeline/physical_window.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "parallel/pipeline/translator_internal.hpp"
#include "parallel/pipeline/tuple_data_collection.hpp"

namespace pg_yaap {

extern "C" bool pg_yaap_trace_hooks;

namespace optimizer_translator_detail {

inline int32
MakeNumericTypmod(int precision, int scale)
{
return yaap::adapter::postgres::PgMakeNumericTypmod(precision, scale);
}

using yaap::BoundAggregateExpression;
using yaap::BoundColumnRefExpression;
using yaap::BoundConjunctionExpression;
using yaap::BoundConstantExpression;
using yaap::BoundFunctionExpression;
using yaap::Expression;
using yaap::ExpressionType;
using yaap::PhysicalCrossProduct;
using yaap::PhysicalCTEScan;
using yaap::PhysicalDelimScan;
using yaap::PhysicalDistinct;
using yaap::PhysicalFilter;
using yaap::PhysicalHashAggregate;
using yaap::PhysicalHashJoin;
using yaap::PhysicalLimit;
using yaap::PhysicalMaterializedCTE;
using yaap::PhysicalOperator;
using yaap::PhysicalOperatorType;
using yaap::PhysicalOrderBy;
using yaap::PhysicalProjection;
using yaap::PhysicalSetOperation;
using yaap::PhysicalTableScan;
using yaap::PhysicalWindow;
using yaap::SetOperationType;

using pg_yaap::pipeline::AggFuncDesc;
using pg_yaap::pipeline::ColumnSchema;
using pg_yaap::pipeline::FilterExprDesc;
using pg_yaap::pipeline::FilterInputDesc;
using pg_yaap::pipeline::FilterStep;
using pg_yaap::pipeline::FilterStepOp;
using pg_yaap::pipeline::HashJoinFilterInputDesc;
using pg_yaap::pipeline::HashJoinOutputColumnDesc;
using pg_yaap::pipeline::HashJoinOutputSide;
using OutputSink = pg_yaap::pipeline::OutputSink;
template <typename T>
using PgVector = pg_yaap::PgVector<T>;
using PipelineOperator = pg_yaap::pipeline::PhysicalOperator;
using PipelineDelimScan = pg_yaap::pipeline::PhysicalDelimScan;
using PipelineCrossProduct = pg_yaap::pipeline::PhysicalCrossProduct;
using PipelineFilter = pg_yaap::pipeline::PhysicalFilter;
using PipelineHashAggregate = pg_yaap::pipeline::PhysicalHashAggregate;
using PipelineHashJoin = pg_yaap::pipeline::PhysicalHashJoin;
using PipelinePerfectHashAggregate = pg_yaap::pipeline::PhysicalPerfectHashAggregate;
using PipelineProjection = pg_yaap::pipeline::PhysicalProjection;
using PipelineSeqScan = pg_yaap::pipeline::PhysicalSeqScan;
using PipelineTopN = pg_yaap::pipeline::PhysicalTopN;
using PipelineWindow = pg_yaap::pipeline::PhysicalWindow;
using pg_yaap::pipeline::QualOp;
using pg_yaap::pipeline::SortKeyDesc;
using pg_yaap::pipeline::TdcAggKind;
using pg_yaap::pipeline::TupleDataCollection;
using pg_yaap::pipeline::TupleDataLayout;
using pg_yaap::pipeline::translator_detail::BuildAggOutputSchemaDescriptor;
using pg_yaap::pipeline::translator_detail::BuildColumnOnlyLayout;
using pg_yaap::pipeline::translator_detail::BuildColumnOnlyLayoutForRefs;
using pg_yaap::pipeline::translator_detail::BuildHashGroupLayout;
using pg_yaap::pipeline::translator_detail::BuildHashJoinOutputMappings;
using pg_yaap::pipeline::translator_detail::BuildOrderedSeqScanColumnsFromTypes;
using pg_yaap::pipeline::translator_detail::BuildSchemaDescriptorFromColumns;
using pg_yaap::pipeline::translator_detail::ColumnNumericScale;
using pg_yaap::pipeline::translator_detail::ColumnRef;
using pg_yaap::pipeline::translator_detail::ExtractNumericTypmodScale;
using pg_yaap::pipeline::translator_detail::MapLogicalTypeToColumnSchema;
using pg_yaap::pipeline::translator_detail::MapProjectedExprSchema;
using pg_yaap::pipeline::translator_detail::LookupRawColumn;
using pg_yaap::pipeline::translator_detail::Pow10Int64;
using pg_yaap::pipeline::translator_detail::RescaleInt64Constant;

constexpr int8_t kProjectionDivisionScale = 16;
constexpr int8_t kProjectionConstDivisionScale = 6;
constexpr int16_t kAvgNumericExtraScale = 12;

inline bool
IsTransparentCastFunctionName(const std::string &function_name)
{
	return function_name == "text" ||
	       function_name == "varchar" ||
	       function_name == "bpchar" ||
	       function_name == "char" ||
	       function_name == "int8" ||
	       function_name == "int4" ||
	       function_name == "int2" ||
	       function_name == "numeric" ||
	       function_name == "float8" ||
	       function_name == "float4";
}

inline bool
IsTransparentCastExprNode(const BoundFunctionExpression *func)
{
	if (func == nullptr || func->children.size() != 1 || func->children[0] == nullptr)
		return false;
	const auto &src = func->children[0]->return_type;
	const auto &dst = func->return_type;
	/* PG "char" (TINYINT) casts (i4tochar, chartoi4, text_char, char_text)
	 * change signedness or octal-escape representation and are never transparent
	 * across different LogicalTypeIds. */
	if ((src.id == yaap::core::LogicalTypeId::TINYINT ||
		 dst.id == yaap::core::LogicalTypeId::TINYINT) &&
		src.id != dst.id)
		return false;
	if (IsTransparentCastFunctionName(func->function_name))
		return true;
	if (func->function_name != "cast")
		return false;
	const auto kid = func->bound_fn.native_kernel_id;
	switch (kid)
	{
		case yaap::core::NativeKernelId::kCastReinterpret:
		case yaap::core::NativeKernelId::kCastBpcharTrim:
		case yaap::core::NativeKernelId::kChar1ByteToStr:
		case yaap::core::NativeKernelId::kCastIntToDec:
		case yaap::core::NativeKernelId::kCastDecToDec:
		case yaap::core::NativeKernelId::kCastIntToFloat:
		case yaap::core::NativeKernelId::kCastFloatToFloat:
		case yaap::core::NativeKernelId::kCastDecToFloat:
			return true;
		case yaap::core::NativeKernelId::kCastIntToInt:
		{
			const auto &src = func->children[0]->return_type;
			const auto &dst = func->return_type;
			if (src.id == yaap::core::LogicalTypeId::BOOLEAN ||
				dst.id == yaap::core::LogicalTypeId::BOOLEAN)
				return false;
			const uint16_t sw = yaap::core::PhysicalTypeByteWidth(src.physical_type);
			const uint16_t dw = yaap::core::PhysicalTypeByteWidth(dst.physical_type);
			return src.id == dst.id ||
				   (src.IsSignedIntegral() && dst.IsSignedIntegral() && dw >= sw) ||
				   (src.id == yaap::core::LogicalTypeId::UINTEGER && dst.IsSignedIntegral() && dw > 4);
		}
		default:
			return false;
	}
}

inline const Expression *
UnwrapTransparentCastExpr(const Expression *expr)
{
	while (true)
	{
		const auto *func = dynamic_cast<const BoundFunctionExpression *>(expr);
		if (!IsTransparentCastExprNode(func))
			return expr;
		expr = func->children[0].get();
	}
}

inline const BoundColumnRefExpression *
UnwrapTransparentCastColumn(const Expression *expr)
{
	return dynamic_cast<const BoundColumnRefExpression *>(UnwrapTransparentCastExpr(expr));
}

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

struct TypeRegistryContext {
	static inline thread_local const yaap::core::TypeRegistry *current = nullptr;
	const yaap::core::TypeRegistry *previous = nullptr;

	explicit TypeRegistryContext(const yaap::core::TypeRegistry *reg) noexcept
		: previous(current)
	{
		current = reg;
	}

	~TypeRegistryContext() noexcept
	{
		current = previous;
	}
};

inline const yaap::core::TypeRegistry &
CurrentTypeRegistry() noexcept
{
	if (TypeRegistryContext::current != nullptr)
		return *TypeRegistryContext::current;
	static const yaap::core::TypeRegistry empty_reg;
	return empty_reg;
}

struct SupportContext {
std::vector<std::string> stack;
const yaap::core::TypeRegistry *type_registry = nullptr;
};

struct MaterializedOptExpr {
const Expression *expr = nullptr;
yaap::core::LogicalType type{};
yaap::core::PhysicalType phys = yaap::core::PhysicalType::INT64;
int8_t scale = 0;
uint8_t slot = 0;
};

struct AggBuildState {
std::vector<AggFuncDesc> agg_funcs;
std::vector<TdcAggKind> agg_kinds;
std::vector<int16_t> agg_numeric_scales;
std::vector<yaap::core::LogicalType> agg_out_types;
std::vector<yaap::core::PhysicalType> agg_input_phys;
std::vector<yaap::core::PhysicalType> agg_output_phys;
std::vector<uint8_t> agg_input_is_string;
std::vector<ColumnSchema> group_schemas;
yaap::core::ExprProgram expr_program;
std::vector<MaterializedOptExpr> materialized_exprs;
TupleDataLayout hash_layout{};
uint32_t perfect_hash_capacity = 0;
};

struct OptimizerNodeTranslation {
std::unique_ptr<PipelineOperator> op;
std::vector<ColumnRef> cols;
std::vector<ColumnSchema> schema;
std::vector<yaap::PhysicalOperator::OutputColumn> outputs;
std::vector<SortKeyDesc> final_sort_keys;
uint64_t limit_count = 0;
uint64_t limit_offset = 0;
uint32_t estimated_groups = 0;
};

struct DelimMaterializeContext {
 const yaap::PhysicalOperator *outer = nullptr;
 OptimizerNodeTranslation *translation = nullptr;
 pipeline::PhysicalMaterialize *producer = nullptr;
 DelimMaterializeContext *previous = nullptr;
 inline static thread_local DelimMaterializeContext *current = nullptr;
 DelimMaterializeContext(const yaap::PhysicalOperator *outer, OptimizerNodeTranslation *translation,
                         pipeline::PhysicalMaterialize *producer)
  : outer(outer), translation(translation), producer(producer), previous(current) { current=this; }
 ~DelimMaterializeContext() { current=previous; }
};

struct CteMaterializeContext {
 size_t cte_index = 0;
 std::vector<ColumnSchema> output_schema;
 uint32_t estimated_groups = 0;
 std::unique_ptr<pipeline::PhysicalMaterialize> producer_owner;
 pipeline::PhysicalMaterialize *producer_raw = nullptr;
 CteMaterializeContext *previous = nullptr;
 inline static thread_local CteMaterializeContext *current = nullptr;
 CteMaterializeContext(size_t cte_index,
                       std::vector<ColumnSchema> output_schema,
                       uint32_t estimated_groups,
                       std::unique_ptr<pipeline::PhysicalMaterialize> producer_owner)
  : cte_index(cte_index),
    output_schema(std::move(output_schema)),
    estimated_groups(estimated_groups),
    producer_owner(std::move(producer_owner)),
    producer_raw(this->producer_owner.get()),
    previous(current) { current = this; }
 ~CteMaterializeContext() { current = previous; }
};

std::string
CurrentSupportPath(const SupportContext &ctx);

OptimizerPlanSupportStatus
MakeSupportOk();

OptimizerPlanSupportStatus
MakeSupportError(const SupportContext &ctx, const char *detail);

OptimizerPlanSupportStatus
AnalyzeChildren(const PhysicalOperator &op, SupportContext &ctx, size_t expected_children);

OptimizerPlanSupportStatus
AnalyzeTableScanNode(const PhysicalTableScan &scan, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeFilterNode(const PhysicalFilter &filter, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeLimitNode(const PhysicalLimit &limit, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeProjectionNode(const PhysicalProjection &projection, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeHashJoinNode(const PhysicalHashJoin &join, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeCrossProductNode(const PhysicalCrossProduct &join, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeHashAggregateNode(const PhysicalHashAggregate &agg, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeDelimScanNode(const PhysicalDelimScan &scan, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeMaterializedCteNode(const PhysicalMaterializedCTE &cte, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeCteScanNode(const PhysicalCTEScan &scan, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeOrderByNode(const PhysicalOrderBy &order, SupportContext &ctx);

OptimizerPlanSupportStatus
AnalyzeOptimizerPlanNode(const PhysicalOperator &op, SupportContext &ctx);

const char *
OptimizerJoinOpTypeName(const PhysicalHashJoin &join);

bool
IsTopNNode(const PhysicalOperator &op);

const char *
OptimizerOpTypeName(const PhysicalOperator &op);

void
AppendPlanDetailList(std::string &out, const std::vector<std::string> &details);

const char *
OptimizerJoinTypeName(const PhysicalHashJoin &join);

const char *
OptimizerSetOperationName(SetOperationType setop_type);

void
CollectReferencedBindings(Expression *expr, std::set<std::pair<size_t, size_t>> &out);

bool
HasComplexAggregateInputs(const PhysicalHashAggregate &agg);

bool
HasSimpleAggregateInputs(const PhysicalHashAggregate &agg);

std::vector<std::string>
SyntheticProjectionDetails(size_t rows, size_t exprs);

bool
IsSimplePassThroughProjection(const PhysicalOperator &op);

const PhysicalOperator *
StripSimplePassThroughProjections(const PhysicalOperator *op);

const PhysicalOperator *
StripSingleExprProjectionOnAggregate(const PhysicalOperator *op);

const PhysicalOperator *
UnwrapScalarSubqueryPayload(const PhysicalOperator *op);

void
AppendSyntheticPlanNode(const std::string &name,
						   const std::vector<std::string> &details,
						   const std::string &prefix,
						   bool is_last,
						   std::string &out);

std::vector<std::string>
OptimizerPlanNodeDetails(const PhysicalOperator &op);

void
AppendOptimizerPlanNodeTree(const PhysicalOperator &op,
							 const std::string &prefix,
							 bool is_last,
							 bool is_root,
							 std::string &out,
							 const PhysicalOperator *parent = nullptr);

bool
UseInt32CharDecodeForType(Oid type_oid, int32 typmod);

dsa_pointer
BuildFilterArray(dsa_area *dsa, const void *data, size_t elem_size, size_t count);

dsa_pointer
BuildCharArray(dsa_area *dsa, const std::vector<char> &bytes);

dsa_pointer
BuildOutputTdc(dsa_area *dsa,
			   dsa_pointer layout_dp,
			   const TupleDataLayout &layout,
			   uint32_t row_capacity,
			   dsa_pointer segment_arena_dp = InvalidDsaPointer,
			   dsa_pointer buffer_state_dp = InvalidDsaPointer);

uint32_t
EstimateOutputRows(QueryDesc *qd);

uint32_t
EstimateResultRows(QueryDesc *qd, uint32_t estimated_groups);

uint32_t
EstimateInitialResultRows(QueryDesc *qd, uint32_t estimated_groups);

uint32_t
EstimateHashJoinBuildRows(size_t estimated_rows);

ColumnRef
BindingToColumnRef(const yaap::ColumnBinding &binding);

bool
SameColumnRef(const ColumnRef &lhs, const ColumnRef &rhs);

void
AppendUniqueColumnRef(const ColumnRef &ref, std::vector<ColumnRef> &out);

void
CollectReferencedColumns(const Expression *expr, std::vector<ColumnRef> &out);

void
CollectReferencedSourceColumns(const Expression *expr,
							   const PhysicalOperator *source_op,
							   std::vector<ColumnRef> &out);

void
FilterRequestedColumns(const std::vector<ColumnRef> &available,
					   const std::vector<ColumnRef> *required,
					   std::vector<ColumnRef> &out);

bool
InferSyntheticParentVarno(const std::vector<ColumnRef> *required,
						  Index &out_varno);

std::vector<ColumnRef>
BuildParentFacingOutputCols(const std::vector<ColumnRef> &selected_raw_output_cols,
							const std::vector<ColumnRef> *required_output_cols);

bool
LookupBindingColumn(const yaap::ColumnBinding &binding,
					const std::vector<ColumnRef> &cols,
					const std::vector<ColumnSchema> &schema,
					ColumnRef &out_ref,
					const ColumnSchema *&out_col);

bool
LookupNamedExprInputColumn(const BoundColumnRefExpression *expr,
						   const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
						   const std::vector<ColumnRef> &cols,
						   const std::vector<ColumnSchema> &schema,
						   ColumnRef &out_ref,
						   const ColumnSchema *&out_col);

bool
LookupPassthroughColumn(const ColumnRef &ref,
						const std::vector<ColumnRef> &cols,
						const std::vector<ColumnSchema> &schema,
						const ColumnSchema *&out_col);

bool
IsComparisonName(const std::string &name);

bool
MapComparisonNameToQualOp(const std::string &name, QualOp &out);

bool
TryParseUInt64(const std::string &text, uint64_t &out);

bool
IsLimitCoercionFunction(const std::string &name);

bool
TryParseLimitExpression(const Expression *expr, uint64_t &out);

bool
ConvertConstantToDatum(const BoundConstantExpression *constant, Oid target_type, int32 typmod, Datum &out);

bool
ScaleNumericDatumToTargetScale(Datum numeric_datum, int8_t target_scale, int64_t &out_value);

bool
ScaleNumericConstantToInt64(const BoundConstantExpression *constant, int8_t &out_scale, int64_t &out_value);

bool
ScaleNumericConstantToTargetScale(const BoundConstantExpression *constant, int8_t target_scale, int64_t &out_value);

bool
ScaleIntegralConstantToTargetScale(const BoundConstantExpression *constant, int8_t target_scale, int64_t &out_value);

bool
ScaleConstantToTargetScale(const BoundConstantExpression *constant, int8_t target_scale, int64_t &out_value);

bool
TryExtractShortStringConst(const BoundConstantExpression *constant, uint8_t &out_len, int64_t &out_value);

bool
StoreStringConstBytes(const BoundConstantExpression *constant,
					  Oid type_oid,
					  int32 typmod,
					  std::vector<char> &pool,
					  uint32_t &out_offset,
					  uint32_t &out_len,
					  uint64_t &out_inline_value);

bool
ExtractCharFilterConst(const BoundConstantExpression *constant, int32_t &out_value);

bool
TryExtractLikePattern(const BoundConstantExpression *constant,
					  bool &out_prefix,
					  std::string &out_match);

bool
EvaluateDateExpression(const Expression *expr, DateADT &out);

std::vector<bool>
ParseOrderDirections(const char *source_text, size_t nkeys);

bool
BuildAllTableColumnRefs(Oid relid, Index varno, std::vector<ColumnRef> &out_cols);

bool
BuildProjectedTableColumnRefs(Oid relid,
							  Index varno,
							  const std::vector<yaap::ProjectionIndex> &projected_columns,
							  std::vector<ColumnRef> &out_cols);

bool
LookupOrAddScanFilterInput(const ColumnSchema &col,
						   std::vector<FilterInputDesc> &inputs,
						   uint16_t &out_idx);

bool
LookupOrAddScanFilterInputAs(const ColumnSchema &col,
							 yaap::core::PhysicalType target_phys,
							 bool target_is_decimal,
							 uint8_t target_numeric_scale,
							 std::vector<FilterInputDesc> &inputs,
							 uint16_t &out_idx);

bool
LookupOrAddJoinFilterInput(const ColumnRef &ref,
						  const std::vector<ColumnRef> &left_cols,
						  const std::vector<ColumnSchema> &left_schema,
						  const std::vector<ColumnRef> &right_cols,
						  const std::vector<ColumnSchema> &right_schema,
						  std::vector<HashJoinFilterInputDesc> &inputs,
						  uint16_t &out_idx,
						  const ColumnSchema *&out_col);

bool
LookupOrAddJoinFilterInputAs(const ColumnRef &ref,
							 const std::vector<ColumnRef> &left_cols,
							 const std::vector<ColumnSchema> &left_schema,
							 const std::vector<ColumnRef> &right_cols,
							 const std::vector<ColumnSchema> &right_schema,
							 yaap::core::PhysicalType target_phys,
							 bool target_is_decimal,
							 uint8_t target_numeric_scale,
							 std::vector<HashJoinFilterInputDesc> &inputs,
							 uint16_t &out_idx,
							 const ColumnSchema *&out_col);

bool
AppendFilterExpr(std::vector<FilterExprDesc> &exprs,
				 const std::vector<FilterStep> &steps,
				 size_t first_step_idx,
				 uint16_t out_bool_reg);

bool
LowerScanFilterBoolExpr(const Expression *expr,
						const std::vector<ColumnRef> &cols,
						const std::vector<ColumnSchema> &schema,
						std::vector<FilterInputDesc> &inputs,
						std::vector<FilterStep> &steps,
						std::vector<char> &string_consts,
						uint16_t &next_bool_reg,
						uint16_t &out_bool_reg);

bool
LowerJoinFilterBoolExpr(const Expression *expr,
						const PhysicalOperator *left_source_op,
						const PhysicalOperator *right_source_op,
						const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
						const std::vector<ColumnRef> &left_cols,
						const std::vector<ColumnSchema> &left_schema,
						const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
						const std::vector<ColumnRef> &right_cols,
						const std::vector<ColumnSchema> &right_schema,
						std::vector<HashJoinFilterInputDesc> &inputs,
						std::vector<FilterStep> &steps,
						std::vector<char> &string_consts,
						uint16_t &next_bool_reg,
						uint16_t &out_bool_reg);

bool
LowerScanFilterCompare(const BoundFunctionExpression *func,
					   const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
					   const std::vector<ColumnRef> &cols,
					   const std::vector<ColumnSchema> &schema,
					   std::vector<FilterInputDesc> &inputs,
					   std::vector<FilterStep> &steps,
					   std::vector<char> &string_consts,
					   uint16_t &next_bool_reg,
					   uint16_t &out_bool_reg);

bool
LowerScanFilterBoolExpr(const Expression *expr,
						const std::vector<ColumnRef> &cols,
						const std::vector<ColumnSchema> &schema,
						std::vector<FilterInputDesc> &inputs,
						std::vector<FilterStep> &steps,
						std::vector<char> &string_consts,
						uint16_t &next_bool_reg,
						uint16_t &out_bool_reg);

bool
LowerJoinFilterCompare(const BoundFunctionExpression *func,
					   const PhysicalOperator *left_source_op,
					   const PhysicalOperator *right_source_op,
					   const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
					   const std::vector<ColumnRef> &left_cols,
					   const std::vector<ColumnSchema> &left_schema,
					   const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
					   const std::vector<ColumnRef> &right_cols,
					   const std::vector<ColumnSchema> &right_schema,
					   std::vector<HashJoinFilterInputDesc> &inputs,
					   std::vector<FilterStep> &steps,
					   std::vector<char> &string_consts,
					   uint16_t &next_bool_reg,
					   uint16_t &out_bool_reg);

bool
LowerJoinFilterBoolExpr(const Expression *expr,
						const PhysicalOperator *left_source_op,
						const PhysicalOperator *right_source_op,
						const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
						const std::vector<ColumnRef> &left_cols,
						const std::vector<ColumnSchema> &left_schema,
						const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
						const std::vector<ColumnRef> &right_cols,
						const std::vector<ColumnSchema> &right_schema,
						std::vector<HashJoinFilterInputDesc> &inputs,
						std::vector<FilterStep> &steps,
						std::vector<char> &string_consts,
						uint16_t &next_bool_reg,
						uint16_t &out_bool_reg);

bool
LowerScanFilters(const std::vector<Expression *> &filters,
				 const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
				 const std::vector<ColumnRef> &cols,
				 const std::vector<ColumnSchema> &schema,
				 std::vector<FilterInputDesc> &inputs,
				 std::vector<FilterExprDesc> &exprs,
				 std::vector<FilterStep> &steps,
				 std::vector<char> &string_consts);

bool
LowerJoinFilters(const std::vector<Expression *> &filters,
				 const PhysicalOperator *left_source_op,
				 const PhysicalOperator *right_source_op,
				 const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
				 const std::vector<ColumnRef> &left_cols,
				 const std::vector<ColumnSchema> &left_schema,
				 const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
				 const std::vector<ColumnRef> &right_cols,
				 const std::vector<ColumnSchema> &right_schema,
				 std::vector<HashJoinFilterInputDesc> &inputs,
				 std::vector<FilterExprDesc> &exprs,
				 std::vector<FilterStep> &steps,
				 std::vector<char> &string_consts,
				 uint16_t &out_bool_regs);

bool
LookupCachedOptimizerExpr(const Expression *expr,
						  const std::vector<MaterializedOptExpr> *cache,
						  int8_t &out_scale,
						  uint8_t &out_slot);

struct ExprCompileResult {
	uint8_t slot = 0;
	yaap::core::PhysicalType phys = yaap::core::PhysicalType::INT64;
	yaap::core::LogicalType type = yaap::core::LogicalType::Invalid();
	int8_t numeric_scale = 0;
};

yaap::core::LogicalType
SchemaLogicalType(const ColumnSchema &col);

bool
InferOptimizerExprType(const Expression *expr,
					   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
					   const std::vector<ColumnRef> &cols,
					   const std::vector<ColumnSchema> &schema,
					   yaap::core::LogicalType &out_type);

bool
CompileOptimizerExpr(const Expression *expr,
					 yaap::core::ExprProgram &program,
					 uint8_t &next_output_slot,
					 const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
					 const std::vector<ColumnRef> &cols,
					 const std::vector<ColumnSchema> &schema,
					 const std::vector<MaterializedOptExpr> *cache,
					 ExprCompileResult &out,
					 bool force_new_output_slot = false);

uint8_t
NextFreeSlot(const std::vector<ColumnSchema> &schema);

bool
ClassifyOptimizerAggregate(const BoundAggregateExpression *agg,
						   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						   const std::vector<ColumnRef> &cols,
						   const std::vector<ColumnSchema> &schema,
						   yaap::core::ExprProgram &expr_program,
						   std::vector<MaterializedOptExpr> &materialized_exprs,
						   uint8_t &next_slot,
						   AggFuncDesc &out_desc,
						   TdcAggKind &out_kind,
						   int16_t &out_numeric_scale,
						   yaap::core::LogicalType &out_type,
						   yaap::core::PhysicalType &out_input_phys,
						   yaap::core::PhysicalType &out_output_phys,
						   bool &out_input_is_string);

bool
BuildOptimizerAggOutput(const PhysicalHashAggregate &agg,
						const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						const std::vector<ColumnRef> &input_cols,
						const std::vector<ColumnSchema> &input_schema,
						const AggBuildState &agg_state,
						std::vector<ColumnRef> &out_cols,
						std::vector<ColumnSchema> &out_schema);

bool
BuildOrderedOutputBindingsForRefs(const std::vector<ColumnRef> &requested_refs,
								  const std::vector<ColumnRef> &raw_refs,
								  const std::vector<yaap::PhysicalOperator::OutputColumn> &raw_outputs,
								  std::vector<yaap::PhysicalOperator::OutputColumn> &out_bindings);

bool
ApplyProjectionBackedFilters(OptimizerNodeTranslation node,
							 const std::vector<Expression *> &filters,
							 PgYaapQueryState *state,
							 OptimizerNodeTranslation &out);

bool
ApplyPostAggregateFilters(OptimizerNodeTranslation node,
						  const PhysicalHashAggregate &source_agg,
						  const std::vector<Expression *> &filters,
						  PgYaapQueryState *state,
						  OptimizerNodeTranslation &out);

bool
ApplyPipelineFilters(OptimizerNodeTranslation node,
					const PhysicalOperator *source_op,
					const std::vector<Expression *> &filters,
					PgYaapQueryState *state,
					OptimizerNodeTranslation &out);

bool
CollectJoinKeys(const Expression *expr,
				const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
				const std::vector<ColumnRef> &left_cols,
				const std::vector<ColumnSchema> &left_schema,
				const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
				const std::vector<ColumnRef> &right_cols,
				const std::vector<ColumnSchema> &right_schema,
				std::vector<ColumnRef> &left_keys,
				std::vector<ColumnRef> &right_keys,
				std::vector<Expression *> &residuals);

std::unique_ptr<PipelineOperator>
BuildOutputContract(OptimizerNodeTranslation &node,
					QueryDesc *queryDesc,
					PgYaapQueryState *state);

bool
TryBuildPureProjection(const PhysicalProjection &projection,
					   OptimizerNodeTranslation &child,
					   OptimizerNodeTranslation &out);

bool
TranslateProjectionNode(const PhysicalProjection &projection,
						QueryDesc *queryDesc,
						PgYaapQueryState *state,
						const std::vector<ColumnRef> *required_output_cols,
						OptimizerNodeTranslation &out);

bool
TranslateTableScanNode(const PhysicalTableScan &scan,
					   PgYaapQueryState *state,
					   const std::vector<ColumnRef> *required_output_cols,
					   OptimizerNodeTranslation &out);

bool
TranslateHashAggregateNode(const PhysicalHashAggregate &agg,
						   QueryDesc *queryDesc,
						   PgYaapQueryState *state,
						   OptimizerNodeTranslation &out);

bool
TranslateDistinctNode(const PhysicalDistinct &distinct,
					  QueryDesc *queryDesc,
					  PgYaapQueryState *state,
					  OptimizerNodeTranslation &out);

bool
TranslateSetOperationNode(const PhysicalSetOperation &setop,
						  QueryDesc *queryDesc,
						  PgYaapQueryState *state,
						  OptimizerNodeTranslation &out);

bool
TranslateWindowNode(const PhysicalWindow &window,
					QueryDesc *queryDesc,
					PgYaapQueryState *state,
					const std::vector<ColumnRef> *required_output_cols,
					OptimizerNodeTranslation &out);

bool
TranslateDelimScanNode(const PhysicalDelimScan &scan,
					   QueryDesc *queryDesc,
					   PgYaapQueryState *state,
					   OptimizerNodeTranslation &out);

bool
TranslateMaterializedCteNode(const PhysicalMaterializedCTE &cte,
							 QueryDesc *queryDesc,
							 PgYaapQueryState *state,
							 const std::vector<ColumnRef> *required_output_cols,
							 OptimizerNodeTranslation &out);

bool
TranslateCteScanNode(const PhysicalCTEScan &scan,
					 PgYaapQueryState *state,
					 OptimizerNodeTranslation &out);

bool
TranslateHashJoinNode(const PhysicalHashJoin &join,
					  QueryDesc *queryDesc,
					  PgYaapQueryState *state,
					  const std::vector<ColumnRef> *required_output_cols,
					  OptimizerNodeTranslation &out);

bool
TranslateCrossProductNode(const PhysicalCrossProduct &join,
						  QueryDesc *queryDesc,
						  PgYaapQueryState *state,
						  const std::vector<ColumnRef> *required_output_cols,
						  OptimizerNodeTranslation &out);

bool
TranslateOptimizerNode(const PhysicalOperator &op,
					   QueryDesc *queryDesc,
					   PgYaapQueryState *state,
					   const std::vector<ColumnRef> *required_output_cols,
					   OptimizerNodeTranslation &out);

bool
BuildAllProjectionColumnRefs(const PhysicalProjection &projection,
							 const PhysicalTableScan &scan,
							 std::vector<ColumnRef> &out_cols);

bool
ExtractScanShape(const PhysicalOperator &op,
				 const PhysicalTableScan *&out_scan,
				 std::vector<ColumnRef> &out_cols);

}  // namespace optimizer_translator_detail
}  // namespace pg_yaap
