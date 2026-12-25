#pragma once

#include "compiler/pipeline_compiler_internal.hpp"
#include "optimizer/physical/physical_plan_validator.hpp"

namespace pg_yaap::compiler_detail {

using yaap::IsPhysicalExplicitOnetimeGate;

inline bool
IsPhysicalDummyRootedGate(const PhysicalOperator &op) noexcept
{
	return yaap::IsPhysicalDummyGateSubtree(&op);
}

bool BuildOrderedSchemaForRefs(
	const std::vector<ColumnRef> &refs,
	const std::vector<ColumnRef> &available_cols,
	const std::vector<ColumnSchema> &available_schema,
	std::vector<ColumnSchema> &out_schema);

bool AddRightFilterPayloadRefs(
	const std::vector<HashJoinFilterInputDesc> &filter_inputs,
	const std::vector<ColumnRef> &build_cols,
	const std::vector<ColumnSchema> &build_schema,
	std::vector<ColumnRef> &build_payload_refs);

bool TryBuildJoinFilterProgram(
	const std::vector<Expression *> &residuals,
	const std::vector<yaap::PhysicalOperator::OutputColumn> &probe_outputs,
	const std::vector<ColumnRef> &probe_cols,
	const std::vector<ColumnSchema> &probe_schema,
	const std::vector<yaap::PhysicalOperator::OutputColumn> &build_outputs,
	const std::vector<ColumnRef> &build_cols,
	const std::vector<ColumnSchema> &build_schema,
	const yaap::core::RuntimeValueResolver *runtime_resolver,
	const yaap::core::RuntimeParamBinder *runtime_param_binder,
	const PreCompiledPlanCache *expr_cache,
	std::vector<HashJoinFilterInputDesc> &out_inputs,
	yaap::core::ExprProgram &out_program);

bool IsPhysicalSubtreeNonThrowing(const PhysicalOperator &op);
bool HasPhysicalCrossProduct(const PhysicalOperator &op);

bool TryCompileRangeJoinNode(
	const std::vector<Expression *> &residuals,
	const std::vector<yaap::PhysicalOperator::OutputColumn> &probe_outputs,
	const std::vector<ColumnRef> &probe_cols,
	const std::vector<ColumnSchema> &probe_schema,
	const std::vector<yaap::PhysicalOperator::OutputColumn> &build_outputs,
	const std::vector<ColumnRef> &build_cols,
	const std::vector<ColumnSchema> &build_schema,
	std::vector<ColumnRef> &requested_output_cols,
	const std::vector<HashJoinOutputColumnDesc> &output_mappings,
	std::vector<ColumnSchema> &output_schema,
	std::vector<yaap::PhysicalOperator::OutputColumn> &output_bindings,
	uint32_t probe_pid,
	uint32_t build_pid,
	bool gate_probe_on_empty_build,
	bool gate_probe_subpipelines,
	uint32_t probe_first_pid,
	uint32_t probe_end_pid,
	uint32_t max_rows,
	LoweringContext &lctx,
	CompiledStream &out);

void AttachHashJoinRuntimeFilters(
	const PhysicalHashJoin &join,
	pg_yaap::pipeline::HashJoinMatchMode join_mode,
	uint32_t probe_pid,
	const PhysicalOperator *probe_source_op,
	const std::vector<ColumnRef> &probe_keys,
	const std::vector<ColumnRef> &build_keys,
	const TupleDataLayoutSpec &probe_key_layout,
	const TupleDataLayoutSpec &build_key_layout,
	const std::vector<ColumnRef> &probe_cols,
	const std::vector<ColumnSchema> &probe_schema,
	const std::vector<ColumnRef> &build_cols,
	const std::vector<ColumnSchema> &build_schema,
	uint64_t build_estimated_rows,
	LoweringContext &lctx,
	pipeline::OpDescriptor &hj_desc);

}  // namespace pg_yaap::compiler_detail
