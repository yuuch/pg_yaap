#pragma once

/*
 * compiler/aggregate_lowering.hpp
 *
 * Aggregate function classification and output schema lowering: maps optimizer
 * BoundAggregateExpression nodes to executor aggregate state descriptors
 * (Initialize / Update / Combine / Finalize state layout, TdcAggKind, numeric
 * scales, DISTINCT/ORDER BY side metadata, and generic callback bindings).
 */

#include <cstdint>
#include <vector>

#include "compiler/compile_layout.hpp"
#include "expression/expr_compiler.hpp"
#include "optimizer/physical/physical_plan.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/plan/compiled_plan_header.hpp"

namespace pg_yaap::compiler_detail {

using MaterializedOptExpr = yaap::core::MaterializedExprSlot;

struct ClassifiedOptimizerAgg {
	uint16_t input_col_idx = 0;
	pg_yaap::pipeline::TdcAggKind kind = pg_yaap::pipeline::TdcAggKind::SUM_INT64;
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
	uint16_t direct_param_slot = UINT16_MAX;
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
	std::vector<uint16_t> agg_input_cols;
	std::vector<pg_yaap::pipeline::TdcAggKind> agg_kinds;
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
	std::vector<pg_yaap::pipeline::ColumnSchema> group_schemas;
	yaap::core::ExprProgram expr_program;
	std::vector<MaterializedOptExpr> materialized_exprs;
	pg_yaap::pipeline::TupleDataLayoutSpec hash_layout{};
	uint32_t perfect_hash_capacity = 0;
};

bool ClassifyOptimizerAggregate(
    const yaap::BoundAggregateExpression *agg,
    const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
    const std::vector<pg_yaap::pipeline::compiler_layout::ColumnRef> &cols,
    const std::vector<pg_yaap::pipeline::ColumnSchema> &schema,
    const yaap::core::TypeRegistry &reg,
    yaap::core::ExprProgram &expr_program,
    std::vector<MaterializedOptExpr> &materialized_exprs,
    uint16_t &next_slot,
    ClassifiedOptimizerAgg &out,
    const yaap::core::RuntimeValueResolver *runtime_resolver = nullptr,
    const yaap::core::RuntimeParamBinder *runtime_param_binder = nullptr);

bool BuildOptimizerAggOutput(
    const yaap::PhysicalHashAggregate &agg,
    const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
    const std::vector<pg_yaap::pipeline::compiler_layout::ColumnRef> &input_cols,
    const std::vector<pg_yaap::pipeline::ColumnSchema> &input_schema,
    const AggBuildState &agg_state,
    const yaap::core::TypeRegistry &reg,
    std::vector<pg_yaap::pipeline::compiler_layout::ColumnRef> &out_cols,
    std::vector<pg_yaap::pipeline::ColumnSchema> &out_schema);

}  // namespace pg_yaap::compiler_detail
