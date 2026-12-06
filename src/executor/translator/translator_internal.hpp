#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
}

#include <vector>

#include "expression/expression.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"

namespace pg_yaap {
namespace pipeline {
namespace translator_detail {

struct ColumnRef {
	Index      varno = 0;
	AttrNumber attno = InvalidAttrNumber;

	bool operator==(const ColumnRef &other) const
	{
		return varno == other.varno && attno == other.attno;
	}
};

bool LookupRawColumn(const ColumnRef &ref,
			     const std::vector<ColumnRef> &raw_cols_ref,
			     const std::vector<ColumnSchema> &raw_cols,
			     const ColumnSchema *&out_col);
bool ColumnNumericScale(const ColumnSchema &col, int8_t &out);
int16_t ExtractNumericTypmodScale(int32 typmod);

bool TryBuildPerfectHashSpec(const std::vector<ColumnRef> &group_cols,
			     const std::vector<ColumnRef> &input_cols,
			     const std::vector<ColumnSchema> &input_columns,
			     uint32_t &out_capacity);
bool BuildOrderedSeqScanColumnsFromTypes(const std::vector<yaap::ColumnTypeInfo> &table_col_types,
					 const yaap::core::TypeRegistry &reg,
					 const std::vector<ColumnRef> &cols,
					 Index expected_varno,
					 std::vector<ColumnSchema> &out);
dsa_pointer BuildSchemaDescriptorFromColumns(const std::vector<ColumnSchema> &columns, dsa_area *dsa);
dsa_pointer BuildAggOutputSchemaDescriptor(const std::vector<ColumnRef> &group_cols,
					 const std::vector<ColumnRef> &available_cols,
					 const std::vector<ColumnSchema> &available_schema,
					 const std::vector<TdcAggKind> &agg_kinds,
					 dsa_area *dsa);
bool BuildColumnOnlyLayout(const std::vector<ColumnSchema> &columns, TupleDataLayout &out);
bool BuildColumnOnlyLayoutForRefs(const std::vector<ColumnRef> &refs,
				  const std::vector<ColumnRef> &available_cols,
				  const std::vector<ColumnSchema> &available_schema,
				  TupleDataLayout &out);
bool BuildHashJoinOutputMappings(const std::vector<ColumnRef> &output_cols,
				 const std::vector<ColumnRef> &left_cols,
				 const std::vector<ColumnSchema> &left_schema,
				 const std::vector<ColumnRef> &right_cols,
				 const std::vector<ColumnSchema> &right_schema,
				 std::vector<HashJoinOutputColumnDesc> &out_mappings,
				 std::vector<ColumnSchema> &out_schema,
				 bool unique_output_slots = false,
				 const ColumnRef *mark_output_ref = nullptr);
bool BuildHashGroupLayout(const std::vector<ColumnRef> &group_cols,
			  const std::vector<ColumnRef> &input_cols,
			  const std::vector<ColumnSchema> &input_columns,
			  const std::vector<AggFuncDesc> &agg_funcs,
			  const std::vector<TdcAggKind> &agg_kinds,
			  const std::vector<int16_t> &agg_numeric_scales,
			  TupleDataLayout &out,
			  const std::vector<uint16_t> *agg_state_widths = nullptr,
			  const std::vector<uint16_t> *agg_state_aligns = nullptr,
			  const std::vector<uint64_t> *agg_hashes = nullptr);
bool MapLogicalTypeToColumnSchema(const yaap::core::LogicalType &type,
				  const yaap::core::TypeRegistry &reg,
				  uint8_t slot,
				  int16_t src_attno,
				  ColumnSchema &out);
bool MapProjectedExprSchema(const yaap::core::LogicalType &type,
			 const yaap::core::TypeRegistry &reg,
			 uint8_t slot,
			 ColumnSchema &out);

}  /* namespace translator_detail */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
