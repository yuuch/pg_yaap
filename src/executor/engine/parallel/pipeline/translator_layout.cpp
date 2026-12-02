#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "adapter/postgres/types/type_binder.hpp"
#include "parallel/pipeline/translator_internal.hpp"
#include "core/data_chunk.hpp"

#include <limits>

extern "C" {
#include "access/relation.h"
#include "access/tupdesc.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "storage/lockdefs.h"
#include "utils/rel.h"
#include "utils/numeric.h"

extern bool pg_yaap_trace_hooks;
extern Datum numeric_mul(PG_FUNCTION_ARGS);
extern Datum numeric_int8(PG_FUNCTION_ARGS);
}

namespace pg_yaap {
namespace pipeline {
namespace translator_detail {

static constexpr int32 kNumericTypmodVarHdrSz = 4;

static int32
MakeNumericTypmod(int precision, int scale)
{
	return ((precision << 16) | (scale & 0x7ff)) + kNumericTypmodVarHdrSz;
}

Expr *
StripRelabels(Expr *expr)
{
	while (expr != nullptr && nodeTag(expr) == T_RelabelType)
		expr = ((RelabelType *) expr)->arg;
	return expr;
}

bool
Pow10Int64(int exp, int64_t &out)
{
	if (exp < 0 || exp > 18)
		return false;
	out = 1;
	for (int i = 0; i < exp; ++i)
		out *= 10;
	return true;
}

bool
RescaleInt64Constant(int64_t value, int8_t from_scale, int8_t to_scale, int64_t &out)
{
	if (to_scale < 0 || from_scale < 0)
		return false;
	if (to_scale < from_scale)
	{
		int64_t factor = 1;
		if (!Pow10Int64(static_cast<int>(from_scale - to_scale), factor) || factor == 0)
			return false;
		out = value / factor;
		return true;
	}
	int64_t factor = 1;
	if (!Pow10Int64(static_cast<int>(to_scale - from_scale), factor))
		return false;
	out = value * factor;
	return true;
}

bool
LookupRawColumn(const ColumnRef &ref,
		        const std::vector<ColumnRef> &raw_cols_ref,
		        const std::vector<ColumnSchema> &raw_cols,
		        const ColumnSchema *&out_col)
{
	if (raw_cols_ref.size() != raw_cols.size())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: LookupRawColumn mismatched vectors refs=%zu schema=%zu target=(%u,%d)",
				 raw_cols_ref.size(),
				 raw_cols.size(),
				 ref.varno,
				 ref.attno);
		return false;
	}
	for (size_t i = 0; i < raw_cols_ref.size(); ++i)
	{
		if (raw_cols_ref[i] == ref)
		{
			out_col = &raw_cols[i];
			return true;
		}
	}
	return false;
}

int16_t
ExtractNumericTypmodScale(int32 typmod)
{
	if (typmod < VARHDRSZ)
		return 0;
	return static_cast<int16_t>((((typmod - VARHDRSZ) & 0x7ff) ^ 1024) - 1024);
}

bool
ColumnNumericScale(const ColumnSchema &col, int8_t &out)
{
	switch (col.decode_kind)
	{
		case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			if (col.logical_type.IsValid() &&
				col.logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
			{
				out = col.logical_type.scale;
				return true;
			}
			out = col.typmod >= VARHDRSZ ? static_cast<int8_t>(ExtractNumericTypmodScale(col.typmod)) : 2;
			return true;
		case ColumnDecodeKind::INT64_INT8:
		case ColumnDecodeKind::INT32_INT4:
		case ColumnDecodeKind::INT32_CHAR:
		case ColumnDecodeKind::INT32_DATE:
		case ColumnDecodeKind::DOUBLE_FLOAT8:
		case ColumnDecodeKind::STRING_REF:
			out = 0;
			return true;
		case ColumnDecodeKind::NONE:
			return false;
	}
	return false;
}

bool
ScaleNumericConstDatumToInt64(Const *c, int8_t &out_scale, int64_t &out_value)
{
	if (c == nullptr || c->constisnull || c->consttype != NUMERICOID)
		return false;
	out_scale = static_cast<int8_t>(ExtractNumericTypmodScale(c->consttypmod));
	int64_t factor = 1;
	if (!Pow10Int64(out_scale, factor))
		return false;
	Datum factor_numeric = NumericGetDatum(int64_to_numeric(factor));
	Datum scaled = DirectFunctionCall2(numeric_mul, c->constvalue, factor_numeric);
	out_value = DatumGetInt64(DirectFunctionCall1(numeric_int8, scaled));
	return true;
}

bool
ScaleNumericConstDatumToTargetScale(Const *c, int8_t target_scale, int64_t &out_value)
{
	if (c == nullptr || c->constisnull || c->consttype != NUMERICOID || target_scale < 0)
		return false;
	if (TryFastNumericToScaledInt64(c->constvalue, target_scale, &out_value))
		return true;
	int64_t factor = 1;
	if (!Pow10Int64(target_scale, factor))
		return false;
	Datum factor_numeric = NumericGetDatum(int64_to_numeric(factor));
	Datum scaled = DirectFunctionCall2(numeric_mul, c->constvalue, factor_numeric);
	out_value = DatumGetInt64(DirectFunctionCall1(numeric_int8, scaled));
	return true;
}

bool
MapLogicalTypeToColumnSchema(const yaap::core::LogicalType &type,
			     const yaap::core::TypeRegistry &reg,
			     uint8_t slot,
			     int16_t src_attno,
			     ColumnSchema &out)
{
	using yaap::adapter::postgres::BuildColumnCodecSpec;
	using yaap::adapter::postgres::PgCodecKind;
	using yaap::core::BatchVectorBank;
	using yaap::core::LogicalTypeId;
	using yaap::core::PhysicalTypeUsesStringBank;

	if (!type.IsValid() || slot >= kDataChunkMaxSlots)
		return false;

	ColumnSchema cs{};
	cs.logical_type = type;
	cs.codec = BuildColumnCodecSpec(type, reg);
	if (type.id != LogicalTypeId::UNTYPED_NULL && cs.codec.kind == PgCodecKind::kNone)
		return false;
	if (type.id == LogicalTypeId::UNTYPED_NULL && cs.codec.pg_type_oid == 0)
		cs.codec.pg_type_oid = TEXTOID;

	cs.type_oid = static_cast<Oid>(cs.codec.pg_type_oid);
	cs.typmod = cs.codec.pg_typmod;
	if (type.id == LogicalTypeId::DECIMAL)
	{
		cs.typlen = -1;
		cs.typbyval = false;
	}
	else if (PhysicalTypeUsesStringBank(type.physical_type) && !type.IsSingleByteChar())
	{
		cs.typlen = (cs.codec.fixed_len > 0) ? static_cast<int16_t>(cs.codec.fixed_len) : -1;
		cs.typbyval = false;
	}
	else
	{
		cs.typlen = (cs.codec.byval_len > 0) ? static_cast<int16_t>(cs.codec.byval_len) : -1;
		cs.typbyval = (cs.codec.byval_len > 0);
	}
	cs.chunk_slot = slot;
	cs.src_attno = src_attno;
	cs._pad0 = 0;

	switch (type.BatchBank())
	{
		case BatchVectorBank::INT32:
			if (type.IsSingleByteChar())
				cs.decode_kind = ColumnDecodeKind::INT32_CHAR;
			else if (type.id == LogicalTypeId::DATE)
				cs.decode_kind = ColumnDecodeKind::INT32_DATE;
			else
				cs.decode_kind = ColumnDecodeKind::INT32_INT4;
			break;
		case BatchVectorBank::INT64:
			cs.decode_kind = (type.id == LogicalTypeId::DECIMAL)
				? ColumnDecodeKind::INT64_NUMERIC_SCALED
				: ColumnDecodeKind::INT64_INT8;
			break;
		case BatchVectorBank::DOUBLE:
			cs.decode_kind = ColumnDecodeKind::DOUBLE_FLOAT8;
			break;
		case BatchVectorBank::STRING:
			cs.decode_kind = ColumnDecodeKind::STRING_REF;
			break;
	}
	out = cs;
	return true;
}

bool
MapProjectedExprSchema(const yaap::core::LogicalType &type,
		       const yaap::core::TypeRegistry &reg,
		       uint8_t slot,
		       ColumnSchema &out)
{
	yaap::core::LogicalType effective = type;
	if (effective.id == yaap::core::LogicalTypeId::DECIMAL)
	{
		const uint8_t out_prec = (effective.precision > 18 || effective.scale > 6) ? 38 : 18;
		effective.precision = out_prec;
		if (out_prec > 18)
			effective.physical_type = yaap::core::PhysicalType::INT128;
		if (!MapLogicalTypeToColumnSchema(effective, reg, slot, 0, out))
			return false;
		out.typmod = MakeNumericTypmod(out_prec, effective.scale);
		out.codec.pg_typmod = out.typmod;
		return true;
	}
	return MapLogicalTypeToColumnSchema(effective, reg, slot, 0, out);
}

bool
MapProjectedExprSchema(Oid type_oid,
		       int32 typmod,
		       int8_t numeric_scale,
		       uint8_t slot,
		       ColumnSchema &out)
{
	yaap::core::TypeRegistry tmp_reg;
	yaap::adapter::postgres::TypeBindResult bind_res;
	if (!yaap::adapter::postgres::TypeBinder::TryBindType(
			static_cast<uint32_t>(type_oid), typmod, 0, tmp_reg, bind_res))
		return false;
	ColumnSchema cs{};
	cs.logical_type = bind_res.logical_type;
	cs.codec = bind_res.codec;
	cs.type_oid = type_oid;
	cs.typmod = typmod;
	cs.chunk_slot = slot;
	cs.src_attno = 0;
	cs._pad0 = 0;
	switch (type_oid)
	{
		case BOOLOID:
			cs.typmod = -1;
			cs.typlen = 1;
			cs.typbyval = true;
			cs.decode_kind = ColumnDecodeKind::INT64_INT8;
			break;
		case INT8OID:
		case TIMESTAMPOID:
			cs.typmod = -1;
			cs.typlen = 8;
			cs.typbyval = true;
			cs.decode_kind = ColumnDecodeKind::INT64_INT8;
			break;
		case FLOAT8OID:
			cs.typmod = -1;
			cs.typlen = 8;
			cs.typbyval = true;
			cs.decode_kind = ColumnDecodeKind::DOUBLE_FLOAT8;
			break;
		case DATEOID:
			cs.typmod = -1;
			cs.typlen = 4;
			cs.typbyval = true;
			cs.decode_kind = ColumnDecodeKind::INT64_INT8;
			break;
		case INT2OID:
			cs.typmod = -1;
			cs.typlen = 2;
			cs.typbyval = true;
			cs.decode_kind = ColumnDecodeKind::INT64_INT8;
			break;
		case INT4OID:
			cs.typmod = -1;
			cs.typlen = 4;
			cs.typbyval = true;
			cs.decode_kind = ColumnDecodeKind::INT64_INT8;
			break;
		case NUMERICOID:
		{
			const int32_t in_prec = (typmod >= VARHDRSZ)
				? (((typmod - VARHDRSZ) >> 16) & 0xFFFF)
				: 0;
			/* Preserve wide128 precision when already >18, or promote high-scale
			 * numeric expressions (e.g. 1.3 * AVG(...) at scale 12..13) where
			 * int64_t overflows at small integer magnitudes. */
			const int32_t out_prec = (in_prec > 18 || numeric_scale > 6) ? 38 : 18;
			cs.typmod = MakeNumericTypmod(out_prec, numeric_scale);
			cs.typlen = -1;
			cs.typbyval = false;
			cs.decode_kind = ColumnDecodeKind::INT64_NUMERIC_SCALED;
			cs.logical_type = yaap::core::LogicalType::Decimal(
				static_cast<uint8_t>(out_prec), numeric_scale);
			cs.codec = yaap::adapter::postgres::BuildColumnCodecSpec(cs.logical_type, tmp_reg);
			break;
		}
		case BPCHAROID:
		case NAMEOID:
		case TEXTOID:
		case VARCHAROID:
			cs.typlen = -1;
			cs.typbyval = false;
			cs.decode_kind = ColumnDecodeKind::STRING_REF;
			break;
		default:
			return MapProjectedExprSchema(bind_res.logical_type, tmp_reg, slot, out);
	}
	out = cs;
	return true;
}

bool
TryBuildPerfectHashSpec(const std::vector<ColumnRef> &group_cols,
			     const std::vector<ColumnRef> &input_cols,
			     const std::vector<ColumnSchema> &input_columns,
			     uint32_t &out_capacity)
{
	if (group_cols.empty())
		return false;
	uint32_t capacity = 1;
	for (const ColumnRef &group_col : group_cols)
	{
		const ColumnSchema *col = nullptr;
		if (!LookupRawColumn(group_col, input_cols, input_columns, col))
			return false;
		if (col->decode_kind != ColumnDecodeKind::INT32_CHAR ||
			(!col->logical_type.IsSingleByteChar() &&
			 col->type_oid != BPCHAROID && col->type_oid != CHAROID) ||
			capacity > 65536u / 256u)
			return false;
		capacity *= 256u;
	}
	out_capacity = capacity;
	return capacity > 0 && capacity <= 65536u;
}

bool
BuildOrderedSeqScanColumnsFromTypes(const std::vector<yaap::ColumnTypeInfo> &table_col_types,
				    const yaap::core::TypeRegistry &reg,
				    const std::vector<ColumnRef> &cols,
				    Index expected_varno,
				    std::vector<ColumnSchema> &out)
{
	out.clear();
	out.reserve(cols.size());
	uint8_t next_slot = 0;
	for (const ColumnRef &ref : cols)
	{
		const AttrNumber attno = ref.attno;
		if ((expected_varno != 0 && ref.varno != expected_varno) ||
			attno <= 0 ||
			static_cast<size_t>(attno) > table_col_types.size())
			return false;
		ColumnSchema cs{};
		if (!MapLogicalTypeToColumnSchema(
				table_col_types[static_cast<size_t>(attno - 1)].logical_type,
				reg,
				next_slot++,
				attno,
				cs))
			return false;
		out.push_back(cs);
	}
	return true;
}

bool
BuildOrderedSeqScanColumns(Oid relid,
			       const std::vector<ColumnRef> &cols,
			       Index expected_varno,
			       std::vector<ColumnSchema> &out,
			       yaap::core::TypeRegistry *reg)
{
	uint8_t next_int32_slot = 0;
	uint8_t next_int64_slot = 0;
	uint8_t next_double_slot = 0;
	return BuildSeqScanColumns(relid,
		cols,
		expected_varno,
		out,
		next_int32_slot,
		next_int64_slot,
		next_double_slot,
		reg);
}

static bool
ColumnDecodeKindToTdc(ColumnDecodeKind dk, TdcColumnKind &out)
{
	switch (dk)
	{
		case ColumnDecodeKind::INT32_CHAR:
		case ColumnDecodeKind::INT32_DATE:
		case ColumnDecodeKind::INT32_INT4:
			out = TdcColumnKind::INT32;
			return true;
		case ColumnDecodeKind::INT64_INT8:
		case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			out = TdcColumnKind::INT64;
			return true;
		case ColumnDecodeKind::DOUBLE_FLOAT8:
			out = TdcColumnKind::DOUBLE;
			return true;
		case ColumnDecodeKind::STRING_REF:
			out = TdcColumnKind::STRING_REF;
			return true;
		case ColumnDecodeKind::NONE:
			return false;
	}
	return false;
}

static bool
ColumnSchemaToTdc(const ColumnSchema &cs, TdcColumnKind &out)
{
	if (ColumnSchemaIsWideNumeric(cs))
	{
		out = TdcColumnKind::INT128;
		return true;
	}
	return ColumnDecodeKindToTdc(cs.decode_kind, out);
}

dsa_pointer
BuildSchemaDescriptorFromColumns(const std::vector<ColumnSchema> &columns, dsa_area *dsa)
{
	if (columns.size() > std::numeric_limits<uint16_t>::max())
		return InvalidDsaPointer;
	const uint16_t n_cols = static_cast<uint16_t>(columns.size());
	const Size sz = offsetof(SchemaDescriptor, columns) +
		static_cast<Size>(n_cols) * sizeof(ColumnSchema);
	dsa_pointer dp = dsa_allocate0(dsa, sz);
	if (!DsaPointerIsValid(dp))
		return InvalidDsaPointer;
	auto *schema = static_cast<SchemaDescriptor *>(dsa_get_address(dsa, dp));
	schema->n_columns = n_cols;
	schema->_pad0 = 0;
	schema->_pad1 = 0;
	for (uint16_t i = 0; i < n_cols; ++i)
		schema->columns[i] = columns[i];
	return dp;
}

bool
BuildColumnOnlyLayout(const std::vector<ColumnSchema> &columns, TupleDataLayout &out)
{
	TupleDataLayoutInit(&out);
	for (const ColumnSchema &cs : columns)
	{
		TdcColumnKind tdc_kind;
		int8_t numeric_scale = 0;
		if (!ColumnSchemaToTdc(cs, tdc_kind) || !ColumnNumericScale(cs, numeric_scale))
			return false;
		(void) TupleDataLayoutAppendColumn(&out, tdc_kind, cs.chunk_slot, cs.type_oid, numeric_scale);
	}
	TupleDataLayoutSeal(&out);
	TupleDataLayoutEnableValidity(&out);
	return true;
}

bool
BuildColumnOnlyLayoutForRefs(const std::vector<ColumnRef> &refs,
				const std::vector<ColumnRef> &available_cols,
				const std::vector<ColumnSchema> &available_schema,
				TupleDataLayout &out)
{
	std::vector<ColumnSchema> ordered;
	ordered.reserve(refs.size());
	for (const ColumnRef &ref : refs)
	{
		const ColumnSchema *col = nullptr;
		if (!LookupRawColumn(ref, available_cols, available_schema, col) || col == nullptr)
			return false;
		ordered.push_back(*col);
	}
	return BuildColumnOnlyLayout(ordered, out);
}

bool
BuildHashJoinOutputMappings(const std::vector<ColumnRef> &output_cols,
				 const std::vector<ColumnRef> &left_cols,
				 const std::vector<ColumnSchema> &left_schema,
				 const std::vector<ColumnRef> &right_cols,
				 const std::vector<ColumnSchema> &right_schema,
				 std::vector<HashJoinOutputColumnDesc> &out_mappings,
				 std::vector<ColumnSchema> &out_schema,
					 bool unique_output_slots,
					 const ColumnRef *mark_output_ref)
{
	uint8_t next_output_slot = 0;
	(void) unique_output_slots;
	out_mappings.clear();
	out_schema.clear();
	out_mappings.reserve(output_cols.size());
	out_schema.reserve(output_cols.size());

	for (const ColumnRef &ref : output_cols)
	{
		if (mark_output_ref != nullptr && ref == *mark_output_ref)
		{
			yaap::core::TypeRegistry empty_reg;
			ColumnSchema mark_col{};
			if (!MapLogicalTypeToColumnSchema(
					yaap::core::LogicalType::Boolean(),
					empty_reg,
					next_output_slot++,
					0,
					mark_col))
				return false;
			out_schema.push_back(mark_col);
			out_mappings.push_back(HashJoinOutputColumnDesc{
				HashJoinOutputSide::MARK, 0, ColumnDecodeKind::INT32_INT4,
				mark_col.chunk_slot});
			continue;
		}
		const ColumnSchema *src = nullptr;
		HashJoinOutputSide side;
		if (LookupRawColumn(ref, left_cols, left_schema, src))
			side = HashJoinOutputSide::LEFT;
		else if (LookupRawColumn(ref, right_cols, right_schema, src))
			side = HashJoinOutputSide::RIGHT;
		else
		{
			if (pg_yaap_trace_hooks)
				elog(LOG,
					 "pg_yaap: hash join output mapping missing ref=(%u,%d) left_cols=%zu right_cols=%zu",
					 ref.varno,
					 ref.attno,
					 left_cols.size(),
					 right_cols.size());
			return false;
		}

		ColumnSchema out_col = *src;
		switch (src->decode_kind)
		{
			case ColumnDecodeKind::INT32_CHAR:
			case ColumnDecodeKind::INT32_DATE:
			case ColumnDecodeKind::INT32_INT4:
			case ColumnDecodeKind::INT64_INT8:
			case ColumnDecodeKind::INT64_NUMERIC_SCALED:
			case ColumnDecodeKind::DOUBLE_FLOAT8:
			case ColumnDecodeKind::STRING_REF:
				out_col.chunk_slot = next_output_slot++;
				break;
			case ColumnDecodeKind::NONE:
				if (pg_yaap_trace_hooks)
					elog(LOG,
						 "pg_yaap: hash join output mapping unsupported decode NONE ref=(%u,%d)",
						 ref.varno,
						 ref.attno);
				return false;
		}
		if (out_col.chunk_slot >= kDataChunkMaxSlots)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG,
					 "pg_yaap: hash join output mapping slot overflow ref=(%u,%d) slot=%u decode=%d",
					 ref.varno,
					 ref.attno,
					 out_col.chunk_slot,
					 static_cast<int>(src->decode_kind));
			return false;
		}
		out_col.src_attno = 0;
		out_schema.push_back(out_col);

		HashJoinOutputColumnDesc mapping{};
		mapping.side = side;
		mapping.input_chunk_slot = src->chunk_slot;
		mapping.decode_kind = src->decode_kind;
		mapping.output_chunk_slot = out_col.chunk_slot;
		out_mappings.push_back(mapping);
	}

	return !out_mappings.empty() && out_mappings.size() == out_schema.size();
}

bool
BuildHashGroupLayout(const std::vector<ColumnRef> &group_cols,
			     const std::vector<ColumnRef> &input_cols,
			     const std::vector<ColumnSchema> &input_columns,
			     const std::vector<AggFuncDesc> &agg_funcs,
			     const std::vector<TdcAggKind> &agg_kinds,
			     const std::vector<int16_t> &agg_numeric_scales,
			     TupleDataLayout &out)
{
	TupleDataLayoutInit(&out);
	for (const ColumnRef &group_col : group_cols)
	{
		uint16_t src_idx = 0;
		bool found = false;
		for (uint16_t i = 0; i < input_cols.size(); ++i)
		{
			if (input_cols[i] == group_col)
			{
				src_idx = i;
				found = true;
				break;
			}
		}
		if (!found &&
			group_col.attno != InvalidAttrNumber &&
			group_col.attno > 0 &&
			static_cast<size_t>(group_col.attno) <= input_columns.size())
		{
			src_idx = static_cast<uint16_t>(group_col.attno - 1);
			found = true;
		}
		if (!found)
			return false;
		const ColumnSchema &cs = input_columns[src_idx];
		TdcColumnKind tdc_kind;
		int8_t numeric_scale = 0;
		if (!ColumnSchemaToTdc(cs, tdc_kind) || !ColumnNumericScale(cs, numeric_scale))
			return false;
		(void) TupleDataLayoutAppendColumn(&out, tdc_kind, cs.chunk_slot, cs.type_oid, numeric_scale);
	}
	if (agg_funcs.size() != agg_kinds.size() || agg_funcs.size() != agg_numeric_scales.size())
		return false;
	for (size_t i = 0; i < agg_funcs.size(); ++i)
	{
		(void) TupleDataLayoutAppendAggregate(&out,
			agg_kinds[i],
			agg_funcs[i].input_col_idx,
			agg_funcs[i].agg_oid,
			agg_numeric_scales[i]);
	}
	TupleDataLayoutSeal(&out);
	TupleDataLayoutEnableValidity(&out);
	return true;
}

static bool
AppendAggOutputColumn(TdcAggKind kind,
			    int16_t numeric_scale,
			    uint16_t payload_slot,
			    ColumnSchema &out_schema_col,
			    TupleDataLayout &out_layout)
{
	yaap::core::TypeRegistry empty_reg;
	ColumnSchema cs{};
	cs.chunk_slot = static_cast<uint8_t>(payload_slot);
	cs.src_attno = 0;
	cs._pad0 = 0;
	switch (kind)
	{
		case TdcAggKind::COUNT_STAR:
		case TdcAggKind::COUNT_NONNULL:
		case TdcAggKind::COUNT_DISTINCT_NONNULL:
		case TdcAggKind::SUM_INT64:
			cs.type_oid = INT8OID;
			cs.typmod = -1;
			cs.typlen = 8;
			cs.typbyval = true;
			cs.decode_kind = ColumnDecodeKind::INT64_INT8;
			cs.logical_type = yaap::core::LogicalType::Bigint();
			break;
		case TdcAggKind::SUM_NUMERIC:
			cs.type_oid = NUMERICOID;
			cs.typmod = MakeNumericTypmod(38, numeric_scale);
			cs.typlen = -1;
			cs.typbyval = false;
			cs.decode_kind = ColumnDecodeKind::INT64_NUMERIC_SCALED;
			cs.logical_type = yaap::core::LogicalType::Decimal(
				38, static_cast<int8_t>(numeric_scale));
			break;
		case TdcAggKind::AVG_NUMERIC:
		case TdcAggKind::STDDEV_SAMP:
			cs.type_oid = NUMERICOID;
			cs.typmod = -1;
			cs.typlen = -1;
			cs.typbyval = false;
			cs.decode_kind = ColumnDecodeKind::INT64_NUMERIC_SCALED;
			cs.logical_type = yaap::core::LogicalType::Decimal(
				38, static_cast<int8_t>(numeric_scale));
			break;
		default:
			return false;
	}
	cs.codec = yaap::adapter::postgres::BuildColumnCodecSpec(cs.logical_type, empty_reg);
	out_schema_col = cs;
	(void) TupleDataLayoutAppendColumn(&out_layout,
		kind == TdcAggKind::SUM_NUMERIC ? TdcColumnKind::INT128 : TdcColumnKind::INT64,
		payload_slot,
		cs.type_oid,
		numeric_scale);
	return true;
}

bool
BuildSeqScanColumns(Oid relid,
			 const std::vector<ColumnRef> &cols,
			 Index expected_varno,
			 std::vector<ColumnSchema> &out,
			 uint8_t &next_int32_slot,
			 uint8_t &next_int64_slot,
			 uint8_t &next_double_slot,
			 yaap::core::TypeRegistry *reg)
{
	yaap::core::TypeRegistry fallback_reg;
	yaap::core::TypeRegistry &eff_reg = (reg != nullptr) ? *reg : fallback_reg;
	Relation rel = relation_open(relid, AccessShareLock);
	TupleDesc td = RelationGetDescr(rel);
	uint8_t next_slot = 0;
	out.clear();
	out.reserve(cols.size());
	for (const ColumnRef &ref : cols)
	{
		const AttrNumber attno = ref.attno;
		if ((expected_varno != 0 && ref.varno != expected_varno) || attno <= 0 || attno > td->natts)
		{
			relation_close(rel, AccessShareLock);
			return false;
		}
		Form_pg_attribute attr = TupleDescAttr(td, attno - 1);
		yaap::adapter::postgres::TypeBindResult bind_res;
		ColumnSchema cs{};
		if (!yaap::adapter::postgres::TypeBinder::TryBindType(
				static_cast<uint32_t>(attr->atttypid),
				attr->atttypmod,
				static_cast<uint32_t>(attr->attcollation),
				eff_reg,
				bind_res) ||
			!MapLogicalTypeToColumnSchema(
				bind_res.logical_type, eff_reg, next_slot++, attno, cs))
		{
			relation_close(rel, AccessShareLock);
			return false;
		}
		out.push_back(cs);
	}
	relation_close(rel, AccessShareLock);
	next_int32_slot = next_slot;
	next_int64_slot = next_slot;
	next_double_slot = next_slot;
	return true;
}

dsa_pointer
BuildAggOutputSchemaDescriptor(const std::vector<ColumnRef> &group_cols,
				       const std::vector<ColumnRef> &available_cols,
				       const std::vector<ColumnSchema> &available_schema,
				       const std::vector<TdcAggKind> &agg_kinds,
				       dsa_area *dsa)
{
	const uint16_t n_groups = static_cast<uint16_t>(group_cols.size());
	const uint16_t n_aggs = static_cast<uint16_t>(agg_kinds.size());
	const uint16_t n_cols = n_groups + n_aggs;
	if (n_cols == 0 || n_cols > kDataChunkMaxSlots)
		return InvalidDsaPointer;
	const Size sz = offsetof(SchemaDescriptor, columns) + static_cast<Size>(n_cols) * sizeof(ColumnSchema);
	dsa_pointer dp = dsa_allocate0(dsa, sz);
	if (!DsaPointerIsValid(dp))
		return InvalidDsaPointer;
	auto *schema = static_cast<SchemaDescriptor *>(dsa_get_address(dsa, dp));
	schema->n_columns = n_cols;
	schema->_pad0 = 0;
	schema->_pad1 = 0;
	for (uint16_t i = 0; i < n_groups; ++i)
	{
		const ColumnRef &ref = group_cols[i];
		const ColumnSchema *src = nullptr;
		if (!LookupRawColumn(ref, available_cols, available_schema, src))
			return InvalidDsaPointer;
		if (src == nullptr)
			return InvalidDsaPointer;
		ColumnSchema cs = *src;
		cs.chunk_slot = static_cast<uint8_t>(i);
		cs.src_attno = 0;
		cs._pad0 = 0;
		schema->columns[i] = cs;
	}
	for (uint16_t a = 0; a < n_aggs; ++a)
	{
		ColumnSchema cs{};
		TupleDataLayout ignored{};
		TupleDataLayoutInit(&ignored);
		if (!AppendAggOutputColumn(agg_kinds[a], 0, static_cast<uint16_t>(n_groups + a), cs, ignored))
			return InvalidDsaPointer;
		schema->columns[n_groups + a] = cs;
	}
	return dp;
}

}  /* namespace translator_detail */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
