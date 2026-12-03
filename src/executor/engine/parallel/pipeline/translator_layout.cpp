#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "adapter/postgres/types/pg_numeric_layout.h"
#include "adapter/postgres/types/type_binder.hpp"
#include "parallel/pipeline/translator_internal.hpp"
#include "core/data_chunk.hpp"

#include <limits>

extern "C" {
#include "access/relation.h"
#include "access/tupdesc.h"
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

static int32
MakeNumericTypmod(int precision, int scale)
{
	return yaap::adapter::postgres::PgMakeNumericTypmod(precision, scale);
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
	return static_cast<int16_t>(yaap::adapter::postgres::PgGetNumericScaleFromTypmod(typmod));
}

bool
ColumnNumericScale(const ColumnSchema &col, int8_t &out)
{
	if (ColumnSchemaIsDecimal(col))
	{
		if (col.logical_type.IsValid() &&
			col.logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
		{
			out = col.logical_type.scale;
			return true;
		}
		out = static_cast<int8_t>(yaap::adapter::postgres::PgGetNumericScaleFromTypmod(col.typmod));
		return true;
	}
	out = 0;
	return true;
}

bool
ScaleNumericConstDatumToInt64(Const *c, int8_t &out_scale, int64_t &out_value)
{
	if (c == nullptr || c->constisnull ||
		!yaap::adapter::postgres::PgEdgeCodec::IsPgNumericOid(c->consttype))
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
	if (c == nullptr || c->constisnull ||
		!yaap::adapter::postgres::PgEdgeCodec::IsPgNumericOid(c->consttype) ||
		target_scale < 0)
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
	using yaap::adapter::postgres::PgEdgeCodec;
	using yaap::core::LogicalType;
	using yaap::core::LogicalTypeId;
	using yaap::core::PhysicalType;
	using yaap::core::PhysicalTypeUsesStringBank;

	if (!type.IsValid() || slot >= kDataChunkMaxSlots)
		return false;

	ColumnSchema cs{};
	cs.logical_type = type;
	cs.codec = BuildColumnCodecSpec(type, reg);
	if (type.id != LogicalTypeId::UNTYPED_NULL && cs.codec.kind == PgCodecKind::kNone)
		return false;
	if (type.id == LogicalTypeId::UNTYPED_NULL && cs.codec.pg_type_oid == 0)
		cs.codec.pg_type_oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Varchar());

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
	cs.storage_phys = type.StoragePhysicalType();
	cs.schema_flags = kColumnSchemaFlagNone;
	if ((cs.storage_phys == PhysicalType::INT64 ||
		 cs.storage_phys == PhysicalType::INT128) &&
		type.id == LogicalTypeId::DECIMAL)
		cs.schema_flags |= kColumnSchemaFlagDecimal;
	if (cs.storage_phys == PhysicalType::INT8 && type.IsSingleByteChar())
		cs.schema_flags |= kColumnSchemaFlagSingleByteChar;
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
		const uint8_t out_prec =
			(effective.precision > 18 || effective.physical_type == yaap::core::PhysicalType::INT128) ? 38 : 18;
		effective.precision = out_prec;
		effective.physical_type =
			(out_prec > 18) ? yaap::core::PhysicalType::INT128 : yaap::core::PhysicalType::INT64;
		if (!MapLogicalTypeToColumnSchema(effective, reg, slot, 0, out))
			return false;
		out.typmod = MakeNumericTypmod(out_prec, effective.scale);
		out.codec.pg_typmod = out.typmod;
		return true;
	}
	return MapLogicalTypeToColumnSchema(effective, reg, slot, 0, out);
}

bool
TryBuildPerfectHashSpec(const std::vector<ColumnRef> &group_cols,
			     const std::vector<ColumnRef> &input_cols,
			     const std::vector<ColumnSchema> &input_columns,
			     uint32_t &out_capacity)
{
	using yaap::adapter::postgres::PgEdgeCodec;
	constexpr uint32_t kPerfectHashRadix = 257u; /* 0..255 byte values + 256 NULL code */
	constexpr uint32_t kPerfectHashMaxCapacity = kPerfectHashRadix * kPerfectHashRadix;
	if (group_cols.empty())
		return false;
	uint32_t capacity = 1;
	for (const ColumnRef &group_col : group_cols)
	{
		const ColumnSchema *col = nullptr;
		if (!LookupRawColumn(group_col, input_cols, input_columns, col))
			return false;
		if (!ColumnSchemaIsSingleByteChar(*col) ||
			(!col->logical_type.IsSingleByteChar() &&
			 !PgEdgeCodec::IsPgBpcharOid(col->type_oid) &&
			 !PgEdgeCodec::IsPgCharOid(col->type_oid)) ||
			capacity > kPerfectHashMaxCapacity / kPerfectHashRadix)
			return false;
		capacity *= kPerfectHashRadix;
	}
	out_capacity = capacity;
	return capacity > 0 && capacity <= kPerfectHashMaxCapacity;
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

static uint8_t
ColumnSchemaToTdcFlags(const ColumnSchema &cs) noexcept
{
	using yaap::adapter::postgres::PgEdgeCodec;
	uint8_t flags = kTdcColFlagNone;
	if (cs.logical_type.TrimsTrailingSpaces() ||
		PgEdgeCodec::IsPgBpcharOid(cs.type_oid))
		flags |= kTdcColFlagTrimsTrailingSpaces;
	if (ColumnSchemaIsSingleByteChar(cs) ||
		PgEdgeCodec::IsPgSingleByteCharType(cs.type_oid, cs.typmod))
		flags |= kTdcColFlagIsSingleByteChar;
	if (ColumnSchemaIsDecimal(cs) ||
		PgEdgeCodec::IsPgNumericOid(cs.type_oid))
		flags |= kTdcColFlagIsDecimal;
	return flags;
}

static bool
ColumnSchemaToTdc(const ColumnSchema &cs, TdcColumnKind &out)
{
	const yaap::core::PhysicalType eff_phys =
		ColumnSchemaIsWideNumeric(cs) ? yaap::core::PhysicalType::INT128 : cs.storage_phys;
	if (eff_phys == yaap::core::PhysicalType::INVALID)
		return false;
	out = PhysicalTypeToTdcKind(eff_phys);
	return true;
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
		(void) TupleDataLayoutAppendColumn(
			&out, tdc_kind, cs.chunk_slot, cs.type_oid, numeric_scale, ColumnSchemaToTdcFlags(cs));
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
				HashJoinOutputSide::MARK, 0, yaap::core::PhysicalType::INT8,
				mark_col.chunk_slot, kHashJoinOutFlagValid});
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
		out_col.chunk_slot = next_output_slot++;
		if (out_col.chunk_slot >= kDataChunkMaxSlots)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG,
					 "pg_yaap: hash join output mapping slot overflow ref=(%u,%d) slot=%u phys=%u",
					 ref.varno,
					 ref.attno,
					 out_col.chunk_slot,
					 static_cast<unsigned>(src->storage_phys));
			return false;
		}
		out_col.src_attno = 0;
		out_schema.push_back(out_col);

		HashJoinOutputColumnDesc mapping{};
		mapping.side = side;
		mapping.input_chunk_slot = src->chunk_slot;
		mapping.storage_phys = src->storage_phys;
		mapping.output_chunk_slot = out_col.chunk_slot;
		mapping.flags = static_cast<uint8_t>(
			kHashJoinOutFlagValid | (ColumnSchemaIsDecimal(*src) ? kHashJoinOutFlagDecimal : 0));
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
			     TupleDataLayout &out,
			     const std::vector<uint16_t> *agg_state_widths,
			     const std::vector<uint16_t> *agg_state_aligns,
			     const std::vector<uint64_t> *agg_hashes)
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
		(void) TupleDataLayoutAppendColumn(
			&out, tdc_kind, cs.chunk_slot, cs.type_oid, numeric_scale, ColumnSchemaToTdcFlags(cs));
	}
	if (agg_funcs.size() != agg_kinds.size() || agg_funcs.size() != agg_numeric_scales.size())
		return false;
	for (size_t i = 0; i < agg_funcs.size(); ++i)
	{
		const uint16_t custom_w = (agg_state_widths != nullptr && i < agg_state_widths->size())
			? (*agg_state_widths)[i] : 0;
		const uint16_t custom_al = (agg_state_aligns != nullptr && i < agg_state_aligns->size())
			? (*agg_state_aligns)[i] : 8;
		const uint64_t agg_h = (agg_hashes != nullptr && i < agg_hashes->size())
			? (*agg_hashes)[i] : 0;
		(void) TupleDataLayoutAppendAggregate(&out,
			agg_kinds[i],
			agg_funcs[i].input_col_idx,
			agg_funcs[i].agg_oid,
			agg_numeric_scales[i],
			yaap::core::PhysicalType::INT64,
			yaap::core::PhysicalType::INT64,
			custom_w,
			custom_al,
			agg_h);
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
	using yaap::adapter::postgres::PgEdgeCodec;
	using yaap::core::LogicalType;
	using yaap::core::PhysicalType;
	yaap::core::TypeRegistry empty_reg;
	ColumnSchema cs{};
	cs.chunk_slot = static_cast<uint8_t>(payload_slot);
	cs.src_attno = 0;
	cs.schema_flags = kColumnSchemaFlagNone;
	switch (kind)
	{
		case TdcAggKind::COUNT_STAR:
		case TdcAggKind::COUNT_NONNULL:
		case TdcAggKind::COUNT_DISTINCT_NONNULL:
		case TdcAggKind::SUM_INT64:
			cs.logical_type = LogicalType::Bigint();
			cs.type_oid = PgEdgeCodec::PgTypeOidForLogicalType(cs.logical_type);
			cs.typmod = -1;
			cs.typlen = 8;
			cs.typbyval = true;
			cs.storage_phys = PhysicalType::INT64;
			break;
		case TdcAggKind::SUM_NUMERIC:
			cs.logical_type = LogicalType::Decimal(38, static_cast<int8_t>(numeric_scale));
			cs.type_oid = PgEdgeCodec::PgTypeOidForLogicalType(cs.logical_type);
			cs.typmod = MakeNumericTypmod(38, numeric_scale);
			cs.typlen = -1;
			cs.typbyval = false;
			cs.storage_phys = PhysicalType::INT128;
			cs.schema_flags |= kColumnSchemaFlagDecimal;
			break;
		case TdcAggKind::AVG_NUMERIC:
		case TdcAggKind::STDDEV_SAMP:
			cs.logical_type = LogicalType::Decimal(38, static_cast<int8_t>(numeric_scale));
			cs.type_oid = PgEdgeCodec::PgTypeOidForLogicalType(cs.logical_type);
			cs.typmod = -1;
			cs.typlen = -1;
			cs.typbyval = false;
			cs.storage_phys = PhysicalType::INT128;
			cs.schema_flags |= kColumnSchemaFlagDecimal;
			break;
		default:
			return false;
	}
	cs.codec = yaap::adapter::postgres::BuildColumnCodecSpec(cs.logical_type, empty_reg);
	out_schema_col = cs;
	(void) TupleDataLayoutAppendColumn(&out_layout,
		PhysicalTypeToTdcKind(cs.storage_phys),
		payload_slot,
		cs.type_oid,
		numeric_scale,
		ColumnSchemaToTdcFlags(cs));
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
