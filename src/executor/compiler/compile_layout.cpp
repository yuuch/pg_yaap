#include "compiler/compile_layout.hpp"
#include "common/exec_host_ops.hpp"
#include "types/codec_spec.hpp"
#include "vector/allocator.hpp"

#include <limits>

#include "common/exec_runtime_config.hpp"

namespace pg_yaap {
namespace pipeline {
namespace compiler_layout {

static int32
MakeNumericTypmod(int precision, int scale)
{
	return yaap::core::MakePackedNumericTypmod(precision, scale);
}

bool
LookupRawColumn(const ColumnRef &ref,
		        const std::vector<ColumnRef> &raw_cols_ref,
		        const std::vector<ColumnSchema> &raw_cols,
		        const ColumnSchema *&out_col)
{
	if (raw_cols_ref.size() != raw_cols.size())
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			pg_yaap::host_ops::TraceLogf("pg_yaap: LookupRawColumn mismatched vectors refs=%zu schema=%zu target=(%zu,%zu)",
				 raw_cols_ref.size(),
				 raw_cols.size(),
				 ref.table_index.index,
				 ref.column_index.index);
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
	return static_cast<int16_t>(yaap::core::GetNumericScaleFromPackedTypmod(typmod));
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
		out = static_cast<int8_t>(yaap::core::GetNumericScaleFromPackedTypmod(col.typmod));
		return true;
	}
	out = 0;
	return true;
}

bool
MapLogicalTypeToColumnSchema(const yaap::core::LogicalType &type,
			     const yaap::core::TypeRegistry &reg,
			     uint16_t slot,
			     int16_t src_attno,
			     ColumnSchema &out)
{
	using yaap::core::ColumnCodecKind;
	using yaap::core::kDataChunkMaxSlots;
	using yaap::core::LogicalType;
	using yaap::core::LogicalTypeId;
	using yaap::core::PhysicalType;
	using yaap::core::PhysicalTypeUsesStringBank;

	if (!type.IsValid() || slot >= yaap::core::kDataChunkMaxSlots)
		return false;

	ColumnSchema cs{};
	cs.logical_type = type;
	cs.codec = pg_yaap::host_ops::BuildColumnCodecSpec(type, reg);
	if (type.id != LogicalTypeId::UNTYPED_NULL && cs.codec.kind == ColumnCodecKind::kNone)
		return false;
	if (type.id == LogicalTypeId::UNTYPED_NULL && cs.codec.host_type_tag == 0)
		cs.codec.host_type_tag = pg_yaap::host_ops::PgTypeOidForLogicalType(LogicalType::Varchar());

	cs.type_oid = static_cast<Oid>(cs.codec.host_type_tag);
	cs.typmod = cs.codec.host_type_mod;
	if (type.id == LogicalTypeId::DECIMAL)
	{
		cs.typlen = -1;
		cs.typbyval = false;
		if (cs.typmod < yaap::core::kPackedTypmodHeaderBias)
		{
			const int eff_p = (type.precision > 18 || type.physical_type == PhysicalType::INT128)
				? 38
				: (type.precision > 0 ? static_cast<int>(type.precision) : 18);
			cs.typmod = MakeNumericTypmod(eff_p, static_cast<int>(type.scale));
			cs.codec.host_type_mod = cs.typmod;
		}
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
		       uint16_t slot,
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
		out.codec.host_type_mod = out.typmod;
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
			 col->codec.kind != yaap::core::ColumnCodecKind::kBpchar &&
			 col->codec.kind != yaap::core::ColumnCodecKind::kChar1) ||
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
				    size_t expected_table_index,
				    std::vector<ColumnSchema> &out)
{
	out.clear();
	out.reserve(cols.size());
	uint16_t next_slot = 0;
	for (const ColumnRef &ref : cols)
	{
		const size_t col_idx = ref.column_index.index;
		if (ref.table_index.index != expected_table_index ||
			col_idx >= table_col_types.size())
			return false;
		ColumnSchema cs{};
		if (!MapLogicalTypeToColumnSchema(
				table_col_types[col_idx].logical_type,
				reg,
				next_slot++,
				static_cast<int16_t>(col_idx + 1),
				cs))
			return false;
		out.push_back(cs);
	}
	return true;
}

uint8_t
ColumnSchemaToTdcFlags(const ColumnSchema &cs) noexcept
{
	uint8_t flags = kTdcColFlagNone;
	if (cs.logical_type.TrimsTrailingSpaces() ||
		(cs.codec.kind == yaap::core::ColumnCodecKind::kBpchar))
		flags |= kTdcColFlagTrimsTrailingSpaces;
	if (ColumnSchemaIsSingleByteChar(cs) ||
		(cs.codec.kind == yaap::core::ColumnCodecKind::kChar1 || (cs.codec.kind == yaap::core::ColumnCodecKind::kBpchar && cs.typmod == yaap::core::kPackedTypmodHeaderBias + 1)))
		flags |= kTdcColFlagIsSingleByteChar;
	if (cs.logical_type.id == yaap::core::LogicalTypeId::VARNUMERIC)
	{
		flags |= kTdcColFlagIsVarNumeric;
	}
	else if (ColumnSchemaIsDecimal(cs) ||
			 (yaap::core::CanonicalBankType(cs.storage_phys) != yaap::core::PhysicalType::STRING &&
			  (cs.codec.kind == yaap::core::ColumnCodecKind::kNumericScaled)))
	{
		flags |= kTdcColFlagIsDecimal;
	}
	if (cs.logical_type.id == yaap::core::LogicalTypeId::INTERVAL)
		flags |= kTdcColFlagIsInterval;
	else if (cs.logical_type.id == yaap::core::LogicalTypeId::TIMETZ)
		flags |= kTdcColFlagIsTimetz;
	return flags;
}

bool
ColumnSchemaToTdc(const ColumnSchema &cs, TdcColumnKind &out)
{
	const yaap::core::PhysicalType eff_phys =
		ColumnSchemaIsWideNumeric(cs) ? yaap::core::PhysicalType::INT128 : cs.storage_phys;
	if (eff_phys == yaap::core::PhysicalType::INVALID)
		return false;
	out = PhysicalTypeToTdcKind(eff_phys);
	return true;
}

yaap::core::RelOffset
PackSchemaDescriptor(yaap::core::CompiledPlanArenaBuilder &arena,
                     const std::vector<ColumnSchema> &columns)
{
	if (columns.size() > std::numeric_limits<uint16_t>::max())
		return yaap::core::RelOffset{};
	const uint16_t n_cols = static_cast<uint16_t>(columns.size());
	const size_t sz = offsetof(SchemaDescriptor, columns) +
		static_cast<size_t>(n_cols) * sizeof(ColumnSchema);
	const yaap::core::RelOffset off = arena.AllocateRawBytes(sz, alignof(SchemaDescriptor));
	auto *schema = static_cast<SchemaDescriptor *>(arena.MutableRawPtr(off, sz));
	schema->n_columns = n_cols;
	schema->_pad0 = 0;
	schema->_pad1 = 0;
	for (uint16_t i = 0; i < n_cols; ++i)
		schema->columns[i] = columns[i];
	return off;
}

bool
BuildColumnOnlyLayout(const std::vector<ColumnSchema> &columns, TupleDataLayoutSpec &out)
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
				TupleDataLayoutSpec &out)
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
	uint16_t next_output_slot = 0;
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
			HashJoinOutputColumnDesc mark_desc{};
			mark_desc.side = HashJoinOutputSide::MARK;
			mark_desc.storage_phys = yaap::core::PhysicalType::INT8;
			mark_desc.flags = kHashJoinOutFlagValid;
			mark_desc.input_chunk_slot = 0;
			mark_desc.output_chunk_slot = mark_col.chunk_slot;
			out_mappings.push_back(mark_desc);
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
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: hash join output mapping missing ref=(%zu,%zu) left_cols=%zu right_cols=%zu",
					 ref.table_index.index,
					 ref.column_index.index,
					 left_cols.size(),
					 right_cols.size());
			return false;
		}

		ColumnSchema out_col = *src;
		out_col.chunk_slot = next_output_slot++;
		if (out_col.chunk_slot >= yaap::core::kDataChunkMaxSlots)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: hash join output mapping slot overflow ref=(%zu,%zu) slot=%u phys=%u",
					 ref.table_index.index,
					 ref.column_index.index,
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
			     const std::vector<uint16_t> &agg_input_cols,
			     const std::vector<TdcAggKind> &agg_kinds,
			     const std::vector<int16_t> &agg_numeric_scales,
			     TupleDataLayoutSpec &out,
			     const std::vector<uint16_t> *agg_state_widths,
			     const std::vector<uint16_t> *agg_state_aligns,
			     const std::vector<uint64_t> *agg_hashes)
{
	TupleDataLayoutInit(&out);
	for (size_t g = 0; g < group_cols.size(); ++g)
	{
		const ColumnRef &group_col = group_cols[g];
		uint16_t src_idx = 0;
		bool found = false;
		if (g < input_cols.size() && input_cols[g] == group_col)
		{
			src_idx = static_cast<uint16_t>(g);
			found = true;
		}
		else
		{
			for (uint16_t i = 0; i < input_cols.size(); ++i)
			{
				if (input_cols[i] == group_col)
				{
					src_idx = i;
					found = true;
					break;
				}
			}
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
	if (agg_input_cols.size() != agg_kinds.size() || agg_input_cols.size() != agg_numeric_scales.size())
		return false;
	for (size_t i = 0; i < agg_input_cols.size(); ++i)
	{
		const uint16_t custom_w = (agg_state_widths != nullptr && i < agg_state_widths->size())
			? (*agg_state_widths)[i] : 0;
		const uint16_t custom_al = (agg_state_aligns != nullptr && i < agg_state_aligns->size())
			? (*agg_state_aligns)[i] : 8;
		const uint64_t agg_h = (agg_hashes != nullptr && i < agg_hashes->size())
			? (*agg_hashes)[i] : 0;
		(void) TupleDataLayoutAppendAggregate(&out,
			agg_kinds[i],
			agg_input_cols[i],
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

}  /* namespace compiler_layout */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
