extern "C" {
#include "postgres.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/fmgrprotos.h"
#include "utils/numeric.h"
#include "utils/timestamp.h"
#include "utils/uuid.h"
#include "varatt.h"
}

#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "executor/engine/core/types.hpp"
#include "expression/expr_executor.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace yaap::adapter::postgres {

using yaap::core::BatchVectorBank;
using yaap::core::CoreErrorCode;
using yaap::core::CoreEvalError;
using yaap::core::EvalBatch;
using yaap::core::EvalBatchArena;
using yaap::core::EvalStringRef;
using yaap::core::ExternalTypeDescriptor;
using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::NumericWideInt;
using yaap::core::PhysicalType;
using yaap::core::StepOperand;
using yaap::core::TypeRegistry;
using yaap::core::WideIntHigh64;
using yaap::core::WideIntLow64;
using yaap::core::kInvalidTypeHandle;

PgCodecKind
ClassifyPgTypeOidCodec(uint32_t pg_type_oid,
					   PhysicalType phys,
					   uint16_t fixed_len,
					   uint8_t byval_len) noexcept
{
	switch (pg_type_oid)
	{
		case BOOLOID:        return PgCodecKind::kBool;
		case CHAROID:        return PgCodecKind::kChar1;
		case INT2OID:        return PgCodecKind::kInt2;
		case INT4OID:        return PgCodecKind::kInt4;
		case INT8OID:        return PgCodecKind::kInt8;
		case OIDOID:
		case REGPROCOID:
		case REGPROCEDUREOID:
		case REGOPEROID:
		case REGOPERATOROID:
		case REGCLASSOID:
		case REGTYPEOID:
		case REGROLEOID:
		case REGNAMESPACEOID:
		case XIDOID:
		case CIDOID:
			return PgCodecKind::kUInt32Oid;
		case FLOAT4OID:      return PgCodecKind::kFloat4;
		case FLOAT8OID:      return PgCodecKind::kFloat8;
		case NUMERICOID:     return PgCodecKind::kNumericScaled;
		case DATEOID:        return PgCodecKind::kDate;
		case TIMEOID:        return PgCodecKind::kTime;
		case TIMESTAMPOID:   return PgCodecKind::kTimestamp;
		case TIMESTAMPTZOID: return PgCodecKind::kTimestamptz;
		case TEXTOID:        return PgCodecKind::kText;
		case VARCHAROID:     return PgCodecKind::kVarchar;
		case BPCHAROID:      return PgCodecKind::kBpchar;
		case NAMEOID:        return PgCodecKind::kName;
		case UUIDOID:        return PgCodecKind::kUuid;
		case BYTEAOID:       return PgCodecKind::kBytea;
		default:             break;
	}
	if (phys == PhysicalType::UINT32)
		return PgCodecKind::kUInt32Oid;
	if (phys == PhysicalType::FIXED_BYTES && fixed_len > 0)
		return PgCodecKind::kFixedPassThrough;
	if (phys == PhysicalType::VAR_BYTES || phys == PhysicalType::STRING)
		return PgCodecKind::kVarlenaPassThrough;
	if (byval_len > 0)
		return PgCodecKind::kByValPassThrough;
	return PgCodecKind::kNone;
}

PgColumnCodecSpec
BuildColumnCodecSpec(const LogicalType &type, const TypeRegistry &reg) noexcept
{
	PgColumnCodecSpec spec{};
	spec.physical_type = static_cast<uint8_t>(type.physical_type);
	spec.scale = type.scale;
	spec.fixed_len = type.fixed_byte_len;
	spec.byval_len = static_cast<uint8_t>(yaap::core::PhysicalTypeByteWidth(type.physical_type));

	if (type.ext_handle != kInvalidTypeHandle)
	{
		if (const ExternalTypeDescriptor *ext = reg.Find(type.ext_handle))
		{
			spec.pg_type_oid = ext->host_type_tag;
			spec.pg_typmod = ext->host_type_mod;
		}
	}

	if (spec.pg_type_oid == 0)
	{
		switch (type.id)
		{
			case LogicalTypeId::BOOLEAN:     spec.pg_type_oid = BOOLOID; break;
			case LogicalTypeId::TINYINT:     spec.pg_type_oid = CHAROID; break;
			case LogicalTypeId::SMALLINT:    spec.pg_type_oid = INT2OID; break;
			case LogicalTypeId::INTEGER:     spec.pg_type_oid = INT4OID; break;
			case LogicalTypeId::BIGINT:      spec.pg_type_oid = INT8OID; break;
			case LogicalTypeId::UINTEGER:    spec.pg_type_oid = OIDOID; break;
			case LogicalTypeId::REAL:        spec.pg_type_oid = FLOAT4OID; break;
			case LogicalTypeId::DOUBLE:      spec.pg_type_oid = FLOAT8OID; break;
			case LogicalTypeId::DECIMAL:
				spec.pg_type_oid = NUMERICOID;
				if (type.precision > 0)
					spec.pg_typmod = ((static_cast<int32_t>(type.precision) << 16) |
									  (static_cast<int32_t>(type.scale) & 0x7FF)) + VARHDRSZ;
				break;
			case LogicalTypeId::DATE:        spec.pg_type_oid = DATEOID; break;
			case LogicalTypeId::TIME:        spec.pg_type_oid = TIMEOID; break;
			case LogicalTypeId::TIMESTAMP:   spec.pg_type_oid = TIMESTAMPOID; break;
			case LogicalTypeId::TIMESTAMPTZ: spec.pg_type_oid = TIMESTAMPTZOID; break;
			case LogicalTypeId::VARCHAR:     spec.pg_type_oid = TEXTOID; break;
			case LogicalTypeId::BPCHAR:
				spec.pg_type_oid = BPCHAROID;
				if (type.fixed_byte_len > 0)
					spec.pg_typmod = static_cast<int32_t>(type.fixed_byte_len) + VARHDRSZ;
				break;
			case LogicalTypeId::UUID:
				spec.pg_type_oid = UUIDOID;
				spec.fixed_len = UUID_LEN;
				break;
			case LogicalTypeId::VARBINARY:   spec.pg_type_oid = BYTEAOID; break;
			default: break;
		}
	}

	spec.kind = ClassifyPgTypeOidCodec(
		spec.pg_type_oid, type.physical_type, spec.fixed_len, spec.byval_len);
	return spec;
}

Datum
PgEdgeCodec::EncodeInt32SlotDatum(const PgColumnCodecSpec &spec, int32_t val)
{
	switch (spec.kind)
	{
		case PgCodecKind::kBool:     return BoolGetDatum(val != 0);
		case PgCodecKind::kChar1:    return CharGetDatum(static_cast<char>(val));
		case PgCodecKind::kBpchar:
		{
			BpChar *bp = static_cast<BpChar *>(palloc(VARHDRSZ + 1));
			SET_VARSIZE(bp, VARHDRSZ + 1);
			VARDATA(bp)[0] = static_cast<char>(val);
			return PointerGetDatum(bp);
		}
		case PgCodecKind::kInt2:     return Int16GetDatum(static_cast<int16>(val));
		case PgCodecKind::kDate:     return DateADTGetDatum(static_cast<DateADT>(val));
		case PgCodecKind::kUInt32Oid: return ObjectIdGetDatum(static_cast<Oid>(static_cast<uint32_t>(val)));
		case PgCodecKind::kInt8:     return Int64GetDatum(static_cast<int64>(val));
		case PgCodecKind::kFloat4:   return Float4GetDatum(static_cast<float>(val));
		case PgCodecKind::kFloat8:   return Float8GetDatum(static_cast<double>(val));
		case PgCodecKind::kNumericScaled:
			return NumericGetDatum(::int64_div_fast_to_numeric(val, 0));
		case PgCodecKind::kByValPassThrough:
			if (spec.byval_len == 1) return Int8GetDatum(static_cast<int8>(val));
			if (spec.byval_len == 2) return Int16GetDatum(static_cast<int16>(val));
			if (spec.byval_len == 4)
				return (spec.physical_type == static_cast<uint8_t>(PhysicalType::UINT32))
					? UInt32GetDatum(static_cast<uint32_t>(val))
					: Int32GetDatum(val);
			return Int64GetDatum(static_cast<int64>(val));
		default:
			return Int32GetDatum(val);
	}
}

Datum
PgEdgeCodec::EncodeInt64SlotDatum(const PgColumnCodecSpec &spec, int64_t val)
{
	switch (spec.kind)
	{
		case PgCodecKind::kNumericScaled:
			return NumericGetDatum(::int64_div_fast_to_numeric(val, spec.scale));
		case PgCodecKind::kFloat8:     return Float8GetDatum(static_cast<double>(val));
		case PgCodecKind::kFloat4:     return Float4GetDatum(static_cast<float>(val));
		case PgCodecKind::kBool:       return BoolGetDatum(val != 0);
		case PgCodecKind::kChar1:      return CharGetDatum(static_cast<char>(val));
		case PgCodecKind::kBpchar:     return EncodeInt32SlotDatum(spec, static_cast<int32_t>(val));
		case PgCodecKind::kInt2:       return Int16GetDatum(static_cast<int16>(val));
		case PgCodecKind::kInt4:       return Int32GetDatum(static_cast<int32>(val));
		case PgCodecKind::kUInt32Oid:  return ObjectIdGetDatum(static_cast<Oid>(static_cast<uint32_t>(val)));
		case PgCodecKind::kDate:       return DateADTGetDatum(static_cast<DateADT>(val));
		case PgCodecKind::kTime:       return TimeADTGetDatum(static_cast<TimeADT>(val));
		case PgCodecKind::kTimestamp:  return TimestampGetDatum(static_cast<Timestamp>(val));
		case PgCodecKind::kTimestamptz: return TimestampTzGetDatum(static_cast<TimestampTz>(val));
		case PgCodecKind::kByValPassThrough:
			if (spec.byval_len == 1) return Int8GetDatum(static_cast<int8>(val));
			if (spec.byval_len == 2) return Int16GetDatum(static_cast<int16>(val));
			if (spec.byval_len == 4)
				return (spec.physical_type == static_cast<uint8_t>(PhysicalType::UINT32))
					? UInt32GetDatum(static_cast<uint32_t>(val))
					: Int32GetDatum(static_cast<int32>(val));
			return Int64GetDatum(val);
		default:
			return Int64GetDatum(val);
	}
}

Datum
PgEdgeCodec::EncodeScaledInt64SlotDatum(const PgColumnCodecSpec &spec,
										int64_t val,
										int16_t scale_override)
{
	const int scale = (scale_override >= 0) ? scale_override : spec.scale;
	Numeric num_val = ::int64_div_fast_to_numeric(val, scale);
	switch (spec.kind)
	{
		case PgCodecKind::kFloat8: return DirectFunctionCall1(numeric_float8, NumericGetDatum(num_val));
		case PgCodecKind::kFloat4: return DirectFunctionCall1(numeric_float4, NumericGetDatum(num_val));
		case PgCodecKind::kInt8:   return DirectFunctionCall1(numeric_int8, NumericGetDatum(num_val));
		case PgCodecKind::kInt4:   return DirectFunctionCall1(numeric_int4, NumericGetDatum(num_val));
		case PgCodecKind::kInt2:   return DirectFunctionCall1(numeric_int2, NumericGetDatum(num_val));
		default:                   return NumericGetDatum(num_val);
	}
}

Datum
PgEdgeCodec::EncodeWide128SlotDatum(const PgColumnCodecSpec &spec,
									NumericWideInt val,
									int16_t scale_override)
{
	const int scale = (scale_override >= 0) ? scale_override : spec.scale;
	Numeric num_val = pg_yaap::WideIntToNumeric(val, scale);
	switch (spec.kind)
	{
		case PgCodecKind::kFloat8: return DirectFunctionCall1(numeric_float8, NumericGetDatum(num_val));
		case PgCodecKind::kFloat4: return DirectFunctionCall1(numeric_float4, NumericGetDatum(num_val));
		case PgCodecKind::kInt8:   return DirectFunctionCall1(numeric_int8, NumericGetDatum(num_val));
		case PgCodecKind::kInt4:   return DirectFunctionCall1(numeric_int4, NumericGetDatum(num_val));
		case PgCodecKind::kInt2:   return DirectFunctionCall1(numeric_int2, NumericGetDatum(num_val));
		default:                   return NumericGetDatum(num_val);
	}
}

Datum
PgEdgeCodec::EncodeDoubleSlotDatum(const PgColumnCodecSpec &spec, double val)
{
	switch (spec.kind)
	{
		case PgCodecKind::kFloat4:
			return Float4GetDatum(static_cast<float>(val));
		case PgCodecKind::kNumericScaled:
			return DirectFunctionCall1(float8_numeric, Float8GetDatum(val));
		default:
			return Float8GetDatum(val);
	}
}

Datum
PgEdgeCodec::EncodeStringSlotDatum(const PgColumnCodecSpec &spec,
								   const char *ptr,
								   uint32_t len)
{
	if (ptr == nullptr && len > 0)
		ereport(ERROR, (errmsg("pg_yaap: string output missing arena backing")));
	const char *safe_ptr = (ptr != nullptr) ? ptr : "";

	switch (spec.kind)
	{
		case PgCodecKind::kText:
			return PointerGetDatum(cstring_to_text_with_len(safe_ptr, static_cast<int>(len)));
		case PgCodecKind::kVarchar:
		{
			VarChar *vc = reinterpret_cast<VarChar *>(
				cstring_to_text_with_len(safe_ptr, static_cast<int>(len)));
			return PointerGetDatum(vc);
		}
		case PgCodecKind::kBpchar:
		{
			char *cstr = pnstrdup(safe_ptr, len);
			return DirectFunctionCall3(bpcharin,
									   CStringGetDatum(cstr),
									   ObjectIdGetDatum(InvalidOid),
									   Int32GetDatum(spec.pg_typmod));
		}
		case PgCodecKind::kName:
		{
			Name name_out = static_cast<Name>(palloc0(NAMEDATALEN));
			const uint32_t copy_n = std::min<uint32_t>(len, NAMEDATALEN - 1);
			if (copy_n > 0)
				std::memcpy(NameStr(*name_out), safe_ptr, copy_n);
			return NameGetDatum(name_out);
		}
		case PgCodecKind::kUuid:
		{
			if (len != UUID_LEN)
				ereport(ERROR, (errmsg("pg_yaap: expected 16-byte uuid payload, got %u", len)));
			pg_uuid_t *u = static_cast<pg_uuid_t *>(palloc(sizeof(pg_uuid_t)));
			std::memcpy(u->data, safe_ptr, UUID_LEN);
			return UUIDPGetDatum(u);
		}
		case PgCodecKind::kBytea:
		case PgCodecKind::kVarlenaPassThrough:
		{
			bytea *res = static_cast<bytea *>(palloc(VARHDRSZ + len));
			SET_VARSIZE(res, VARHDRSZ + len);
			if (len > 0)
				std::memcpy(VARDATA(res), safe_ptr, len);
			return PointerGetDatum(res);
		}
		case PgCodecKind::kFixedPassThrough:
		{
			const uint32_t out_n = (spec.fixed_len > 0) ? spec.fixed_len : len;
			char *buf = static_cast<char *>(palloc0(std::max<uint32_t>(out_n, 1)));
			const uint32_t copy_n = std::min<uint32_t>(len, out_n);
			if (copy_n > 0)
				std::memcpy(buf, safe_ptr, copy_n);
			return PointerGetDatum(buf);
		}
		default:
			ereport(ERROR,
					(errmsg("pg_yaap: unsupported string codec %u for PG oid %u",
							static_cast<unsigned>(spec.kind),
							spec.pg_type_oid)));
			return (Datum) 0;
	}
}

Datum
PgEdgeCodec::EncodeDatumFromEvalRow(const PgColumnCodecSpec &spec,
									const EvalBatch &batch,
									const StepOperand &op,
									uint16_t row)
{
	const EvalBatchArena &arena = *batch.arena;
	const bool is_const = arena.IsConstant(op.slot);

	switch (op.bank)
	{
		case BatchVectorBank::INT32:
		{
			const int32_t v = is_const
				? arena.ConstantInt32(op.slot)
				: arena.TryInt32Slot(op.slot)[row];
			return EncodeInt32SlotDatum(spec, v);
		}
		case BatchVectorBank::INT64:
		{
			if ((is_const && arena.ConstantIsWide128(op.slot)) ||
				(!is_const && arena.HasWide128(op.slot)))
			{
				const NumericWideInt w = is_const
					? arena.ConstantWide128(op.slot)
					: arena.GetWide128(op.slot, row);
				return EncodeWide128SlotDatum(spec, w, op.type.scale);
			}
			const int64_t v = is_const
				? arena.ConstantInt64(op.slot)
				: arena.TryInt64Slot(op.slot)[row];
			PgColumnCodecSpec tmp = spec;
			if (op.type.id == LogicalTypeId::DECIMAL)
				tmp.scale = op.type.scale;
			return EncodeInt64SlotDatum(tmp, v);
		}
		case BatchVectorBank::DOUBLE:
		{
			const double v = is_const
				? arena.ConstantDouble(op.slot)
				: arena.TryDoubleSlot(op.slot)[row];
			return EncodeDoubleSlotDatum(spec, v);
		}
		case BatchVectorBank::STRING:
		{
			const EvalStringRef ref = is_const
				? arena.ConstantString(op.slot)
				: arena.TryStringSlot(op.slot)[row];
			const char *ptr = batch.GetStringPtr(ref);
			return EncodeStringSlotDatum(spec, ptr, ref.len);
		}
	}
	return (Datum) 0;
}

static inline void
DecodeStringPayload(const PgColumnCodecSpec &spec,
					Datum datum,
					const char *&out_ptr,
					uint32_t &out_len,
					struct varlena *&detoast_to_free)
{
	detoast_to_free = nullptr;
	switch (spec.kind)
	{
		case PgCodecKind::kName:
		{
			const char *s = NameStr(*DatumGetName(datum));
			out_ptr = s;
			out_len = static_cast<uint32_t>(strnlen(s, NAMEDATALEN));
			return;
		}
		case PgCodecKind::kUuid:
		{
			pg_uuid_t *u = DatumGetUUIDP(datum);
			out_ptr = reinterpret_cast<const char *>(u->data);
			out_len = UUID_LEN;
			return;
		}
		case PgCodecKind::kCString:
		{
			const char *s = DatumGetCString(datum);
			out_ptr = (s != nullptr) ? s : "";
			out_len = static_cast<uint32_t>(std::strlen(out_ptr));
			return;
		}
		case PgCodecKind::kFixedPassThrough:
		{
			out_ptr = DatumGetPointer(datum);
			out_len = spec.fixed_len;
			return;
		}
		default:
		{
			struct varlena *raw = reinterpret_cast<struct varlena *>(DatumGetPointer(datum));
			struct varlena *packed = PG_DETOAST_DATUM_PACKED(datum);
			if (packed != raw)
				detoast_to_free = packed;
			out_ptr = VARDATA_ANY(packed);
			out_len = static_cast<uint32_t>(VARSIZE_ANY_EXHDR(packed));
			return;
		}
	}
}

void
PgEdgeCodec::DecodeDatumToEvalSlot(const PgColumnCodecSpec &spec,
								   Datum datum,
								   bool is_null,
								   EvalBatchArena &arena,
								   const StepOperand &out,
								   uint16_t row)
{
	uint8_t *nulls = arena.EnsureNullsSlot(out.slot);
	if (is_null)
	{
		nulls[row] = 1;
		return;
	}
	nulls[row] = 0;

	switch (out.bank)
	{
		case BatchVectorBank::INT32:
		{
			int32_t v = 0;
			switch (spec.kind)
			{
				case PgCodecKind::kBool:  v = DatumGetBool(datum) ? 1 : 0; break;
				case PgCodecKind::kChar1: v = static_cast<int32_t>(static_cast<uint8_t>(DatumGetChar(datum))); break;
				case PgCodecKind::kBpchar:
				{
					const char *ptr = nullptr;
					uint32_t len = 0;
					struct varlena *detoast = nullptr;
					DecodeStringPayload(spec, datum, ptr, len, detoast);
					v = (len > 0)
						? static_cast<int32_t>(static_cast<uint8_t>(ptr[0]))
						: static_cast<int32_t>(' ');
					if (detoast != nullptr)
						pfree(detoast);
					break;
				}
				case PgCodecKind::kInt2:  v = static_cast<int32_t>(DatumGetInt16(datum)); break;
				case PgCodecKind::kDate:  v = static_cast<int32_t>(DatumGetDateADT(datum)); break;
				case PgCodecKind::kByValPassThrough:
					v = (spec.byval_len == 1) ? static_cast<int32_t>(static_cast<int8_t>(DatumGetUInt8(datum)))
						: (spec.byval_len == 2 ? static_cast<int32_t>(DatumGetInt16(datum))
											   : DatumGetInt32(datum));
					break;
				default:
					v = DatumGetInt32(datum);
					break;
			}
			arena.EnsureInt32Slot(out.slot)[row] = v;
			break;
		}
		case BatchVectorBank::INT64:
		{
			if (spec.kind == PgCodecKind::kNumericScaled)
			{
				const int8_t target_scale = out.type.scale >= 0 ? out.type.scale : spec.scale;
				struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(datum));
				struct varlena *packed_vl = VARATT_IS_EXTENDED(raw_vl) ? PG_DETOAST_DATUM_PACKED(datum) : raw_vl;
				struct PackedGuard {
					struct varlena *raw;
					struct varlena *packed;
					~PackedGuard() { if (packed != nullptr && packed != raw) pfree(packed); }
				} guard{raw_vl, packed_vl};
				Datum unpacked = PointerGetDatum(packed_vl);

				int64_t s64 = 0;
				if (!arena.HasWide128(out.slot) &&
					pg_yaap::TryFastNumericToScaledInt64(unpacked, target_scale, &s64))
				{
					arena.EnsureInt64Slot(out.slot)[row] = s64;
				}
				else
				{
					NumericWideInt w{};
					bool ok = pg_yaap::TryFastNumericToScaledWideInt(unpacked, target_scale, &w);
					if (!ok && !pg_yaap::VolVecNumericIsSpecial(packed_vl))
					{
						Datum rounded = DirectFunctionCall2(numeric_round, unpacked, Int32GetDatum(target_scale));
						struct varlena *r_raw = reinterpret_cast<struct varlena *>(DatumGetPointer(rounded));
						struct varlena *r_packed = VARATT_IS_EXTENDED(r_raw) ? PG_DETOAST_DATUM_PACKED(rounded) : r_raw;
						ok = pg_yaap::TryFastNumericToScaledWideInt(PointerGetDatum(r_packed), target_scale, &w);
						if (r_packed != nullptr && r_packed != r_raw)
							pfree(r_packed);
						if (r_raw != nullptr)
							pfree(r_raw);
					}
					if (!ok)
						throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
											"numeric return value exceeds 128-bit precision");
					if (!arena.HasWide128(out.slot) && yaap::core::WideIntFitsInt64(w))
						arena.EnsureInt64Slot(out.slot)[row] = static_cast<int64_t>(w);
					else
						arena.SetWide128(out.slot, row, w);
				}
				break;
			}
			int64_t v = 0;
			switch (spec.kind)
			{
				case PgCodecKind::kUInt32Oid:
					v = static_cast<int64_t>(static_cast<uint32_t>(DatumGetObjectId(datum)));
					break;
				case PgCodecKind::kTime:       v = static_cast<int64_t>(DatumGetTimeADT(datum)); break;
				case PgCodecKind::kTimestamp:  v = static_cast<int64_t>(DatumGetTimestamp(datum)); break;
				case PgCodecKind::kTimestamptz: v = static_cast<int64_t>(DatumGetTimestampTz(datum)); break;
				case PgCodecKind::kByValPassThrough:
					if (spec.byval_len == 4)
						v = (spec.physical_type == static_cast<uint8_t>(PhysicalType::UINT32))
							? static_cast<int64_t>(DatumGetUInt32(datum))
							: static_cast<int64_t>(DatumGetInt32(datum));
					else
						v = DatumGetInt64(datum);
					break;
				default:
					v = DatumGetInt64(datum);
					break;
			}
			arena.EnsureInt64Slot(out.slot)[row] = v;
			break;
		}
		case BatchVectorBank::DOUBLE:
		{
			const double d = (spec.kind == PgCodecKind::kFloat4)
				? static_cast<double>(DatumGetFloat4(datum))
				: DatumGetFloat8(datum);
			arena.EnsureDoubleSlot(out.slot)[row] = d;
			break;
		}
		case BatchVectorBank::STRING:
		{
			const char *ptr = nullptr;
			uint32_t len = 0;
			struct varlena *detoast = nullptr;
			DecodeStringPayload(spec, datum, ptr, len, detoast);
			arena.EnsureStringSlot(out.slot)[row] = arena.StoreStringBytes(ptr, len);
			if (detoast != nullptr)
				pfree(detoast);
			break;
		}
	}
}

void
PgEdgeCodec::DecodeDatumToEvalConst(const PgColumnCodecSpec &spec,
									Datum datum,
									bool is_null,
									EvalBatchArena &arena,
									const StepOperand &out)
{
	if (is_null)
	{
		switch (out.bank)
		{
			case BatchVectorBank::INT32: arena.SetInt32Constant(out.slot, 0, true); break;
			case BatchVectorBank::INT64: arena.SetInt64Constant(out.slot, 0, true); break;
			case BatchVectorBank::DOUBLE: arena.SetDoubleConstant(out.slot, 0.0, true); break;
			case BatchVectorBank::STRING: arena.SetStringConstant(out.slot, "", 0, true); break;
		}
		return;
	}

	switch (out.bank)
	{
		case BatchVectorBank::INT32:
		{
			int32_t v = 0;
			if (spec.kind == PgCodecKind::kBool) v = DatumGetBool(datum) ? 1 : 0;
			else if (spec.kind == PgCodecKind::kChar1) v = static_cast<int32_t>(static_cast<uint8_t>(DatumGetChar(datum)));
			else if (spec.kind == PgCodecKind::kBpchar)
			{
				const char *ptr = nullptr;
				uint32_t len = 0;
				struct varlena *detoast = nullptr;
				DecodeStringPayload(spec, datum, ptr, len, detoast);
				v = (len > 0)
					? static_cast<int32_t>(static_cast<uint8_t>(ptr[0]))
					: static_cast<int32_t>(' ');
				if (detoast != nullptr)
					pfree(detoast);
			}
			else if (spec.kind == PgCodecKind::kInt2) v = static_cast<int32_t>(DatumGetInt16(datum));
			else if (spec.kind == PgCodecKind::kDate) v = static_cast<int32_t>(DatumGetDateADT(datum));
			else if (spec.kind == PgCodecKind::kByValPassThrough)
				v = (spec.byval_len == 1) ? static_cast<int32_t>(static_cast<int8_t>(DatumGetUInt8(datum)))
					: (spec.byval_len == 2 ? static_cast<int32_t>(DatumGetInt16(datum))
										   : DatumGetInt32(datum));
			else v = DatumGetInt32(datum);
			arena.SetInt32Constant(out.slot, v, false);
			break;
		}
		case BatchVectorBank::INT64:
		{
			if (spec.kind == PgCodecKind::kNumericScaled)
			{
				const int8_t target_scale = out.type.scale >= 0 ? out.type.scale : spec.scale;
				struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(datum));
				struct varlena *packed_vl = VARATT_IS_EXTENDED(raw_vl) ? PG_DETOAST_DATUM_PACKED(datum) : raw_vl;
				struct PackedGuard {
					struct varlena *raw;
					struct varlena *packed;
					~PackedGuard() { if (packed != nullptr && packed != raw) pfree(packed); }
				} guard{raw_vl, packed_vl};
				Datum unpacked = PointerGetDatum(packed_vl);

				int64_t s64 = 0;
				if (pg_yaap::TryFastNumericToScaledInt64(unpacked, target_scale, &s64))
				{
					arena.SetInt64Constant(out.slot, s64, false);
				}
				else
				{
					NumericWideInt w{};
					bool ok = pg_yaap::TryFastNumericToScaledWideInt(unpacked, target_scale, &w);
					if (!ok && !pg_yaap::VolVecNumericIsSpecial(packed_vl))
					{
						Datum rounded = DirectFunctionCall2(numeric_round, unpacked, Int32GetDatum(target_scale));
						struct varlena *r_raw = reinterpret_cast<struct varlena *>(DatumGetPointer(rounded));
						struct varlena *r_packed = VARATT_IS_EXTENDED(r_raw) ? PG_DETOAST_DATUM_PACKED(rounded) : r_raw;
						ok = pg_yaap::TryFastNumericToScaledWideInt(PointerGetDatum(r_packed), target_scale, &w);
						if (r_packed != nullptr && r_packed != r_raw)
							pfree(r_packed);
						if (r_raw != nullptr)
							pfree(r_raw);
					}
					if (!ok)
						throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
											"numeric return value exceeds 128-bit precision");
					if (yaap::core::WideIntFitsInt64(w))
						arena.SetInt64Constant(out.slot, static_cast<int64_t>(w), false);
					else
						arena.SetWide128Constant(out.slot, w, false);
				}
				break;
			}
			int64_t v = 0;
			switch (spec.kind)
			{
				case PgCodecKind::kUInt32Oid:
					v = static_cast<int64_t>(static_cast<uint32_t>(DatumGetObjectId(datum)));
					break;
				case PgCodecKind::kTime:       v = static_cast<int64_t>(DatumGetTimeADT(datum)); break;
				case PgCodecKind::kTimestamp:  v = static_cast<int64_t>(DatumGetTimestamp(datum)); break;
				case PgCodecKind::kTimestamptz: v = static_cast<int64_t>(DatumGetTimestampTz(datum)); break;
				case PgCodecKind::kByValPassThrough:
					if (spec.byval_len == 4)
						v = (spec.physical_type == static_cast<uint8_t>(PhysicalType::UINT32))
							? static_cast<int64_t>(DatumGetUInt32(datum))
							: static_cast<int64_t>(DatumGetInt32(datum));
					else
						v = DatumGetInt64(datum);
					break;
				default:
					v = DatumGetInt64(datum);
					break;
			}
			arena.SetInt64Constant(out.slot, v, false);
			break;
		}
		case BatchVectorBank::DOUBLE:
		{
			const double d = (spec.kind == PgCodecKind::kFloat4)
				? static_cast<double>(DatumGetFloat4(datum))
				: DatumGetFloat8(datum);
			arena.SetDoubleConstant(out.slot, d, false);
			break;
		}
		case BatchVectorBank::STRING:
		{
			const char *ptr = nullptr;
			uint32_t len = 0;
			struct varlena *detoast = nullptr;
			DecodeStringPayload(spec, datum, ptr, len, detoast);
			arena.SetStringConstant(out.slot, ptr, len, false);
			if (detoast != nullptr)
				pfree(detoast);
			break;
		}
	}
}

}  // namespace yaap::adapter::postgres
