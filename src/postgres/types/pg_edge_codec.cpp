extern "C" {
#include "postgres.h"
#include "catalog/pg_collation_d.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "mb/pg_wchar.h"
#include "nodes/execnodes.h"
#include "nodes/miscnodes.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/fmgroids.h"
#include "utils/fmgrprotos.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/numeric.h"
#include "utils/timestamp.h"
#include "utils/uuid.h"
#include "utils/varlena.h"
#include "varatt.h"
#include "postgres/compat/pg_compat.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "postgres/types/pg_numeric_layout.h"
#include "postgres/types/type_binder.hpp"
#include "types/temporal_compare.hpp"
#include "types/window_range_offset.hpp"
#include "expression/expr_executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>

/* Compile-time verification that PostgreSQL binary representations match
 * pg_codec_spec.hpp and the temporal layout constants in src/core/types/. */
static_assert(yaap::postgres::kPgVarHdrSz == VARHDRSZ,
			  "kPgVarHdrSz must match PostgreSQL VARHDRSZ");
static_assert(UUID_LEN == 16,
			  "PostgreSQL UUID_LEN must match 16-byte fixed UUID width");
static_assert(sizeof(DateADT) == sizeof(int32_t) && std::is_same_v<DateADT, int32>,
			  "DateADT must be 32-bit signed integer");
static_assert(sizeof(TimeADT) == sizeof(int64_t) && std::is_same_v<TimeADT, int64>,
			  "TimeADT must be 64-bit signed integer");
static_assert(sizeof(Timestamp) == sizeof(int64_t) && std::is_same_v<Timestamp, int64>,
			  "Timestamp must be 64-bit signed integer");
static_assert(sizeof(TimestampTz) == sizeof(int64_t) && std::is_same_v<TimestampTz, int64>,
			  "TimestampTz must be 64-bit signed integer");
static_assert(sizeof(Interval) == sizeof(yaap::core::WindowRangeOffset::interval_bytes) &&
			  sizeof(Interval) == 16 &&
			  offsetof(Interval, time) == 0 && sizeof(std::declval<Interval>().time) == 8 &&
			  offsetof(Interval, day) == 8 && sizeof(std::declval<Interval>().day) == 4 &&
			  offsetof(Interval, month) == 12 && sizeof(std::declval<Interval>().month) == 4,
			  "Interval layout must match 16B {int64 time; int32 day; int32 month} in temporal_compare.hpp");
static_assert(DAYS_PER_MONTH == 30 &&
			  USECS_PER_DAY == INT64CONST(86400000000) &&
			  USECS_PER_SEC == INT64CONST(1000000),
			  "PostgreSQL temporal conversion constants must match temporal_compare.hpp");
static_assert(sizeof(TimeTzADT) >= 12 &&
			  offsetof(TimeTzADT, time) == 0 && sizeof(std::declval<TimeTzADT>().time) == 8 &&
			  offsetof(TimeTzADT, zone) == 8 && sizeof(std::declval<TimeTzADT>().zone) == 4,
			  "TimeTzADT layout must match {int64 time; int32 zone} at offsets 0 and 8 in temporal_compare.hpp");

namespace yaap::postgres {

using yaap::core::CanonicalBankType;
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

static inline Datum EncodeNumericAs(const PgColumnCodecSpec &spec, Numeric num_val);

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
		case NUMERICOID:     return (phys == PhysicalType::VAR_BYTES || phys == PhysicalType::STRING)
			? PgCodecKind::kVarlenaPassThrough
			: PgCodecKind::kNumericScaled;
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
	PgColumnCodecSpec spec = pg_yaap::BuildDefaultColumnCodecSpec(type, reg);
	if (spec.host_type_tag == 0)
	{
		const Oid oid = PgEdgeCodec::PgTypeOidForLogicalType(type);
		if (OidIsValid(oid))
			spec.host_type_tag = static_cast<uint32_t>(oid);
	}
	if (type.id == LogicalTypeId::DECIMAL &&
		type.precision > 0 &&
		spec.host_type_mod < kPgVarHdrSz)
	{
		spec.host_type_mod = PgMakeNumericTypmod(type.precision, type.scale);
	}
	else if (type.id == LogicalTypeId::BPCHAR &&
			 type.fixed_byte_len > 0 &&
			 spec.host_type_mod < kPgVarHdrSz)
	{
		spec.host_type_mod = static_cast<int32_t>(type.fixed_byte_len) + kPgVarHdrSz;
	}
	spec.kind = ClassifyPgTypeOidCodec(
		spec.host_type_tag, type.physical_type, spec.fixed_len, spec.byval_len);
	return spec;
}

bool
BuildPgDeformSpec(const PgColumnCodecSpec &codec,
				  uint32_t pg_type_oid,
				  int16_t typlen,
				  PhysicalType storage_phys,
				  bool is_single_byte_char,
				  bool is_decimal,
				  const LogicalType &logical_type,
				  PgDeformSpec &out_spec) noexcept
{
	const PhysicalType bank_phys = CanonicalBankType(storage_phys);
	out_spec = PgDeformSpec{};
	if (codec.kind != PgCodecKind::kNone)
	{
		switch (codec.kind)
		{
			case PgCodecKind::kBool:
				out_spec.kind = PgDeformKind::kBool1;
				return true;
			case PgCodecKind::kChar1:
				out_spec.kind = PgDeformKind::kChar1;
				return true;
			case PgCodecKind::kBpchar:
				out_spec.kind = (bank_phys == PhysicalType::INT8)
					? PgDeformKind::kBpchar1
					: PgDeformKind::kStringRef;
				return true;
			case PgCodecKind::kDate:
				out_spec.kind = PgDeformKind::kDate32;
				return true;
			case PgCodecKind::kInt2:
				out_spec.kind = PgDeformKind::kInt16;
				return true;
			case PgCodecKind::kInt4:
				out_spec.kind = PgDeformKind::kInt32;
				return true;
			case PgCodecKind::kUInt32Oid:
				out_spec.kind = PgDeformKind::kUInt32;
				return true;
			case PgCodecKind::kInt8:
			case PgCodecKind::kTime:
			case PgCodecKind::kTimestamp:
			case PgCodecKind::kTimestamptz:
				out_spec.kind = PgDeformKind::kInt64;
				return true;
			case PgCodecKind::kNumericScaled:
				out_spec.kind = (bank_phys == PhysicalType::INT128)
					? PgDeformKind::kNumeric128
					: PgDeformKind::kNumeric;
				return true;
			case PgCodecKind::kFloat4:
				out_spec.kind = PgDeformKind::kFloat4;
				return true;
			case PgCodecKind::kFloat8:
				out_spec.kind = PgDeformKind::kFloat8;
				return true;
			case PgCodecKind::kName:
				out_spec.kind = PgDeformKind::kName;
				return true;
			case PgCodecKind::kText:
			case PgCodecKind::kVarchar:
			case PgCodecKind::kBytea:
			case PgCodecKind::kVarlenaPassThrough:
				out_spec.kind = PgDeformKind::kVarlenaRaw;
				return true;
			case PgCodecKind::kUuid:
			case PgCodecKind::kFixedPassThrough:
				out_spec.kind = PgDeformKind::kFixedBytes;
				out_spec.fixed_byte_len = codec.fixed_len > 0
					? codec.fixed_len
					: (typlen > 0 ? static_cast<uint16_t>(typlen) : 0);
				return true;
			case PgCodecKind::kByValPassThrough:
				if (bank_phys == PhysicalType::FLOAT32)
					out_spec.kind = PgDeformKind::kFloat4;
				else if (bank_phys == PhysicalType::FLOAT64)
					out_spec.kind = (codec.byval_len == 4) ? PgDeformKind::kFloat4 : PgDeformKind::kFloat8;
				else if (bank_phys == PhysicalType::UINT32)
					out_spec.kind = PgDeformKind::kUInt32;
				else if (bank_phys == PhysicalType::INT128)
					out_spec.kind = PgDeformKind::kNumeric128;
				else if (bank_phys == PhysicalType::INT64 && !is_decimal)
					out_spec.kind = (codec.byval_len == 4) ? PgDeformKind::kUInt32 : PgDeformKind::kInt64;
				else if (bank_phys == PhysicalType::INT8 || codec.byval_len == 1)
					out_spec.kind = PgDeformKind::kChar1;
				else if (bank_phys == PhysicalType::INT16 || codec.byval_len == 2)
					out_spec.kind = PgDeformKind::kInt16;
				else
					out_spec.kind = PgDeformKind::kInt32;
				return true;
			case PgCodecKind::kCString:
			case PgCodecKind::kNone:
				break;
		}
	}

	switch (bank_phys)
	{
		case PhysicalType::INT8:
			if (is_single_byte_char)
			{
				out_spec.kind = (pg_type_oid == BPCHAROID)
					? PgDeformKind::kBpchar1
					: PgDeformKind::kChar1;
				return true;
			}
			out_spec.kind = (pg_type_oid == BOOLOID) ? PgDeformKind::kBool1 : PgDeformKind::kChar1;
			return true;
		case PhysicalType::INT16:
			out_spec.kind = PgDeformKind::kInt16;
			return true;
		case PhysicalType::INT32:
			if (logical_type.id == LogicalTypeId::DATE || pg_type_oid == DATEOID)
				out_spec.kind = PgDeformKind::kDate32;
			else
				out_spec.kind = PgDeformKind::kInt32;
			return true;
		case PhysicalType::UINT32:
			out_spec.kind = PgDeformKind::kUInt32;
			return true;
		case PhysicalType::INT64:
			out_spec.kind = is_decimal ? PgDeformKind::kNumeric : PgDeformKind::kInt64;
			return true;
		case PhysicalType::INT128:
			out_spec.kind = PgDeformKind::kNumeric128;
			return true;
		case PhysicalType::FLOAT32:
			out_spec.kind = PgDeformKind::kFloat4;
			return true;
		case PhysicalType::FLOAT64:
			out_spec.kind = PgDeformKind::kFloat8;
			return true;
		case PhysicalType::STRING:
			if (pg_type_oid == NAMEOID)
				out_spec.kind = PgDeformKind::kName;
			else if (pg_type_oid == UUIDOID)
			{
				out_spec.kind = PgDeformKind::kFixedBytes;
				out_spec.fixed_byte_len = 16;
			}
			else if (pg_type_oid == NUMERICOID)
			{
				out_spec.kind = PgDeformKind::kVarlenaRaw;
			}
			else
			{
				out_spec.kind = PgDeformKind::kStringRef;
			}
			return true;
		default:
			return false;
	}
}

bool
BuildPgDeformSpecFromAttr(uint32_t attr_type_oid,
						  int16_t attr_typlen,
						  bool attr_byval,
						  bool has_attr,
						  PhysicalType source_phys,
						  bool source_is_single_byte_char,
						  bool source_is_decimal,
						  PgDeformSpec &out_spec) noexcept
{
	const PhysicalType bank_phys = CanonicalBankType(source_phys);
	out_spec = PgDeformSpec{};
	if (has_attr)
	{
		switch (attr_type_oid)
		{
			case BOOLOID:
				out_spec.kind = PgDeformKind::kBool1;
				return true;
			case CHAROID:
				out_spec.kind = PgDeformKind::kChar1;
				return true;
			case BPCHAROID:
				out_spec.kind = (bank_phys == PhysicalType::INT8 && source_is_single_byte_char)
					? PgDeformKind::kBpchar1
					: PgDeformKind::kStringRef;
				return true;
			case DATEOID:
				out_spec.kind = PgDeformKind::kDate32;
				return true;
			case INT2OID:
				out_spec.kind = PgDeformKind::kInt16;
				return true;
			case INT4OID:
				out_spec.kind = PgDeformKind::kInt32;
				return true;
			case INT8OID:
			case TIMEOID:
			case TIMESTAMPOID:
			case TIMESTAMPTZOID:
				out_spec.kind = PgDeformKind::kInt64;
				return true;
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
				out_spec.kind = PgDeformKind::kUInt32;
				return true;
			case NUMERICOID:
				out_spec.kind = (bank_phys == PhysicalType::STRING)
					? PgDeformKind::kVarlenaRaw
					: ((bank_phys == PhysicalType::INT128)
						? PgDeformKind::kNumeric128
						: PgDeformKind::kNumeric);
				return true;
			case FLOAT4OID:
				out_spec.kind = PgDeformKind::kFloat4;
				return true;
			case FLOAT8OID:
				out_spec.kind = PgDeformKind::kFloat8;
				return true;
			case NAMEOID:
				out_spec.kind = PgDeformKind::kName;
				return true;
			case UUIDOID:
				out_spec.kind = PgDeformKind::kFixedBytes;
				out_spec.fixed_byte_len = 16;
				return true;
			case TEXTOID:
			case VARCHAROID:
			case BYTEAOID:
				out_spec.kind = PgDeformKind::kVarlenaRaw;
				return true;
			default:
				break;
		}
	}

	switch (bank_phys)
	{
		case PhysicalType::INT8:
			if (source_is_single_byte_char)
			{
				out_spec.kind = (has_attr && !attr_byval)
					? PgDeformKind::kBpchar1
					: PgDeformKind::kChar1;
				return true;
			}
			out_spec.kind = (has_attr && attr_byval && attr_typlen == 1)
				? PgDeformKind::kChar1
				: PgDeformKind::kBool1;
			return true;
		case PhysicalType::INT16:
			out_spec.kind = PgDeformKind::kInt16;
			return true;
		case PhysicalType::INT32:
			out_spec.kind = PgDeformKind::kInt32;
			return true;
		case PhysicalType::UINT32:
			out_spec.kind = PgDeformKind::kUInt32;
			return true;
		case PhysicalType::INT64:
			if (source_is_decimal)
			{
				out_spec.kind = PgDeformKind::kNumeric;
				return true;
			}
			out_spec.kind = (has_attr && attr_byval && attr_typlen == 4)
				? PgDeformKind::kUInt32
				: PgDeformKind::kInt64;
			return true;
		case PhysicalType::INT128:
			out_spec.kind = PgDeformKind::kNumeric128;
			return true;
		case PhysicalType::FLOAT32:
			out_spec.kind = PgDeformKind::kFloat4;
			return true;
		case PhysicalType::FLOAT64:
			out_spec.kind = (has_attr && attr_typlen == 4)
				? PgDeformKind::kFloat4
				: PgDeformKind::kFloat8;
			return true;
		case PhysicalType::STRING:
			if (has_attr && !attr_byval && attr_typlen > 0)
			{
				out_spec.kind = PgDeformKind::kFixedBytes;
				out_spec.fixed_byte_len = static_cast<uint16_t>(attr_typlen);
			}
			else
			{
				out_spec.kind = PgDeformKind::kVarlenaRaw;
			}
			return true;
		default:
			return false;
	}
}

Oid
PgEdgeCodec::PgTypeOidForLogicalType(const LogicalType &type) noexcept
{
	switch (type.id)
	{
		case LogicalTypeId::BOOLEAN:     return BOOLOID;
		case LogicalTypeId::CHAR1:       return CHAROID;
		case LogicalTypeId::TINYINT:     return INT2OID;
		case LogicalTypeId::SMALLINT:    return INT2OID;
		case LogicalTypeId::INTEGER:     return INT4OID;
		case LogicalTypeId::BIGINT:      return INT8OID;
		case LogicalTypeId::HUGEINT:     return NUMERICOID;
		case LogicalTypeId::UINTEGER:    return OIDOID;
		case LogicalTypeId::REAL:        return FLOAT4OID;
		case LogicalTypeId::DOUBLE:      return FLOAT8OID;
		case LogicalTypeId::DECIMAL:     return NUMERICOID;
		case LogicalTypeId::DATE:        return DATEOID;
		case LogicalTypeId::TIME:        return TIMEOID;
		case LogicalTypeId::TIMETZ:      return TIMETZOID;
		case LogicalTypeId::TIMESTAMP:   return TIMESTAMPOID;
		case LogicalTypeId::TIMESTAMPTZ: return TIMESTAMPTZOID;
		case LogicalTypeId::INTERVAL:    return INTERVALOID;
		case LogicalTypeId::VARCHAR:     return TEXTOID;
		case LogicalTypeId::BPCHAR:      return BPCHAROID;
		case LogicalTypeId::UUID:        return UUIDOID;
		case LogicalTypeId::VARBINARY:   return BYTEAOID;
		case LogicalTypeId::VARNUMERIC:  return NUMERICOID;
		default:                         return InvalidOid;
	}
}

Oid PgEdgeCodec::PgIntervalTypeOid() noexcept { return INTERVALOID; }
Oid PgEdgeCodec::PgByteaTypeOid() noexcept { return BYTEAOID; }
Oid PgEdgeCodec::PgDefaultCollationOid() noexcept { return DEFAULT_COLLATION_OID; }
Oid PgEdgeCodec::PgCCollationOid() noexcept { return C_COLLATION_OID; }

bool
PgEdgeCodec::IsPgSingleByteCharType(Oid type_oid, int32 typmod) noexcept
{
	if (type_oid == CHAROID)
		return true;
	if (type_oid != BPCHAROID || typmod < VARHDRSZ)
		return false;
	return (typmod - VARHDRSZ) == 1 && pg_database_encoding_max_length() == 1;
}

bool PgEdgeCodec::IsPgDateOid(Oid oid) noexcept { return oid == DATEOID; }
bool PgEdgeCodec::IsPgTimestampOid(Oid oid) noexcept { return oid == TIMESTAMPOID; }
bool PgEdgeCodec::IsPgTimestamptzOid(Oid oid) noexcept { return oid == TIMESTAMPTZOID; }
bool PgEdgeCodec::IsPgTimeOid(Oid oid) noexcept { return oid == TIMEOID; }
bool PgEdgeCodec::IsPgBoolOid(Oid oid) noexcept { return oid == BOOLOID; }
bool PgEdgeCodec::IsPgInt2Oid(Oid oid) noexcept { return oid == INT2OID; }
bool PgEdgeCodec::IsPgInt4Oid(Oid oid) noexcept { return oid == INT4OID; }
bool PgEdgeCodec::IsPgInt8Oid(Oid oid) noexcept { return oid == INT8OID; }
bool PgEdgeCodec::IsPgFloat4Oid(Oid oid) noexcept { return oid == FLOAT4OID; }
bool PgEdgeCodec::IsPgFloat8Oid(Oid oid) noexcept { return oid == FLOAT8OID; }
bool PgEdgeCodec::IsPgNumericOid(Oid oid) noexcept { return oid == NUMERICOID; }

bool
PgEdgeCodec::IsPgOidTypeOid(Oid oid) noexcept
{
	switch (oid)
	{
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
			return true;
		default:
			return false;
	}
}

bool PgEdgeCodec::IsPgBpcharOid(Oid oid) noexcept { return oid == BPCHAROID; }
bool PgEdgeCodec::IsPgCharOid(Oid oid) noexcept { return oid == CHAROID; }
bool PgEdgeCodec::IsPgNameOid(Oid oid) noexcept { return oid == NAMEOID; }
bool PgEdgeCodec::IsPgUuidOid(Oid oid) noexcept { return oid == UUIDOID; }

bool
PgEdgeCodec::IsPgVarlenaStringOid(Oid oid) noexcept
{
	return oid == BPCHAROID || oid == TEXTOID || oid == VARCHAROID;
}

int
PgEdgeCodec::CompareTextDefaultCollation(const char *a,
										 uint32_t alen,
										 const char *b,
										 uint32_t blen)
{
	const char *sa = a != nullptr ? a : "";
	const char *sb = b != nullptr ? b : "";
	return InvokePgKernelCall([&]() {
		return varstr_cmp(const_cast<char *>(sa), static_cast<int>(alen),
						  const_cast<char *>(sb), static_cast<int>(blen),
						  DEFAULT_COLLATION_OID);
	});
}

int
PgEdgeCodec::CompareTextCollation(const char *a,
								  uint32_t alen,
								  const char *b,
								  uint32_t blen,
								  Oid collation_oid)
{
	const char *sa = a != nullptr ? a : "";
	const char *sb = b != nullptr ? b : "";
	if (OidIsValid(collation_oid) &&
		collation_oid != C_COLLATION_OID)
	{
		/* PostgreSQL backends are single-threaded and permanently bound to one
		 * database; cache the last resolved collation OID's C-orderability so
		 * O(N log N) sorts and aggregates never probe lc_collate_is_c or push a
		 * second PG_TRY/sigsetjmp frame on every comparison. */
		static Oid cached_oid = InvalidOid;
		static bool cached_is_c = false;
		bool is_c = false;
		if (collation_oid == cached_oid)
		{
			is_c = cached_is_c;
		}
		else
		{
			is_c = InvokePgKernelCall([&]() {
				return pg_yaap_compat_collation_is_c(collation_oid);
			});
			cached_oid = collation_oid;
			cached_is_c = is_c;
		}
		if (!is_c)
		{
			return InvokePgKernelCall([&]() {
				return varstr_cmp(const_cast<char *>(sa), static_cast<int>(alen),
								  const_cast<char *>(sb), static_cast<int>(blen),
								  collation_oid);
			});
		}
	}
	const uint32_t min_len = std::min(alen, blen);
	const int cmp = min_len > 0 ? std::memcmp(sa, sb, min_len) : 0;
	if (cmp != 0)
		return cmp < 0 ? -1 : 1;
	return (alen < blen) ? -1 : (alen > blen ? 1 : 0);
}

bool
PgEdgeCodec::WindowKeyInRangeInterval(Oid key_type_oid,
									  int64_t val,
									  int64_t base,
									  const uint8_t interval_bytes[16],
									  bool sub,
									  bool less)
{
	static_assert(sizeof(Interval) == 16);
	Interval iv{};
	std::memcpy(&iv, interval_bytes, sizeof(Interval));
	const Datum iv_datum = IntervalPGetDatum(&iv);
	const Datum sub_datum = BoolGetDatum(sub);
	const Datum less_datum = BoolGetDatum(less);
	switch (key_type_oid)
	{
		case DATEOID:
			return InvokePgKernelCall([&]() {
				return DatumGetBool(DirectFunctionCall5(
					in_range_date_interval,
					DateADTGetDatum(static_cast<DateADT>(val)),
					DateADTGetDatum(static_cast<DateADT>(base)),
					iv_datum,
					sub_datum,
					less_datum));
			});
		case TIMESTAMPOID:
			return InvokePgKernelCall([&]() {
				return DatumGetBool(DirectFunctionCall5(
					in_range_timestamp_interval,
					TimestampGetDatum(val),
					TimestampGetDatum(base),
					iv_datum,
					sub_datum,
					less_datum));
			});
		case TIMESTAMPTZOID:
			return InvokePgKernelCall([&]() {
				return DatumGetBool(DirectFunctionCall5(
					in_range_timestamptz_interval,
					TimestampTzGetDatum(val),
					TimestampTzGetDatum(base),
					iv_datum,
					sub_datum,
					less_datum));
			});
		case TIMEOID:
			return InvokePgKernelCall([&]() {
				return DatumGetBool(DirectFunctionCall5(
					in_range_time_interval,
					TimeADTGetDatum(val),
					TimeADTGetDatum(base),
					iv_datum,
					sub_datum,
					less_datum));
			});
		default:
			throw CoreEvalError(
				CoreErrorCode::INTERNAL,
				"pg_yaap: unsupported interval RANGE window key type OID " + std::to_string(key_type_oid),
				ERRCODE_FEATURE_NOT_SUPPORTED);
	}
}

bool
PgEdgeCodec::ConvertTextToDatumOid(const char *cstr,
								   Oid target_type,
								   int32 typmod,
								   Datum &out)
{
	if (cstr == nullptr || !OidIsValid(target_type))
		return false;
	Datum converted = 0;
	const bool ok = InvokePgKernelCall([&]() {
		Oid input_func = InvalidOid;
		Oid ioparam = InvalidOid;
		getTypeInputInfo(target_type, &input_func, &ioparam);
		FmgrInfo flinfo;
		fmgr_info(input_func, &flinfo);
		ErrorSaveContext escontext{};
		escontext.type = T_ErrorSaveContext;
		return InputFunctionCallSafe(&flinfo,
									 const_cast<char *>(cstr),
									 ioparam,
									 typmod,
									 reinterpret_cast<Node *>(&escontext),
									 &converted);
	});
	if (ok)
		out = converted;
	return ok;
}

bool
PgEdgeCodec::ConvertTextToDatum(const char *cstr,
								const LogicalType &target_type,
								int32 typmod,
								Datum &out)
{
	return ConvertTextToDatumOid(cstr, PgTypeOidForLogicalType(target_type), typmod, out);
}

bool
PgEdgeCodec::ValueToDatum(const yaap::core::Value &val,
						  Oid target_oid,
						  int32 target_typmod,
						  const TypeRegistry &reg,
						  Datum &out_datum,
						  bool &out_isnull)
{
	(void) reg;
	if (val.IsNull())
	{
		out_isnull = true;
		out_datum = (Datum) 0;
		return true;
	}
	out_isnull = false;

	int32 canonical_typmod = target_typmod;
	Oid canonical_oid = InvokePgKernelCall([&]() {
		return getBaseTypeAndTypmod(target_oid, &canonical_typmod);
	});
	if (!OidIsValid(canonical_oid))
		canonical_oid = target_oid;

	const LogicalType vt = val.type();
	switch (canonical_oid)
	{
		case BOOLOID:
			if (vt.id != LogicalTypeId::BOOLEAN || !val.HasInt64())
				return false;
			out_datum = BoolGetDatum(val.GetInt64() != 0);
			return true;
		case CHAROID:
			if (vt.id != LogicalTypeId::CHAR1 || !val.HasInt64())
				return false;
			out_datum = CharGetDatum(static_cast<char>(val.GetInt64()));
			return true;
		case INT2OID:
		{
			if (!vt.IsIntegral() || !val.HasInt64())
				return false;
			const int64_t iv = val.GetInt64();
			if (iv < PG_INT16_MIN || iv > PG_INT16_MAX)
				return false;
			out_datum = Int16GetDatum(static_cast<int16>(iv));
			return true;
		}
		case INT4OID:
		{
			if (!vt.IsIntegral() || !val.HasInt64())
				return false;
			const int64_t iv = val.GetInt64();
			if (iv < PG_INT32_MIN || iv > PG_INT32_MAX)
				return false;
			out_datum = Int32GetDatum(static_cast<int32>(iv));
			return true;
		}
		case INT8OID:
			if (!vt.IsIntegral() || !val.HasInt64())
				return false;
			out_datum = Int64GetDatum(val.GetInt64());
			return true;
		case OIDOID:
		{
			if ((vt.id != LogicalTypeId::UINTEGER && !vt.IsIntegral()) || !val.HasInt64())
				return false;
			const int64_t iv = val.GetInt64();
			if (iv < 0 || iv > static_cast<int64_t>(UINT32_MAX))
				return false;
			out_datum = ObjectIdGetDatum(static_cast<Oid>(static_cast<uint32_t>(iv)));
			return true;
		}
		case FLOAT4OID:
		{
			if ((vt.id != LogicalTypeId::REAL && vt.id != LogicalTypeId::DOUBLE) || !val.HasFloat64())
				return false;
			const double d = val.GetFloat64();
			if (std::isnan(d))
				return false;
			const float f = static_cast<float>(d);
			if (vt.id == LogicalTypeId::DOUBLE && static_cast<double>(f) != d)
				return false;
			out_datum = Float4GetDatum(f);
			return true;
		}
		case FLOAT8OID:
		{
			if ((vt.id != LogicalTypeId::REAL && vt.id != LogicalTypeId::DOUBLE) || !val.HasFloat64())
				return false;
			const double d = val.GetFloat64();
			if (std::isnan(d))
				return false;
			out_datum = Float8GetDatum(d);
			return true;
		}
		case NUMERICOID:
		{
			if (vt.id == LogicalTypeId::DECIMAL)
			{
				if (val.HasInt128())
				{
					const auto w = val.GetInt128();
					if (yaap::core::IsDecimalSpecial(w))
					{
						if (yaap::core::DecimalClassify(w) == yaap::core::DecimalSpecial::kNaN)
							return false;
						const auto kind = yaap::core::DecimalClassify(w);
						out_datum = InvokePgKernelCall([&]() {
							return NumericGetDatum(MakePgNumericSpecial(kind));
						});
						return true;
					}
					out_datum = EncodeWideDecimalDatum(w, vt.scale);
					return true;
				}
				if (val.HasInt64())
				{
					const int64_t iv = val.GetInt64();
					if (yaap::core::IsDecimalSpecial(iv))
					{
						if (yaap::core::DecimalClassify(iv) == yaap::core::DecimalSpecial::kNaN)
							return false;
						const auto kind = yaap::core::DecimalClassify(iv);
						out_datum = InvokePgKernelCall([&]() {
							return NumericGetDatum(MakePgNumericSpecial(kind));
						});
						return true;
					}
					out_datum = InvokePgKernelCall([&]() {
						return NumericGetDatum(::int64_div_fast_to_numeric(iv, vt.scale));
					});
					return true;
				}
				return false;
			}
			if (vt.id == LogicalTypeId::VARNUMERIC && val.HasRawBytes())
			{
				const std::string &b = val.GetRawBytes();
				out_datum = InvokePgKernelCall([&]() {
					bytea *res = static_cast<bytea *>(palloc(VARHDRSZ + b.size()));
					SET_VARSIZE(res, VARHDRSZ + b.size());
					if (!b.empty())
						std::memcpy(VARDATA(res), b.data(), b.size());
					return PointerGetDatum(res);
				});
				return true;
			}
			if (vt.IsIntegral() && val.HasInt64())
			{
				const int64_t iv = val.GetInt64();
				out_datum = InvokePgKernelCall([&]() {
					return NumericGetDatum(::int64_div_fast_to_numeric(iv, 0));
				});
				return true;
			}
			return false;
		}
		case DATEOID:
			if (vt.id != LogicalTypeId::DATE || !val.HasInt64())
				return false;
			out_datum = DateADTGetDatum(static_cast<DateADT>(val.GetInt64()));
			return true;
		case TIMEOID:
			if (vt.id != LogicalTypeId::TIME || !val.HasInt64())
				return false;
			out_datum = TimeADTGetDatum(static_cast<TimeADT>(val.GetInt64()));
			return true;
		case TIMESTAMPOID:
			if (vt.id != LogicalTypeId::TIMESTAMP || !val.HasInt64())
				return false;
			out_datum = TimestampGetDatum(static_cast<Timestamp>(val.GetInt64()));
			return true;
		case TIMESTAMPTZOID:
			if (vt.id != LogicalTypeId::TIMESTAMPTZ || !val.HasInt64())
				return false;
			out_datum = TimestampTzGetDatum(static_cast<TimestampTz>(val.GetInt64()));
			return true;
		case UUIDOID:
		{
			if (vt.id != LogicalTypeId::UUID || !val.HasRawBytes() || val.GetRawBytes().size() != UUID_LEN)
				return false;
			const std::string &b = val.GetRawBytes();
			out_datum = InvokePgKernelCall([&]() {
				pg_uuid_t *u = static_cast<pg_uuid_t *>(palloc(sizeof(pg_uuid_t)));
				std::memcpy(u->data, b.data(), UUID_LEN);
				return UUIDPGetDatum(u);
			});
			return true;
		}
		case BYTEAOID:
		{
			if (vt.id != LogicalTypeId::VARBINARY || !val.HasRawBytes())
				return false;
			const std::string &b = val.GetRawBytes();
			out_datum = InvokePgKernelCall([&]() {
				bytea *res = static_cast<bytea *>(palloc(VARHDRSZ + b.size()));
				SET_VARSIZE(res, VARHDRSZ + b.size());
				if (!b.empty())
					std::memcpy(VARDATA(res), b.data(), b.size());
				return PointerGetDatum(res);
			});
			return true;
		}
		case INTERVALOID:
		{
			if (vt.id != LogicalTypeId::INTERVAL || !val.HasRawBytes() || val.GetRawBytes().size() != 16)
				return false;
			const std::string &b = val.GetRawBytes();
			out_datum = InvokePgKernelCall([&]() {
				char *buf = static_cast<char *>(palloc0(sizeof(Interval)));
				std::memcpy(buf, b.data(), 16);
				return PointerGetDatum(buf);
			});
			return true;
		}
		case TIMETZOID:
		{
			if (vt.id != LogicalTypeId::TIMETZ || !val.HasRawBytes() || val.GetRawBytes().size() != 12)
				return false;
			const std::string &b = val.GetRawBytes();
			out_datum = InvokePgKernelCall([&]() {
				char *buf = static_cast<char *>(palloc0(std::max<size_t>(sizeof(TimeTzADT), 12)));
				std::memcpy(buf, b.data(), 12);
				return PointerGetDatum(buf);
			});
			return true;
		}
		case TEXTOID:
		case VARCHAROID:
		case BPCHAROID:
		{
			if (vt.id != LogicalTypeId::VARCHAR && vt.id != LogicalTypeId::BPCHAR)
				return false;
			char ch_buf = 0;
			const char *ptr = nullptr;
			size_t len = 0;
			if (val.HasRawBytes())
			{
				ptr = val.GetRawBytes().data();
				len = val.GetRawBytes().size();
			}
			else if (vt.IsSingleByteChar() && val.HasInt64())
			{
				ch_buf = static_cast<char>(static_cast<uint8_t>(val.GetInt64()));
				ptr = &ch_buf;
				len = 1;
			}
			else
			{
				ptr = val.Text().data();
				len = val.Text().size();
			}
			if (canonical_oid == BPCHAROID)
			{
				if (len > 0 && std::memchr(ptr, '\0', len) != nullptr)
					return false;
				out_datum = InvokePgKernelCall([&]() {
					char *cstr = pnstrdup(ptr != nullptr ? ptr : "", len);
					Datum res = DirectFunctionCall3(bpcharin,
													CStringGetDatum(cstr),
													ObjectIdGetDatum(InvalidOid),
													Int32GetDatum(canonical_typmod));
					pfree(cstr);
					return res;
				});
				return true;
			}
			out_datum = InvokePgKernelCall([&]() {
				text *t = cstring_to_text_with_len(ptr != nullptr ? ptr : "", static_cast<int>(len));
				return PointerGetDatum(t);
			});
			return true;
		}
		default:
			return false;
	}
}

bool
PgEdgeCodec::ExtractConstantStringBytes(const char *cstr,
										bool is_null,
										Oid type_oid,
										int32 typmod,
										std::vector<char> &out_bytes)
{
	out_bytes.clear();
	if (cstr == nullptr || is_null)
		return false;
	Datum datum = 0;
	if (!ConvertTextToDatumOid(cstr, type_oid, typmod, datum))
		return false;
	if (type_oid == BPCHAROID || type_oid == TEXTOID || type_oid == VARCHAROID)
	{
		auto *raw = reinterpret_cast<text *>(DatumGetPointer(datum));
		ScopedPallocPtr<text> raw_guard(raw);
		ScopedPallocPtr<text> txt(
			InvokePgKernelCall([&]() { return DatumGetTextPP(datum); }),
			raw);
		const char *ptr = VARDATA_ANY(txt.get());
		const size_t len = VARSIZE_ANY_EXHDR(txt.get());
		out_bytes.assign(ptr, ptr + len);
		return true;
	}
	if (type_oid == NAMEOID)
	{
		ScopedPallocPtr<NameData> nm(DatumGetName(datum));
		const char *ptr = NameStr(*nm.get());
		const size_t len = strnlen(ptr, NAMEDATALEN);
		out_bytes.assign(ptr, ptr + len);
		return true;
	}
	const size_t len = std::strlen(cstr);
	out_bytes.assign(cstr, cstr + len);
	return true;
}

LogicalType
PgEdgeCodec::TryBindLogicalTypeFallback(Oid type_oid,
										int32 typmod,
										PhysicalType storage_phys,
										bool is_single_byte_char,
										bool is_decimal) noexcept
{
	switch (CanonicalBankType(storage_phys))
	{
		case PhysicalType::INT8:
			if (is_single_byte_char)
				return (type_oid == CHAROID)
					? LogicalType::SingleByteChar()
					: LogicalType::Bpchar(1, 0, LogicalType::kFullCaps, true);
			return (type_oid == CHAROID) ? LogicalType::SingleByteChar() : LogicalType::Boolean();
		case PhysicalType::INT16:
			return LogicalType::Smallint();
		case PhysicalType::INT32:
			return (type_oid == DATEOID) ? LogicalType::Date() : LogicalType::Integer();
		case PhysicalType::UINT32:
			return LogicalType::UInteger();
		case PhysicalType::INT64:
			if (is_decimal)
				return LogicalType::Decimal(18, static_cast<int8_t>(PgGetNumericScaleFromTypmod(typmod)));
			if (type_oid == TIMESTAMPOID) return LogicalType::Timestamp();
			if (type_oid == TIMESTAMPTZOID) return LogicalType::Timestamptz();
			if (type_oid == TIMEOID) return LogicalType::Time();
			return LogicalType::Bigint();
		case PhysicalType::INT128:
			if (is_decimal)
				return LogicalType::Decimal(38, static_cast<int8_t>(PgGetNumericScaleFromTypmod(typmod)));
			return LogicalType::Hugeint();
		case PhysicalType::FLOAT32:
			return LogicalType::Real();
		case PhysicalType::FLOAT64:
			return LogicalType::Double();
		case PhysicalType::STRING:
			if (type_oid == NUMERICOID)
				return LogicalType::VarNumeric();
			if (type_oid == BPCHAROID)
				return LogicalType::Bpchar(typmod >= VARHDRSZ ? static_cast<uint16_t>(typmod - VARHDRSZ) : 0);
			if (type_oid == UUIDOID)
				return LogicalType::Uuid();
			if (type_oid == BYTEAOID)
				return LogicalType::Varbinary();
			return LogicalType::Varchar();
		case PhysicalType::FIXED_BYTES:
			if (type_oid == INTERVALOID)
				return LogicalType::Interval(yaap::core::kCapPassThroughSafe);
			if (type_oid == TIMETZOID)
				return LogicalType::Timetz(yaap::core::kCapPassThroughSafe | yaap::core::kCapByteHashEq);
			if (type_oid == UUIDOID)
				return LogicalType::Uuid();
			return LogicalType::Invalid();
		default:
			return LogicalType::Invalid();
	}
}

PhysicalType
PgEdgeCodec::ClassifyPgOidStorageType(Oid type_oid,
									  int32 typmod,
									  bool &out_is_single_byte_char,
									  bool &out_is_decimal,
									  bool &out_supported) noexcept
{
	out_is_single_byte_char = false;
	out_is_decimal = false;
	out_supported = true;
	switch (type_oid)
	{
		case BOOLOID:
			return PhysicalType::INT8;
		case CHAROID:
			out_is_single_byte_char = true;
			return PhysicalType::INT8;
		case INT2OID:
			return PhysicalType::INT16;
		case INT4OID:
		case DATEOID:
			return PhysicalType::INT32;
		case OIDOID:
			return PhysicalType::UINT32;
		case INT8OID:
		case TIMEOID:
		case TIMESTAMPOID:
		case TIMESTAMPTZOID:
			return PhysicalType::INT64;
		case FLOAT4OID:
			return PhysicalType::FLOAT32;
		case FLOAT8OID:
			return PhysicalType::FLOAT64;
		case NUMERICOID:
		{
			out_is_decimal = true;
			uint8_t prec = 0;
			int8_t scale = 0;
			if (PgDecodeNumericTypmod(typmod, prec, scale) && prec > 18)
				return PhysicalType::INT128;
			return PhysicalType::INT64;
		}
		case BPCHAROID:
			if (IsPgSingleByteCharType(type_oid, typmod))
			{
				out_is_single_byte_char = true;
				return PhysicalType::INT8;
			}
			return PhysicalType::STRING;
		case NAMEOID:
		case TEXTOID:
		case VARCHAROID:
			return PhysicalType::STRING;
		case INTERVALOID:
		case TIMETZOID:
			return PhysicalType::FIXED_BYTES;
		default:
			out_supported = false;
			return PhysicalType::INT32;
	}
}

Datum
PgEdgeCodec::EncodeUInt8SlotDatum(const PgColumnCodecSpec &spec, uint8_t val)
{
	switch (spec.kind)
	{
		case PgCodecKind::kBool:  return BoolGetDatum(val != 0);
		case PgCodecKind::kChar1: return CharGetDatum(static_cast<char>(val));
		case PgCodecKind::kBpchar:
		{
			return InvokePgKernelCall([&]() {
				BpChar *bp = static_cast<BpChar *>(palloc(VARHDRSZ + 1));
				SET_VARSIZE(bp, VARHDRSZ + 1);
				VARDATA(bp)[0] = static_cast<char>(val);
				return PointerGetDatum(bp);
			});
		}
		case PgCodecKind::kByValPassThrough:
			if (spec.byval_len == 1)
				return UInt8GetDatum(val);
			return EncodeInt32SlotDatum(spec, static_cast<int32_t>(val));
		default:
			return EncodeInt32SlotDatum(spec, static_cast<int32_t>(val));
	}
}

Datum
PgEdgeCodec::EncodeInt16SlotDatum(const PgColumnCodecSpec &spec, int16_t val)
{
	if (spec.kind == PgCodecKind::kInt2)
		return Int16GetDatum(val);
	if (spec.kind == PgCodecKind::kByValPassThrough && spec.byval_len == 2)
		return Int16GetDatum(val);
	return EncodeInt32SlotDatum(spec, static_cast<int32_t>(val));
}

Datum
PgEdgeCodec::EncodeUInt32SlotDatum(const PgColumnCodecSpec &spec, uint32_t val)
{
	if (spec.kind == PgCodecKind::kUInt32Oid)
		return ObjectIdGetDatum(static_cast<Oid>(val));
	if (spec.kind == PgCodecKind::kByValPassThrough && spec.byval_len == 4 &&
		spec.physical_type == static_cast<uint8_t>(PhysicalType::UINT32))
		return UInt32GetDatum(val);
	if (spec.kind == PgCodecKind::kInt8)
		return Int64GetDatum(static_cast<int64_t>(val));
	return ObjectIdGetDatum(static_cast<Oid>(val));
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
			return InvokePgKernelCall([&]() {
				BpChar *bp = static_cast<BpChar *>(palloc(VARHDRSZ + 1));
				SET_VARSIZE(bp, VARHDRSZ + 1);
				VARDATA(bp)[0] = static_cast<char>(val);
				return PointerGetDatum(bp);
			});
		}
		case PgCodecKind::kInt2:     return Int16GetDatum(static_cast<int16>(val));
		case PgCodecKind::kDate:     return DateADTGetDatum(static_cast<DateADT>(val));
		case PgCodecKind::kUInt32Oid: return ObjectIdGetDatum(static_cast<Oid>(static_cast<uint32_t>(val)));
		case PgCodecKind::kInt8:     return Int64GetDatum(static_cast<int64>(val));
		case PgCodecKind::kFloat4:   return Float4GetDatum(static_cast<float>(val));
		case PgCodecKind::kFloat8:   return Float8GetDatum(static_cast<double>(val));
		case PgCodecKind::kNumericScaled:
			return EncodeNumericAs(spec, InvokePgKernelCall([&]() {
				return ::int64_div_fast_to_numeric(val, 0);
			}));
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
			if (yaap::core::IsDecimalSpecial(val))
			{
				const auto kind = yaap::core::DecimalClassify(val);
				return EncodeNumericAs(spec, InvokePgKernelCall([&]() {
					return MakePgNumericSpecial(kind);
				}));
			}
			return InvokePgKernelCall([&]() {
				return NumericGetDatum(::int64_div_fast_to_numeric(val, spec.scale));
			});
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
		case PgCodecKind::kVarlenaPassThrough:
		case PgCodecKind::kText:
		case PgCodecKind::kVarchar:
		case PgCodecKind::kBytea:
		case PgCodecKind::kName:
		case PgCodecKind::kUuid:
		case PgCodecKind::kCString:
		case PgCodecKind::kFixedPassThrough:
			throw CoreEvalError(
				CoreErrorCode::INTERNAL,
				"pg_yaap: cannot encode INT64 slot as pointer codec " +
					std::to_string(static_cast<unsigned>(spec.kind)) +
					" for PG oid " + std::to_string(spec.host_type_tag));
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
	const Numeric num_val = yaap::core::IsDecimalSpecial(val)
		? InvokePgKernelCall([&]() { return MakePgNumericSpecial(yaap::core::DecimalClassify(val)); })
		: InvokePgKernelCall([&]() { return ::int64_div_fast_to_numeric(val, scale); });
	return EncodeNumericAs(spec, num_val);
}

/* A NUMERIC datum on its way out: as NUMERIC, or cast the way a DECIMAL value
 * of this slot would be (a NaN or an infinity raises for the integer types and
 * is NaN / infinite for the float types, as in PostgreSQL). */
static inline Datum
EncodeNumericAs(const PgColumnCodecSpec &spec, Numeric num_val)
{
	switch (spec.kind)
	{
		case PgCodecKind::kFloat8:
			return InvokePgKernelCall([&]() {
				return DirectFunctionCall1(numeric_float8, NumericGetDatum(num_val));
			});
		case PgCodecKind::kFloat4:
			return InvokePgKernelCall([&]() {
				return DirectFunctionCall1(numeric_float4, NumericGetDatum(num_val));
			});
		case PgCodecKind::kInt8:
			return InvokePgKernelCall([&]() {
				return DirectFunctionCall1(numeric_int8, NumericGetDatum(num_val));
			});
		case PgCodecKind::kInt4:
			return InvokePgKernelCall([&]() {
				return DirectFunctionCall1(numeric_int4, NumericGetDatum(num_val));
			});
		case PgCodecKind::kInt2:
			return InvokePgKernelCall([&]() {
				return DirectFunctionCall1(numeric_int2, NumericGetDatum(num_val));
			});
		default:
			return NumericGetDatum(num_val);
	}
}

Datum
PgEdgeCodec::EncodeWide128SlotDatum(const PgColumnCodecSpec &spec,
									NumericWideInt val,
									int16_t scale_override)
{
	const int scale = (scale_override >= 0) ? scale_override : spec.scale;
	/* NaN / +/-Infinity are PostgreSQL's own; they cast like any numeric. */
	return EncodeNumericAs(spec, InvokePgKernelCall([&]() {
		return WideIntToNumeric(val, scale);
	}));
}

Datum
PgEdgeCodec::EncodeWideDecimalDatum(NumericWideInt val, int scale)
{
	return InvokePgKernelCall([&]() {
		return NumericGetDatum(WideIntToNumeric(val, scale));
	});
}

namespace {

class ScopedTempMemoryContext {
public:
	explicit ScopedTempMemoryContext(const char *name)
	{
		tmp_mcxt_ = InvokePgKernelCall([name]() {
			return AllocSetContextCreateInternal(CurrentMemoryContext, name, ALLOCSET_SMALL_SIZES);
		});
		old_mcxt_ = MemoryContextSwitchTo(tmp_mcxt_);
	}

	~ScopedTempMemoryContext() noexcept
	{
		if (tmp_mcxt_ != nullptr)
		{
			MemoryContext mcxt = tmp_mcxt_;
			MemoryContext prev = old_mcxt_;
			tmp_mcxt_ = nullptr;
			InvokePgCleanupNoThrow([mcxt, prev]() {
				MemoryContextSwitchTo(prev);
				MemoryContextDelete(mcxt);
			});
		}
	}

	ScopedTempMemoryContext(const ScopedTempMemoryContext &) = delete;
	ScopedTempMemoryContext &operator=(const ScopedTempMemoryContext &) = delete;

private:
	MemoryContext tmp_mcxt_ = nullptr;
	MemoryContext old_mcxt_ = nullptr;
};

}  // namespace

Datum
PgEdgeCodec::EncodeTemporalDatum(const char *ptr, uint32_t len, bool is_interval)
{
	if (is_interval)
	{
		if (len != 16 || ptr == nullptr)
			throw CoreEvalError(
				CoreErrorCode::INTERNAL,
				"pg_yaap: expected 16-byte interval payload, got " + std::to_string(len));
		char *buf = InvokePgKernelCall([]() {
			return static_cast<char *>(palloc0(sizeof(Interval)));
		});
		std::memcpy(buf, ptr, 16);
		return PointerGetDatum(buf);
	}
	if (len < 12 || ptr == nullptr)
		throw CoreEvalError(
			CoreErrorCode::INTERNAL,
			"pg_yaap: expected >=12-byte timetz payload, got " + std::to_string(len));
	char *buf = InvokePgKernelCall([]() {
		return static_cast<char *>(palloc0(std::max<size_t>(sizeof(TimeTzADT), 12)));
	});
	std::memcpy(buf, ptr, 12);
	return PointerGetDatum(buf);
}

	Oid
PgEdgeCodec::PgElementOidForArrayOid(Oid array_oid)
{
	if (!OidIsValid(array_oid))
		return InvalidOid;
	return InvokePgKernelCall([&]() { return get_element_type(array_oid); });
}


namespace {

struct TempNumericSlice {
	const char *ptr;
	size_t len;
	bool ok;
};

static inline TempNumericSlice
ExtractTempNumericSlice(Datum num_datum)
{
	struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(num_datum));
	struct varlena *packed = VARATT_IS_EXTENDED(raw_vl)
		? PG_DETOAST_DATUM_PACKED(num_datum)
		: raw_vl;
	return TempNumericSlice{
		VARDATA_ANY(packed),
		static_cast<size_t>(VARSIZE_ANY_EXHDR(packed)),
		true};
}

static inline Datum
MakeTempNumericDatumFromPayload(const char *ptr, uint32_t len, char *inline_buf, size_t inline_cap)
{
	const size_t total = VARHDRSZ + static_cast<size_t>(len);
	char *buf = (total <= inline_cap) ? inline_buf : static_cast<char *>(palloc(total));
	SET_VARSIZE(buf, total);
	if (len > 0 && ptr != nullptr)
		std::memcpy(VARDATA(buf), ptr, len);
	return PointerGetDatum(buf);
}

}  // namespace

void
PgEdgeCodec::AddVarNumericPayloads(const char *lhs_ptr,
								   uint32_t lhs_len,
								   const char *rhs_ptr,
								   uint32_t rhs_len,
								   yaap::core::CoreHostVector<char> &out_varlena_body)
{
	ScopedTempMemoryContext tmp_ctx("yaap_varnum_add");
	const TempNumericSlice slice = InvokePgKernelCall([&]() -> TempNumericSlice {
		alignas(8) char lbuf[256];
		alignas(8) char rbuf[256];
		const Datum ld = MakeTempNumericDatumFromPayload(lhs_ptr, lhs_len, lbuf, sizeof(lbuf));
		const Datum rd = MakeTempNumericDatumFromPayload(rhs_ptr, rhs_len, rbuf, sizeof(rbuf));
		const Datum sum_d = DirectFunctionCall2(numeric_add, ld, rd);
		return ExtractTempNumericSlice(sum_d);
	});
	if (slice.ptr != nullptr && slice.len > 0)
		out_varlena_body.assign(slice.ptr, slice.ptr + slice.len);
	else
		out_varlena_body.clear();
}

void
PgEdgeCodec::DivVarNumericPayloadByCount(const char *sum_ptr,
										 uint32_t sum_len,
										 int64_t count,
										 yaap::core::CoreHostVector<char> &out_varlena_body)
{
	ScopedTempMemoryContext tmp_ctx("yaap_varnum_div");
	const TempNumericSlice slice = InvokePgKernelCall([&]() -> TempNumericSlice {
		alignas(8) char sbuf[256];
		const Datum sd = MakeTempNumericDatumFromPayload(sum_ptr, sum_len, sbuf, sizeof(sbuf));
		if (PgNumericIsSpecial(DatumGetPointer(sd)))
			return TempNumericSlice{sum_ptr, static_cast<size_t>(sum_len), true};
		const Datum cd = DirectFunctionCall1(int8_numeric, Int64GetDatum(count));
		const Datum avg_d = DirectFunctionCall2(numeric_div, sd, cd);
		return ExtractTempNumericSlice(avg_d);
	});
	if (slice.ptr != nullptr && slice.len > 0)
		out_varlena_body.assign(slice.ptr, slice.ptr + slice.len);
	else
		out_varlena_body.clear();
}

bool
PgEdgeCodec::EvalVarNumericStatAgg(VarNumericAggOp op,
								   PhysicalType input_phys,
								   int16_t input_scale,
								   uint8_t input_flags,
								   const void *const *ptrs,
								   const uint32_t *lens,
								   size_t count,
								   yaap::core::CoreHostVector<char> &out_varlena_body)
{
	out_varlena_body.clear();
	if (count == 0)
		return false;

	const PhysicalType bank = CanonicalBankType(input_phys);
	const bool is_dec_fixed = ((input_flags & 0x4u) != 0);
	PgColumnCodecSpec dec_spec{};
	dec_spec.host_type_tag = NUMERICOID;
	dec_spec.kind = PgCodecKind::kNumericScaled;
	dec_spec.scale = static_cast<int8_t>(input_scale);

	ScopedTempMemoryContext tmp_ctx("yaap_varnum_stat");
	const TempNumericSlice slice = InvokePgKernelCall([&]() -> TempNumericSlice {
		auto elem_to_numeric = [&](size_t idx, char *sbuf, size_t scap) -> Datum {
			const void *p = ptrs[idx];
			const uint32_t len = lens[idx];
			switch (bank)
			{
				case PhysicalType::STRING:
					return MakeTempNumericDatumFromPayload(
						static_cast<const char *>(p), len, sbuf, scap);
				case PhysicalType::INT16:
				{
					int16_t v = 0;
					std::memcpy(&v, p, sizeof(v));
					return DirectFunctionCall1(int8_numeric, Int64GetDatum(v));
				}
				case PhysicalType::INT32:
				{
					int32_t v = 0;
					std::memcpy(&v, p, sizeof(v));
					return DirectFunctionCall1(int8_numeric, Int64GetDatum(v));
				}
				case PhysicalType::UINT32:
				{
					uint32_t v = 0;
					std::memcpy(&v, p, sizeof(v));
					return DirectFunctionCall1(int8_numeric, Int64GetDatum(static_cast<int64_t>(v)));
				}
				case PhysicalType::INT64:
				{
					int64_t v = 0;
					std::memcpy(&v, p, sizeof(v));
					if (is_dec_fixed)
						return EncodeScaledInt64SlotDatum(dec_spec, v, input_scale);
					return DirectFunctionCall1(int8_numeric, Int64GetDatum(v));
				}
				case PhysicalType::INT128:
				{
					NumericWideInt v = 0;
					std::memcpy(&v, p, sizeof(v));
					return EncodeWideDecimalDatum(v, input_scale);
				}
				default:
					return DirectFunctionCall1(int8_numeric, Int64GetDatum(0));
			}
		};

		if (op == VarNumericAggOp::kSum || op == VarNumericAggOp::kAvg)
		{
			alignas(8) char sbuf[256];
			Datum sum_d = elem_to_numeric(0, sbuf, sizeof(sbuf));
			if (DatumGetPointer(sum_d) == static_cast<const void *>(sbuf))
			{
				const size_t sz = VARSIZE(sbuf);
				void *copy = palloc(sz);
				std::memcpy(copy, sbuf, sz);
				sum_d = PointerGetDatum(copy);
			}
			for (size_t i = 1; i < count; ++i)
			{
				alignas(8) char ibuf[256];
				const Datum item_d = elem_to_numeric(i, ibuf, sizeof(ibuf));
				sum_d = DirectFunctionCall2(numeric_add, sum_d, item_d);
			}
			if (op == VarNumericAggOp::kAvg && !PgNumericIsSpecial(DatumGetPointer(sum_d)))
			{
				const Datum cd = DirectFunctionCall1(int8_numeric, Int64GetDatum(static_cast<int64_t>(count)));
				sum_d = DirectFunctionCall2(numeric_div, sum_d, cd);
			}
			return ExtractTempNumericSlice(sum_d);
		}

		WindowAggState dummy_win{};
		NodeSetTag(&dummy_win, T_WindowAggState);
		dummy_win.curaggcontext = CurrentMemoryContext;

		FmgrInfo trans_flinfo{};
		fmgr_info(F_NUMERIC_ACCUM, &trans_flinfo);
		LOCAL_FCINFO(trans_fcinfo, 2);
		InitFunctionCallInfoData(
			*trans_fcinfo, &trans_flinfo, 2, InvalidOid, reinterpret_cast<Node *>(&dummy_win), nullptr);

		Datum state_d = static_cast<Datum>(0);
		bool state_null = true;
		for (size_t i = 0; i < count; ++i)
		{
			alignas(8) char ibuf[256];
			trans_fcinfo->args[0].value = state_d;
			trans_fcinfo->args[0].isnull = state_null;
			trans_fcinfo->args[1].value = elem_to_numeric(i, ibuf, sizeof(ibuf));
			trans_fcinfo->args[1].isnull = false;
			trans_fcinfo->isnull = false;
			state_d = FunctionCallInvoke(trans_fcinfo);
			state_null = trans_fcinfo->isnull;
		}
		if (state_null)
			return TempNumericSlice{nullptr, 0, false};

		Oid fin_oid = F_NUMERIC_STDDEV_SAMP;
		switch (op)
		{
			case VarNumericAggOp::kStddevSamp: fin_oid = F_NUMERIC_STDDEV_SAMP; break;
			case VarNumericAggOp::kStddevPop:  fin_oid = F_NUMERIC_STDDEV_POP; break;
			case VarNumericAggOp::kVarSamp:    fin_oid = F_NUMERIC_VAR_SAMP; break;
			case VarNumericAggOp::kVarPop:     fin_oid = F_NUMERIC_VAR_POP; break;
			default: break;
		}
		FmgrInfo fin_flinfo{};
		fmgr_info(fin_oid, &fin_flinfo);
		LOCAL_FCINFO(fin_fcinfo, 1);
		InitFunctionCallInfoData(
			*fin_fcinfo, &fin_flinfo, 1, InvalidOid, reinterpret_cast<Node *>(&dummy_win), nullptr);
		fin_fcinfo->args[0].value = state_d;
		fin_fcinfo->args[0].isnull = false;
		fin_fcinfo->isnull = false;
		const Datum fin_d = FunctionCallInvoke(fin_fcinfo);
		if (fin_fcinfo->isnull)
			return TempNumericSlice{nullptr, 0, false};
		return ExtractTempNumericSlice(fin_d);
	});
	if (!slice.ok)
		return false;
	if (slice.ptr != nullptr && slice.len > 0)
		out_varlena_body.assign(slice.ptr, slice.ptr + slice.len);
	return true;
}

void
PgEdgeCodec::LerpIntervalBytes(const char lo[16], const char hi[16], double prop, char out[16])
{
	Interval lo_iv{};
	Interval hi_iv{};
	std::memcpy(&lo_iv, lo, 16);
	std::memcpy(&hi_iv, hi, 16);

	ScopedTempMemoryContext tmp_ctx("yaap_iv_lerp");
	InvokePgKernelCall([&]() {
		const Datum diff_result = DirectFunctionCall2(interval_mi,
													  IntervalPGetDatum(&hi_iv),
													  IntervalPGetDatum(&lo_iv));
		const Datum mul_result = DirectFunctionCall2(interval_mul,
													 diff_result,
													 Float8GetDatum(prop));
		const Datum sum_result = DirectFunctionCall2(interval_pl,
													 mul_result,
													 IntervalPGetDatum(&lo_iv));
		const Interval *res = DatumGetIntervalP(sum_result);
		std::memcpy(out, res, 16);
	});
}

bool
PgEdgeCodec::BuildArray1DBytes(Oid elem_oid,
							   int32_t elem_typmod,
							   PhysicalType elem_phys,
							   int16_t elem_scale,
							   uint8_t elem_flags,
							   const void *const *elem_ptrs,
							   const uint32_t *elem_lens,
							   const uint8_t *elem_nulls,
							   size_t n_elems,
							   yaap::core::CoreHostVector<char> &out_varlena_body)
{
	if (!OidIsValid(elem_oid))
		return false;

	int16 typlen = 0;
	bool typbyval = false;
	char typalign = 0;
	InvokePgKernelCall([&]() {
		get_typlenbyvalalign(elem_oid, &typlen, &typbyval, &typalign);
	});

	PgColumnCodecSpec spec{};
	spec.host_type_tag = elem_oid;
	spec.host_type_mod = elem_typmod;
	spec.physical_type = static_cast<uint8_t>(elem_phys);
	spec.scale = elem_scale;
	spec.fixed_len = (typlen > 0) ? static_cast<uint16_t>(typlen) : 0;
	spec.byval_len = (typbyval && typlen > 0)
		? static_cast<uint8_t>(typlen)
		: static_cast<uint8_t>(yaap::core::PhysicalTypeByteWidth(elem_phys));
	spec.kind = ClassifyPgTypeOidCodec(elem_oid, elem_phys, spec.fixed_len, spec.byval_len);
	const PhysicalType bank_phys = CanonicalBankType(elem_phys);
	const bool is_decimal_flag = ((elem_flags & (1u << 2)) != 0) || (elem_oid == NUMERICOID);

	ScopedTempMemoryContext tmp_ctx("yaap_arr_agg");
	struct PackedSlice {
		const char *ptr;
		size_t len;
		bool ok;
	};
	const PackedSlice slice = InvokePgKernelCall([&]() -> PackedSlice {
		ArrayType *arr = nullptr;
		bool ok = true;
		if (n_elems == 0)
		{
			arr = construct_empty_array(elem_oid);
		}
		else
		{
			Datum *datums = static_cast<Datum *>(palloc0(sizeof(Datum) * n_elems));
			bool *nulls = static_cast<bool *>(palloc0(sizeof(bool) * n_elems));
			for (size_t i = 0; i < n_elems; ++i)
			{
				const bool is_null = (elem_nulls != nullptr && elem_nulls[i] != 0) ||
									 (elem_ptrs == nullptr || elem_ptrs[i] == nullptr);
				nulls[i] = is_null;
				if (is_null)
					continue;
				const void *p = elem_ptrs[i];
				const uint32_t len = (elem_lens != nullptr) ? elem_lens[i] : 0;
				switch (bank_phys)
				{
					case PhysicalType::INT8:
					{
						uint8_t v = 0;
						std::memcpy(&v, p, sizeof(v));
						datums[i] = EncodeUInt8SlotDatum(spec, v);
						break;
					}
					case PhysicalType::INT16:
					{
						int16_t v = 0;
						std::memcpy(&v, p, sizeof(v));
						datums[i] = EncodeInt16SlotDatum(spec, v);
						break;
					}
					case PhysicalType::INT32:
					{
						int32_t v = 0;
						std::memcpy(&v, p, sizeof(v));
						datums[i] = EncodeInt32SlotDatum(spec, v);
						break;
					}
					case PhysicalType::UINT32:
					{
						uint32_t v = 0;
						std::memcpy(&v, p, sizeof(v));
						datums[i] = EncodeUInt32SlotDatum(spec, v);
						break;
					}
					case PhysicalType::INT64:
					{
						int64_t v = 0;
						std::memcpy(&v, p, sizeof(v));
						if (is_decimal_flag)
							datums[i] = EncodeScaledInt64SlotDatum(spec, v, elem_scale);
						else
							datums[i] = EncodeInt64SlotDatum(spec, v);
						break;
					}
					case PhysicalType::INT128:
					{
						NumericWideInt w{};
						std::memcpy(&w, p, sizeof(w));
						datums[i] = EncodeWide128SlotDatum(spec, w, elem_scale);
						break;
					}
					case PhysicalType::FLOAT32:
					{
						float v = 0.0f;
						std::memcpy(&v, p, sizeof(v));
						datums[i] = EncodeFloat32SlotDatum(spec, v);
						break;
					}
					case PhysicalType::FLOAT64:
					{
						double v = 0.0;
						std::memcpy(&v, p, sizeof(v));
						datums[i] = EncodeDoubleSlotDatum(spec, v);
						break;
					}
					case PhysicalType::STRING:
					{
						const char *cp = static_cast<const char *>(p);
						if (elem_oid == INTERVALOID)
							datums[i] = EncodeTemporalDatum(cp, len, true);
						else if (elem_oid == TIMETZOID)
							datums[i] = EncodeTemporalDatum(cp, len, false);
						else
							datums[i] = EncodeStringSlotDatum(spec, cp, len);
						break;
					}
					default:
						ok = false;
						break;
				}
				if (!ok)
					break;
			}
			if (ok)
			{
				int dim = static_cast<int>(n_elems);
				int lbound = 1;
				arr = construct_md_array(datums, nulls, 1, &dim, &lbound,
										 elem_oid, typlen, typbyval, typalign);
			}
		}
		if (ok && arr != nullptr)
		{
			struct varlena *packed = PG_DETOAST_DATUM_PACKED(PointerGetDatum(arr));
			return PackedSlice{VARDATA_ANY(packed), static_cast<size_t>(VARSIZE_ANY_EXHDR(packed)), true};
		}
		return PackedSlice{nullptr, 0, ok};
	});

	if (slice.ok && slice.ptr != nullptr)
		out_varlena_body.assign(slice.ptr, slice.ptr + slice.len);
	else
		out_varlena_body.clear();
	return slice.ok;
}

Datum
PgEdgeCodec::EncodeFloat32SlotDatum(const PgColumnCodecSpec &spec, float val)
{
	if (spec.kind == PgCodecKind::kFloat4)
		return Float4GetDatum(val);
	return EncodeDoubleSlotDatum(spec, static_cast<double>(val));
}

Datum
PgEdgeCodec::EncodeDoubleSlotDatum(const PgColumnCodecSpec &spec, double val)
{
	switch (spec.kind)
	{
		case PgCodecKind::kFloat4:
			return Float4GetDatum(static_cast<float>(val));
		case PgCodecKind::kNumericScaled:
			return InvokePgKernelCall([&]() {
				return DirectFunctionCall1(float8_numeric, Float8GetDatum(val));
			});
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
		throw CoreEvalError(CoreErrorCode::INTERNAL, "pg_yaap: string output missing arena backing");
	const char *safe_ptr = (ptr != nullptr) ? ptr : "";

	switch (spec.kind)
	{
		case PgCodecKind::kCString:
			return InvokePgKernelCall([&]() {
				return CStringGetDatum(pnstrdup(safe_ptr, len));
			});
		case PgCodecKind::kText:
			return InvokePgKernelCall([&]() {
				return PointerGetDatum(cstring_to_text_with_len(safe_ptr, static_cast<int>(len)));
			});
		case PgCodecKind::kVarchar:
			return InvokePgKernelCall([&]() {
				VarChar *vc = reinterpret_cast<VarChar *>(
					cstring_to_text_with_len(safe_ptr, static_cast<int>(len)));
				return PointerGetDatum(vc);
			});
		case PgCodecKind::kBpchar:
			return InvokePgKernelCall([&]() {
				if (spec.host_type_mod < VARHDRSZ)
				{
					BpChar *bp = reinterpret_cast<BpChar *>(
						cstring_to_text_with_len(safe_ptr, static_cast<int>(len)));
					return PointerGetDatum(bp);
				}
				char *cstr = pnstrdup(safe_ptr, len);
				Datum res = DirectFunctionCall3(bpcharin,
												CStringGetDatum(cstr),
												ObjectIdGetDatum(InvalidOid),
												Int32GetDatum(spec.host_type_mod));
				pfree(cstr);
				return res;
			});
		case PgCodecKind::kName:
			return InvokePgKernelCall([&]() {
				Name name_out = static_cast<Name>(palloc0(NAMEDATALEN));
				const uint32_t copy_n = std::min<uint32_t>(len, NAMEDATALEN - 1);
				if (copy_n > 0)
					std::memcpy(NameStr(*name_out), safe_ptr, copy_n);
				return NameGetDatum(name_out);
			});
		case PgCodecKind::kUuid:
		{
			if (len != UUID_LEN)
				throw CoreEvalError(
					CoreErrorCode::INTERNAL,
					"pg_yaap: expected 16-byte uuid payload, got " + std::to_string(len));
			return InvokePgKernelCall([&]() {
				pg_uuid_t *u = static_cast<pg_uuid_t *>(palloc(sizeof(pg_uuid_t)));
				std::memcpy(u->data, safe_ptr, UUID_LEN);
				return UUIDPGetDatum(u);
			});
		}
		case PgCodecKind::kBytea:
		case PgCodecKind::kVarlenaPassThrough:
			return InvokePgKernelCall([&]() {
				bytea *res = static_cast<bytea *>(palloc(VARHDRSZ + len));
				SET_VARSIZE(res, VARHDRSZ + len);
				if (len > 0)
					std::memcpy(VARDATA(res), safe_ptr, len);
				return PointerGetDatum(res);
			});
		case PgCodecKind::kFixedPassThrough:
			return InvokePgKernelCall([&]() {
				const uint32_t out_n = (spec.fixed_len > 0) ? spec.fixed_len : len;
				char *buf = static_cast<char *>(palloc0(std::max<uint32_t>(out_n, 1)));
				const uint32_t copy_n = std::min<uint32_t>(len, out_n);
				if (copy_n > 0)
					std::memcpy(buf, safe_ptr, copy_n);
				return PointerGetDatum(buf);
			});
		default:
			throw CoreEvalError(
				CoreErrorCode::INTERNAL,
				"pg_yaap: unsupported string codec " + std::to_string(static_cast<unsigned>(spec.kind)) +
				" for PG oid " + std::to_string(spec.host_type_tag));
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

	switch (op.BankType())
	{
		case PhysicalType::INT8:
		{
			const uint8_t v = is_const ? arena.ConstantUInt8(op.slot) : arena.TryUInt8Slot(op.slot)[row];
			return EncodeUInt8SlotDatum(spec, v);
		}
		case PhysicalType::INT16:
		{
			const int16_t v = is_const ? arena.ConstantInt16(op.slot) : arena.TryInt16Slot(op.slot)[row];
			return EncodeInt16SlotDatum(spec, v);
		}
		case PhysicalType::INT32:
		{
			const int32_t v = is_const ? arena.ConstantInt32(op.slot) : arena.TryInt32Slot(op.slot)[row];
			return EncodeInt32SlotDatum(spec, v);
		}
		case PhysicalType::UINT32:
		{
			const uint32_t v = is_const ? arena.ConstantUInt32(op.slot) : arena.TryUInt32Slot(op.slot)[row];
			return EncodeUInt32SlotDatum(spec, v);
		}
		case PhysicalType::INT64:
		{
			const int64_t v = is_const ? arena.ConstantInt64(op.slot) : arena.TryInt64Slot(op.slot)[row];
			PgColumnCodecSpec tmp = spec;
			if (op.type.id == LogicalTypeId::DECIMAL)
				tmp.scale = op.type.scale;
			return EncodeInt64SlotDatum(tmp, v);
		}
		case PhysicalType::INT128:
		{
			const NumericWideInt w = is_const ? arena.ConstantInt128(op.slot) : arena.TryInt128Slot(op.slot)[row];
			return EncodeWide128SlotDatum(spec, w, op.type.scale);
		}
		case PhysicalType::FLOAT32:
		{
			const float v = is_const ? arena.ConstantFloat32(op.slot) : arena.TryFloat32Slot(op.slot)[row];
			return EncodeFloat32SlotDatum(spec, v);
		}
		case PhysicalType::FLOAT64:
		{
			const double v = is_const ? arena.ConstantDouble(op.slot) : arena.TryDoubleSlot(op.slot)[row];
			return EncodeDoubleSlotDatum(spec, v);
		}
		case PhysicalType::STRING:
		{
			const EvalStringRef ref = is_const
				? arena.ConstantString(op.slot)
				: arena.TryStringSlot(op.slot)[row];
			const char *ptr = batch.GetStringPtr(ref);
			return EncodeStringSlotDatum(spec, ptr, ref.len);
		}
		default:
			break;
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
			struct varlena *packed = VARATT_IS_EXTENDED(raw)
				? InvokePgKernelCall([&]() { return PG_DETOAST_DATUM_PACKED(datum); })
				: raw;
			if (packed != raw)
				detoast_to_free = packed;
			out_ptr = VARDATA_ANY(packed);
			out_len = static_cast<uint32_t>(VARSIZE_ANY_EXHDR(packed));
			return;
		}
	}
}

static inline uint8_t
DecodeUInt8Payload(const PgColumnCodecSpec &spec, Datum datum)
{
	switch (spec.kind)
	{
		case PgCodecKind::kBool:  return DatumGetBool(datum) ? 1 : 0;
		case PgCodecKind::kChar1: return static_cast<uint8_t>(DatumGetChar(datum));
		case PgCodecKind::kBpchar:
		{
			const char *ptr = nullptr;
			uint32_t len = 0;
			struct varlena *detoast = nullptr;
			DecodeStringPayload(spec, datum, ptr, len, detoast);
			const uint8_t v = (len > 0) ? static_cast<uint8_t>(ptr[0]) : static_cast<uint8_t>(' ');
			if (detoast != nullptr)
				pfree(detoast);
			return v;
		}
		case PgCodecKind::kByValPassThrough:
			return DatumGetUInt8(datum);
		default:
			return static_cast<uint8_t>(DatumGetInt32(datum));
	}
}

static inline int32_t
DecodeInt32Payload(const PgColumnCodecSpec &spec, Datum datum) noexcept
{
	switch (spec.kind)
	{
		case PgCodecKind::kDate: return static_cast<int32_t>(DatumGetDateADT(datum));
		case PgCodecKind::kInt2: return static_cast<int32_t>(DatumGetInt16(datum));
		case PgCodecKind::kByValPassThrough:
			if (spec.byval_len == 1) return static_cast<int32_t>(static_cast<int8_t>(DatumGetUInt8(datum)));
			if (spec.byval_len == 2) return static_cast<int32_t>(DatumGetInt16(datum));
			return DatumGetInt32(datum);
		default:
			return DatumGetInt32(datum);
	}
}

static inline uint32_t
DecodeUInt32Payload(const PgColumnCodecSpec &spec, Datum datum) noexcept
{
	switch (spec.kind)
	{
		case PgCodecKind::kUInt32Oid:
			return static_cast<uint32_t>(DatumGetObjectId(datum));
		case PgCodecKind::kByValPassThrough:
			return DatumGetUInt32(datum);
		default:
			return static_cast<uint32_t>(DatumGetObjectId(datum));
	}
}

static inline NumericWideInt
DecodeNumericScaledWidePayload(Datum datum, int8_t target_scale, bool allow_scale_round)
{
	struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(datum));
	struct varlena *packed_vl = (VARATT_IS_EXTERNAL(raw_vl) || VARATT_IS_COMPRESSED(raw_vl))
		? InvokePgKernelCall([&]() { return PG_DETOAST_DATUM_PACKED(datum); })
		: raw_vl;
	ScopedPallocPtr<struct varlena> guard(packed_vl, raw_vl);
	Datum unpacked = PointerGetDatum(packed_vl);

	/* NaN / Infinity have no digits to decode: they are carried as the special
	 * values of the 128-bit bank and mark the query unconditionally (even if
	 * unattached, Note() records in tls_thread_flag and Attach() preserves it). */
	if (PgNumericIsSpecial(packed_vl))
	{
		const int sign = PgNumericInfinitySign(packed_vl);
		const yaap::core::DecimalSpecial kind = (sign > 0) ? yaap::core::DecimalSpecial::kPosInf
				: (sign < 0) ? yaap::core::DecimalSpecial::kNegInf : yaap::core::DecimalSpecial::kNaN;
		yaap::core::decimal_special::Note();
		return yaap::core::DecimalSpecialValue(kind);
	}

	NumericWideInt w{};
	bool ok = TryFastNumericToScaledWideInt(unpacked, target_scale, &w);
	if (!ok && allow_scale_round)
	{
		ok = InvokePgKernelCall([&]() -> bool {
			Datum rounded = DirectFunctionCall2(numeric_round, unpacked, Int32GetDatum(target_scale));
			struct varlena *r_raw = reinterpret_cast<struct varlena *>(DatumGetPointer(rounded));
			struct varlena *r_packed = VARATT_IS_EXTENDED(r_raw) ? PG_DETOAST_DATUM_PACKED(rounded) : r_raw;
			const bool fits = TryFastNumericToScaledWideInt(PointerGetDatum(r_packed), target_scale, &w);
			if (r_packed != nullptr && r_packed != r_raw)
				pfree(r_packed);
			if (r_raw != nullptr && r_raw != packed_vl && r_raw != raw_vl)
				pfree(r_raw);
			return fits;
		});
	}
	if (!ok)
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
							"numeric return value exceeds 128-bit precision or loses scale precision");
	return w;
}

static inline int64_t
DecodeNumericScaled64Payload(Datum datum, int8_t target_scale, bool allow_scale_round)
{
	struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(datum));
	struct varlena *packed_vl = (VARATT_IS_EXTERNAL(raw_vl) || VARATT_IS_COMPRESSED(raw_vl))
		? InvokePgKernelCall([&]() { return PG_DETOAST_DATUM_PACKED(datum); })
		: raw_vl;
	ScopedPallocPtr<struct varlena> guard(packed_vl, raw_vl);
	Datum unpacked = PointerGetDatum(packed_vl);

	int64_t s64 = 0;
	if (TryFastNumericToScaledInt64(unpacked, target_scale, &s64))
		return s64;

	const NumericWideInt w = DecodeNumericScaledWidePayload(datum, target_scale, allow_scale_round);
	/* NaN / Infinity have a code of their own in the 64-bit bank as well. */
	if (yaap::core::IsDecimalSpecial(w))
	{
		switch (yaap::core::DecimalClassify(w))
		{
			case yaap::core::DecimalSpecial::kNegInf: return yaap::core::kDecimal64NegInfinity;
			case yaap::core::DecimalSpecial::kPosInf: return yaap::core::kDecimal64Infinity;
			default:                                   return yaap::core::kDecimal64NaN;
		}
	}
	/* The fast decoder refuses a finite number that would land on INT64_MIN,
	 * INT64_MAX or a special value code in the 64-bit bank: out of range. */
	if (!yaap::core::DecimalFitsBank64(w))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
							"numeric return value exceeds 64-bit decimal precision");
	return static_cast<int64_t>(WideIntLow64(w));
}

static inline int64_t
DecodeInt64Payload(const PgColumnCodecSpec &spec, const StepOperand &out, Datum datum)
{
	if (spec.kind == PgCodecKind::kNumericScaled)
	{
		const int8_t target_scale = out.type.scale >= 0 ? out.type.scale : spec.scale;
		const bool allow_round = (spec.flags & kPgCodecFlagAllowNumericRound) != 0 || out.type.IsUnconstrainedDecimal();
		return DecodeNumericScaled64Payload(datum, target_scale, allow_round);
	}
	switch (spec.kind)
	{
		case PgCodecKind::kUInt32Oid:   return static_cast<int64_t>(static_cast<uint32_t>(DatumGetObjectId(datum)));
		case PgCodecKind::kTime:        return static_cast<int64_t>(DatumGetTimeADT(datum));
		case PgCodecKind::kTimestamp:   return static_cast<int64_t>(DatumGetTimestamp(datum));
		case PgCodecKind::kTimestamptz: return static_cast<int64_t>(DatumGetTimestampTz(datum));
		case PgCodecKind::kByValPassThrough:
			if (spec.byval_len == 4)
				return (spec.physical_type == static_cast<uint8_t>(PhysicalType::UINT32))
					? static_cast<int64_t>(DatumGetUInt32(datum))
					: static_cast<int64_t>(DatumGetInt32(datum));
			return DatumGetInt64(datum);
		default:
			return DatumGetInt64(datum);
	}
}

static inline void
MarkDecimalVectorSpecial(EvalBatchArena &arena, uint16_t slot) noexcept
{
	yaap::core::decimal_special::Note();
	arena.SetDecimalMayHaveSpecial(slot, true);
}

void
PgEdgeCodec::DecodeDatumToEvalSlot(const PgColumnCodecSpec &spec,
								   Datum datum,
								   bool is_null,
								   EvalBatchArena &arena,
								   const StepOperand &out,
								   uint16_t row)
{
	auto *validity = arena.EnsureValiditySlot(out.slot);
	if (is_null)
	{
		validity->set_null(row);
		return;
	}
	validity->set_valid(row);

	switch (out.BankType())
	{
		case PhysicalType::INT8:
			arena.EnsureUInt8Slot(out.slot)[row] = DecodeUInt8Payload(spec, datum);
			break;
		case PhysicalType::INT16:
			arena.EnsureInt16Slot(out.slot)[row] = DatumGetInt16(datum);
			break;
		case PhysicalType::INT32:
			arena.EnsureInt32Slot(out.slot)[row] = DecodeInt32Payload(spec, datum);
			break;
		case PhysicalType::UINT32:
			arena.EnsureUInt32Slot(out.slot)[row] = DecodeUInt32Payload(spec, datum);
			break;
		case PhysicalType::INT64:
		{
			const int64_t v = DecodeInt64Payload(spec, out, datum);
			arena.EnsureInt64Slot(out.slot)[row] = v;
			if (spec.kind == PgCodecKind::kNumericScaled && yaap::core::IsDecimalSpecial(v))
				MarkDecimalVectorSpecial(arena, out.slot);
			break;
		}
		case PhysicalType::INT128:
		{
			if (spec.kind == PgCodecKind::kNumericScaled)
			{
				const int8_t target_scale = out.type.scale >= 0 ? out.type.scale : spec.scale;
				const bool allow_round = (spec.flags & kPgCodecFlagAllowNumericRound) != 0 || out.type.IsUnconstrainedDecimal();
				const NumericWideInt w = DecodeNumericScaledWidePayload(datum, target_scale, allow_round);
				arena.EnsureInt128Slot(out.slot)[row] = w;
				if (yaap::core::IsDecimalSpecial(w))
					MarkDecimalVectorSpecial(arena, out.slot);
			}
			else
			{
				arena.EnsureInt128Slot(out.slot)[row] = yaap::core::WideIntFromInt64(DecodeInt64Payload(spec, out, datum));
			}
			break;
		}
		case PhysicalType::FLOAT32:
			arena.EnsureFloat32Slot(out.slot)[row] = (spec.kind == PgCodecKind::kFloat4)
				? DatumGetFloat4(datum)
				: static_cast<float>(DatumGetFloat8(datum));
			break;
		case PhysicalType::FLOAT64:
			arena.EnsureDoubleSlot(out.slot)[row] = (spec.kind == PgCodecKind::kFloat4)
				? static_cast<double>(DatumGetFloat4(datum))
				: DatumGetFloat8(datum);
			break;
		case PhysicalType::STRING:
		{
			const char *ptr = nullptr;
			uint32_t len = 0;
			struct varlena *detoast = nullptr;
			DecodeStringPayload(spec, datum, ptr, len, detoast);
			ScopedPallocPtr<struct varlena> detoast_guard(detoast);
			arena.EnsureStringSlot(out.slot)[row] = arena.StoreColumnStringBytes(out.slot, ptr, len);
			break;
		}
		default:
			break;
	}
}

void
PgEdgeCodec::DecodeDatumToEvalConst(const PgColumnCodecSpec &spec,
									Datum datum,
									bool is_null,
									EvalBatchArena &arena,
									const StepOperand &out)
{
	const PhysicalType bank = out.BankType();
	if (is_null)
	{
		arena.SetNullConstant(out.slot, bank);
		return;
	}

	switch (bank)
	{
		case PhysicalType::INT8:
			arena.SetUInt8Constant(out.slot, DecodeUInt8Payload(spec, datum), false);
			break;
		case PhysicalType::INT16:
			arena.SetInt16Constant(out.slot, DatumGetInt16(datum), false);
			break;
		case PhysicalType::INT32:
			arena.SetInt32Constant(out.slot, DecodeInt32Payload(spec, datum), false);
			break;
		case PhysicalType::UINT32:
			arena.SetUInt32Constant(out.slot, DecodeUInt32Payload(spec, datum), false);
			break;
		case PhysicalType::INT64:
		{
			const int64_t v = DecodeInt64Payload(spec, out, datum);
			arena.SetInt64Constant(out.slot, v, false);
			if (spec.kind == PgCodecKind::kNumericScaled && yaap::core::IsDecimalSpecial(v))
				MarkDecimalVectorSpecial(arena, out.slot);
			break;
		}
		case PhysicalType::INT128:
		{
			const NumericWideInt w = (spec.kind == PgCodecKind::kNumericScaled)
				? DecodeNumericScaledWidePayload(
					datum,
					out.type.scale >= 0 ? out.type.scale : spec.scale,
					(spec.flags & kPgCodecFlagAllowNumericRound) != 0 || out.type.IsUnconstrainedDecimal())
				: yaap::core::WideIntFromInt64(DecodeInt64Payload(spec, out, datum));
			arena.SetInt128Constant(out.slot, w, false);
			if (spec.kind == PgCodecKind::kNumericScaled && yaap::core::IsDecimalSpecial(w))
				MarkDecimalVectorSpecial(arena, out.slot);
			break;
		}
		case PhysicalType::FLOAT32:
			arena.SetFloat32Constant(
				out.slot,
				(spec.kind == PgCodecKind::kFloat4)
					? DatumGetFloat4(datum)
					: static_cast<float>(DatumGetFloat8(datum)),
				false);
			break;
		case PhysicalType::FLOAT64:
			arena.SetDoubleConstant(
				out.slot,
				(spec.kind == PgCodecKind::kFloat4)
					? static_cast<double>(DatumGetFloat4(datum))
					: DatumGetFloat8(datum),
				false);
			break;
		case PhysicalType::STRING:
		{
			const char *ptr = nullptr;
			uint32_t len = 0;
			struct varlena *detoast = nullptr;
			DecodeStringPayload(spec, datum, ptr, len, detoast);
			ScopedPallocPtr<struct varlena> detoast_guard(detoast);
			arena.SetStringConstant(out.slot, ptr, len, false);
			break;
		}
		default:
			break;
	}
}

bool
PgEdgeCodec::DatumToValue(Oid type_oid,
						  int32 typmod,
						  Oid collid,
						  Datum value,
						  bool is_null,
						  const TypeRegistry &const_reg,
						  TypeRegistry *mutable_reg,
						  yaap::core::Value &out_val,
						  std::string *out_err,
						  const LogicalType *fixed_target_type)
{
	auto fail = [&](const char *msg) -> bool {
		if (out_err != nullptr)
			*out_err = msg != nullptr ? msg : "unsupported Datum conversion";
		return false;
	};

	if (type_oid == UNKNOWNOID)
	{
		LogicalType lt = fixed_target_type != nullptr && fixed_target_type->IsValid()
			? *fixed_target_type
			: LogicalType::Varchar(
				static_cast<uint32_t>(collid),
				yaap::core::kCapPassThroughSafe | yaap::core::kCapByteHashEq | yaap::core::kCapByteOrderable);
		if (is_null)
		{
			out_val = yaap::core::Value::Null(lt);
			return true;
		}
		const char *cstr = DatumGetCString(value);
		out_val = yaap::core::Value::Varchar(std::string(cstr != nullptr ? cstr : ""), lt);
		return true;
	}

	LogicalType lt = LogicalType::Invalid();
	Oid canonical_oid = type_oid;
	int32 canonical_typmod = typmod;
	PgColumnCodecSpec codec{};

	if (fixed_target_type != nullptr)
	{
		if (!fixed_target_type->IsValid())
			return fail("Unsupported query shape: invalid fixed target type for Datum");
		lt = *fixed_target_type;
		canonical_oid = InvokePgKernelCall([&]() {
			return getBaseTypeAndTypmod(type_oid, &canonical_typmod);
		});
		if (!OidIsValid(canonical_oid))
			canonical_oid = type_oid;
		codec = BuildColumnCodecSpec(lt, const_reg);
	}
	else
	{
		if (mutable_reg == nullptr)
			return fail("DatumToValue missing TypeRegistry for dynamic type binding");
		TypeBindResult tb = TypeBinder::BindType(
			static_cast<uint32_t>(type_oid), typmod, static_cast<uint32_t>(collid), *mutable_reg);
		lt = tb.logical_type;
		canonical_oid = static_cast<Oid>(tb.canonical_oid);
		canonical_typmod = tb.canonical_typmod;
		codec = tb.codec;
	}

	if (is_null)
	{
		out_val = yaap::core::Value::Null(lt);
		return true;
	}

	/* Keep exact <=38-digit, 0..18-scale untyped NUMERIC constants on the
	 * fixed-width DECIMAL fast path while leaving wider literals as VARNUMERIC. */
	if (fixed_target_type == nullptr && canonical_oid == NUMERICOID &&
		canonical_typmod < VARHDRSZ && lt.id == LogicalTypeId::VARNUMERIC)
	{
		struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(value));
		if (raw_vl != nullptr)
		{
			struct varlena *packed_vl = (VARATT_IS_EXTERNAL(raw_vl) || VARATT_IS_COMPRESSED(raw_vl))
				? InvokePgKernelCall([&]() { return PG_DETOAST_DATUM_PACKED(value); })
				: raw_vl;
			ScopedPallocPtr<struct varlena> cleanup(packed_vl, raw_vl);
			if (PgNumericIsSpecial(packed_vl))
			{
				lt = LogicalType::Decimal(18, yaap::core::kDefaultNumericScale);
				lt.flags |= yaap::core::kFlagUnconstrainedDecimal;
			}
			else
			{
				const int actual_dscale = PgNumericDscale(packed_vl);
				NumericWideInt probe_cw{};
				if (actual_dscale >= 0 && actual_dscale <= 18 &&
					TryFastNumericToScaledWideInt(PointerGetDatum(packed_vl), actual_dscale, &probe_cw))
				{
					lt = LogicalType::Decimal(18, static_cast<int8_t>(actual_dscale));
					lt.flags |= yaap::core::kFlagUnconstrainedDecimal;
				}
			}
		}
	}

	std::string text_val;
	if (canonical_oid == BOOLOID)
	{
		text_val = DatumGetBool(value) ? "true" : "false";
	}
	else
	{
		Oid out_fn = InvalidOid;
		bool is_varlena = false;
		InvokePgKernelCall([&]() { getTypeOutputInfo(canonical_oid, &out_fn, &is_varlena); });
		if (OidIsValid(out_fn))
		{
			char *printed = InvokePgKernelCall([&]() { return OidOutputFunctionCall(out_fn, value); });
			ScopedPallocPtr<char> printed_guard(printed);
			if (printed != nullptr)
				text_val.assign(printed);
		}
	}

	out_val = yaap::core::Value::FromText(lt, std::move(text_val), false);

	switch (lt.id)
	{
		case LogicalTypeId::BOOLEAN:
			out_val.SetInt64(DatumGetBool(value) ? 1 : 0);
			return true;
		case LogicalTypeId::CHAR1:
			out_val.SetInt64(static_cast<int64_t>(static_cast<uint8_t>(DatumGetChar(value))));
			return true;
		case LogicalTypeId::TINYINT:
			out_val.SetInt64(static_cast<int64_t>(static_cast<int8_t>(DatumGetChar(value))));
			return true;
		case LogicalTypeId::SMALLINT:
			out_val.SetInt64(DatumGetInt16(value));
			return true;
		case LogicalTypeId::INTEGER:
			out_val.SetInt64(DatumGetInt32(value));
			return true;
		case LogicalTypeId::DATE:
			out_val.SetInt64(DatumGetDateADT(value));
			return true;
		case LogicalTypeId::UINTEGER:
			out_val.SetInt64(static_cast<int64_t>(static_cast<uint32_t>(DatumGetUInt32(value))));
			return true;
		case LogicalTypeId::BIGINT:
			out_val.SetInt64(DatumGetInt64(value));
			return true;
		case LogicalTypeId::TIME:
			out_val.SetInt64(DatumGetTimeADT(value));
			return true;
		case LogicalTypeId::TIMESTAMP:
			out_val.SetInt64(DatumGetTimestamp(value));
			return true;
		case LogicalTypeId::TIMESTAMPTZ:
			out_val.SetInt64(DatumGetTimestampTz(value));
			return true;
		case LogicalTypeId::REAL:
			out_val.SetFloat64(static_cast<double>(DatumGetFloat4(value)));
			return true;
		case LogicalTypeId::DOUBLE:
			out_val.SetFloat64(DatumGetFloat8(value));
			return true;
		case LogicalTypeId::DECIMAL:
		{
			struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(value));
			if (raw_vl == nullptr)
				return fail("Unsupported query shape: null NUMERIC constant");
			struct varlena *packed_vl = (VARATT_IS_EXTERNAL(raw_vl) || VARATT_IS_COMPRESSED(raw_vl))
				? InvokePgKernelCall([&]() { return PG_DETOAST_DATUM_PACKED(value); })
				: raw_vl;
			Datum unpacked_datum = PointerGetDatum(packed_vl);
			ScopedPallocPtr<struct varlena> cleanup(packed_vl, raw_vl);

			if (PgNumericIsSpecial(packed_vl))
			{
				const int sign = PgNumericInfinitySign(packed_vl);
				if (lt.physical_type == PhysicalType::INT128)
				{
					out_val.SetInt128(sign > 0 ? yaap::core::kDecimalInfinity
									  : (sign < 0) ? yaap::core::kDecimalNegInfinity
												   : yaap::core::kDecimalNaN);
				}
				else
				{
					out_val.SetInt64(sign > 0 ? yaap::core::kDecimal64Infinity
									 : (sign < 0) ? yaap::core::kDecimal64NegInfinity
												  : yaap::core::kDecimal64NaN);
				}
				return true;
			}
			NumericWideInt cw{};
			bool have_cw = false;
			if (fixed_target_type == nullptr && canonical_typmod < VARHDRSZ)
			{
				const int actual_dscale = PgNumericDscale(packed_vl);
				if (actual_dscale < 0)
					return fail("Unsupported query shape: NUMERIC constant scale out of range");
				if (actual_dscale > 18)
				{
					const bool round_fits = InvokePgKernelCall([&]() -> bool {
						Datum rounded = DirectFunctionCall2(
							numeric_round, unpacked_datum, Int32GetDatum(18));
						struct varlena *r_raw =
							reinterpret_cast<struct varlena *>(DatumGetPointer(rounded));
						struct varlena *r_packed = VARATT_IS_EXTENDED(r_raw)
							? PG_DETOAST_DATUM_PACKED(rounded)
							: r_raw;
						const bool fits = TryFastNumericToScaledWideInt(
							PointerGetDatum(r_packed), 18, &cw);
						if (r_packed != nullptr && r_packed != r_raw)
							pfree(r_packed);
						if (r_raw != nullptr && r_raw != packed_vl && r_raw != raw_vl)
							pfree(r_raw);
						return fits;
					});
					if (!round_fits)
						return fail("Unsupported query shape: NUMERIC constant exceeds 128-bit precision");
					lt.scale = 18;
					out_val.SetType(lt);
					have_cw = true;
				}
				else
				{
					lt.scale = static_cast<int8_t>(actual_dscale);
					out_val.SetType(lt);
				}
			}
			if (!have_cw && !TryFastNumericToScaledWideInt(unpacked_datum, lt.scale, &cw))
				return fail("Unsupported query shape: NUMERIC constant exceeds 128-bit precision");
			if (fixed_target_type != nullptr && lt.physical_type == PhysicalType::INT64)
			{
				if (!yaap::core::DecimalFitsBank64(cw))
					return fail("Unsupported query shape: NUMERIC parameter overflows 64-bit decimal bank");
				out_val.SetInt64(static_cast<int64_t>(cw));
				return true;
			}
			out_val.SetInt128(cw);
			if (yaap::core::DecimalFitsBank64(cw))
			{
				out_val.SetInt64(static_cast<int64_t>(cw));
			}
			else if (fixed_target_type == nullptr)
			{
				lt.precision = 38;
				lt.physical_type = PhysicalType::INT128;
				out_val.SetType(lt);
			}
			return true;
		}
		case LogicalTypeId::VARCHAR:
		case LogicalTypeId::BPCHAR:
		case LogicalTypeId::VARBINARY:
		case LogicalTypeId::VARNUMERIC:
		{
			struct varlena *raw = reinterpret_cast<struct varlena *>(DatumGetPointer(value));
			struct varlena *packed = InvokePgKernelCall([&]() { return PG_DETOAST_DATUM_PACKED(value); });
			ScopedPallocPtr<struct varlena> packed_guard(packed, raw);
			std::string bytes(VARDATA_ANY(packed), VARSIZE_ANY_EXHDR(packed));
			packed_guard.Reset();
			if (fixed_target_type != nullptr && lt.id == LogicalTypeId::BPCHAR && lt.IsSingleByteChar())
			{
				if (bytes.size() > 1)
					return fail("Unsupported query shape: multibyte BPCHAR(1) value");
				out_val.SetInt64(bytes.empty()
					? static_cast<int64_t>(' ')
					: static_cast<int64_t>(static_cast<uint8_t>(bytes[0])));
			}
			out_val.SetRawBytes(std::move(bytes));
			return true;
		}
		case LogicalTypeId::UUID:
		{
			pg_uuid_t *u = DatumGetUUIDP(value);
			out_val.SetRawBytes(std::string(reinterpret_cast<const char *>(u->data), UUID_LEN));
			return true;
		}
		case LogicalTypeId::INTERVAL:
		case LogicalTypeId::TIMETZ:
		{
			const uint16_t flen = (codec.fixed_len > 0) ? codec.fixed_len : lt.fixed_byte_len;
			if (flen > 0)
				out_val.SetRawBytes(std::string(DatumGetPointer(value), flen));
			return true;
		}
		case LogicalTypeId::EXTERNAL:
		{
			if (codec.kind == PgCodecKind::kName)
			{
				const char *s = NameStr(*DatumGetName(value));
				out_val.SetRawBytes(std::string(s, strnlen(s, NAMEDATALEN)));
			}
			else if (codec.kind == PgCodecKind::kUInt32Oid)
			{
				out_val.SetInt64(static_cast<int64_t>(static_cast<uint32_t>(DatumGetObjectId(value))));
			}
			else if (codec.kind == PgCodecKind::kByValPassThrough)
			{
				int64_t iv = 0;
				if (codec.byval_len == 1) iv = static_cast<int8_t>(DatumGetUInt8(value));
				else if (codec.byval_len == 2) iv = DatumGetInt16(value);
				else if (codec.byval_len == 4) iv = DatumGetInt32(value);
				else iv = DatumGetInt64(value);
				out_val.SetInt64(iv);
			}
			else if (codec.kind == PgCodecKind::kFixedPassThrough)
			{
				out_val.SetRawBytes(std::string(DatumGetPointer(value), codec.fixed_len));
			}
			else if (codec.kind == PgCodecKind::kVarlenaPassThrough)
			{
				struct varlena *raw = reinterpret_cast<struct varlena *>(DatumGetPointer(value));
				struct varlena *packed = InvokePgKernelCall([&]() { return PG_DETOAST_DATUM_PACKED(value); });
				ScopedPallocPtr<struct varlena> packed_guard(packed, raw);
				out_val.SetRawBytes(std::string(VARDATA_ANY(packed), VARSIZE_ANY_EXHDR(packed)));
			}
			else if (codec.kind == PgCodecKind::kCString)
			{
				const char *s = DatumGetCString(value);
				out_val.SetRawBytes(std::string(s != nullptr ? s : ""));
			}
			return true;
		}
		default:
			return true;
	}
}

}  // namespace yaap::postgres
