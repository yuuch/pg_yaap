extern "C" {
#include "postgres.h"
#include "access/htup_details.h"
#include "catalog/pg_collation_d.h"
#include "catalog/pg_type.h"
#include "utils/lsyscache.h"
#include "utils/pg_locale.h"
#include "utils/syscache.h"
}

#include "adapter/postgres/compat/pg_compat.h"
#include "adapter/postgres/types/type_binder.hpp"
#include "expression/expression.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <string>

namespace yaap::adapter::postgres {

using namespace yaap::core;

namespace {

inline uint8_t
ComputeStringCapabilities(Oid coll_oid) noexcept
{
	uint8_t caps = kCapPassThroughSafe;
	if (!OidIsValid(coll_oid) || get_collation_isdeterministic(coll_oid))
		caps |= kCapByteHashEq;
	if (pg_yaap_compat_collation_is_c(coll_oid))
		caps |= kCapByteOrderable;
	return caps;
}

}  // namespace

bool
TypeBinder::ExtractNumericPrecScale(int32_t typmod, uint8_t &prec, int8_t &scale) noexcept
{
	if (typmod < VARHDRSZ)
	{
		prec = 0;
		scale = kDefaultNumericScale;
		return true;
	}
	const uint32_t raw = static_cast<uint32_t>(typmod - VARHDRSZ);
	const int raw_prec = static_cast<int>((raw >> 16) & 0xFFFF);
	const int raw_scale = static_cast<int>(((raw & 0x7FF) ^ 1024) - 1024);
	if (raw_scale < 0 || raw_scale > 18 || raw_prec > 38)
		return false;
	prec = static_cast<uint8_t>(std::max(0, raw_prec));
	scale = static_cast<int8_t>(raw_scale);
	return true;
}

bool
TypeBinder::TryBindType(uint32_t type_oid,
						int32_t typmod,
						uint32_t collation_oid,
						TypeRegistry &reg,
						TypeBindResult &out)
{
	if (!OidIsValid(static_cast<Oid>(type_oid)))
		return false;

	int32 peeled_typmod = typmod;
	Oid canonical = getBaseTypeAndTypmod(static_cast<Oid>(type_oid), &peeled_typmod);
	if (!OidIsValid(canonical))
		canonical = static_cast<Oid>(type_oid);

	HeapTuple tp = SearchSysCache1(TYPEOID, ObjectIdGetDatum(canonical));
	if (!HeapTupleIsValid(tp))
		return false;

	Form_pg_type tform = reinterpret_cast<Form_pg_type>(GETSTRUCT(tp));
	const char typtype = tform->typtype;
	const int16 typlen = tform->typlen;
	const bool typbyval = tform->typbyval;
	const bool typisdefined = tform->typisdefined;
	std::string typname(NameStr(tform->typname));
	ReleaseSysCache(tp);

	if (!typisdefined || typtype == TYPTYPE_PSEUDO || canonical == UNKNOWNOID)
		return false;

	Oid eff_coll = OidIsValid(collation_oid) ? static_cast<Oid>(collation_oid) : tform->typcollation;
	out.canonical_oid = static_cast<uint32_t>(canonical);
	out.canonical_typmod = peeled_typmod;

	LogicalType lt = LogicalType::Invalid();
	switch (canonical)
	{
		case BOOLOID:        lt = LogicalType::Boolean(); break;
		case CHAROID:        lt = LogicalType::Tinyint(); break;
		case INT2OID:        lt = LogicalType::Smallint(); break;
		case INT4OID:        lt = LogicalType::Integer(); break;
		case INT8OID:        lt = LogicalType::Bigint(); break;
		case FLOAT4OID:      lt = LogicalType::Real(); break;
		case FLOAT8OID:      lt = LogicalType::Double(); break;
		case DATEOID:        lt = LogicalType::Date(); break;
		case TIMEOID:        lt = LogicalType::Time(); break;
		case TIMESTAMPOID:   lt = LogicalType::Timestamp(); break;
		case TIMESTAMPTZOID: lt = LogicalType::Timestamptz(); break;
		case UUIDOID:        lt = LogicalType::Uuid(); break;
		case BYTEAOID:       lt = LogicalType::Varbinary(); break;
		case NUMERICOID:
		{
			uint8_t prec = 0;
			int8_t scale = kDefaultNumericScale;
			if (!ExtractNumericPrecScale(peeled_typmod, prec, scale))
				return false;
			lt = LogicalType::Decimal(prec, scale);
			if (peeled_typmod != -1)
			{
				const LogicalType ext = reg.RegisterExternal(
					"pg.numeric", PhysicalType::INT64, 0,
					LogicalType::kFullCaps, kFlagNone, 0, NUMERICOID, peeled_typmod);
				lt.ext_handle = ext.ext_handle;
			}
			break;
		}
		case TEXTOID:
			lt = LogicalType::Varchar(static_cast<uint32_t>(eff_coll), ComputeStringCapabilities(eff_coll));
			break;
		case VARCHAROID:
		{
			const uint8_t scaps = ComputeStringCapabilities(eff_coll);
			lt = LogicalType::Varchar(static_cast<uint32_t>(eff_coll), scaps);
			const LogicalType ext = reg.RegisterExternal(
				"pg.varchar", PhysicalType::STRING, 0, scaps, kFlagNone,
				static_cast<uint32_t>(eff_coll), VARCHAROID, peeled_typmod);
			lt.ext_handle = ext.ext_handle;
			break;
		}
		case BPCHAROID:
		{
			const uint16_t max_len = (peeled_typmod > VARHDRSZ)
				? static_cast<uint16_t>(std::min<int32>(peeled_typmod - VARHDRSZ, 65535))
				: 0;
			const uint8_t scaps = ComputeStringCapabilities(eff_coll);
			lt = LogicalType::Bpchar(max_len, static_cast<uint32_t>(eff_coll), scaps);
			const LogicalType ext = reg.RegisterExternal(
				"pg.bpchar", PhysicalType::STRING, max_len, scaps, lt.flags,
				static_cast<uint32_t>(eff_coll), BPCHAROID, peeled_typmod);
			lt.ext_handle = ext.ext_handle;
			break;
		}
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
		{
			lt = LogicalType::UInteger();
			if (canonical != OIDOID)
			{
				const LogicalType ext = reg.RegisterExternal(
					"pg." + typname, PhysicalType::UINT32, sizeof(Oid),
					LogicalType::kFullCaps, kFlagNone, 0, canonical, peeled_typmod);
				lt.ext_handle = ext.ext_handle;
			}
			break;
		}
		case NAMEOID:
			lt = reg.RegisterExternal(
				"pg.name", PhysicalType::FIXED_BYTES, NAMEDATALEN,
				kCapPassThroughSafe | kCapByteHashEq | kCapByteOrderable,
				kFlagNone, C_COLLATION_OID, NAMEOID, peeled_typmod);
			break;
		default:
		{
			if (typtype == TYPTYPE_ENUM)
			{
				lt = reg.RegisterExternal(
					"pg.enum." + typname, PhysicalType::UINT32, sizeof(Oid),
					kCapPassThroughSafe | kCapByteHashEq,
					kFlagNone, 0, canonical, peeled_typmod);
				break;
			}
			if (typbyval && (typlen == 1 || typlen == 2 || typlen == 4 || typlen == 8))
			{
				const PhysicalType p = (typlen == 1) ? PhysicalType::INT8
					: ((typlen == 2) ? PhysicalType::INT16
					   : ((typlen == 4) ? PhysicalType::INT32 : PhysicalType::INT64));
				lt = reg.RegisterExternal(
					"pg." + typname, p, static_cast<uint16_t>(typlen),
					kCapPassThroughSafe | kCapByteHashEq, kFlagNone,
					static_cast<uint32_t>(eff_coll), canonical, peeled_typmod);
				break;
			}
			if (!typbyval && typlen > 0 && typlen <= 4096)
			{
				lt = reg.RegisterExternal(
					"pg." + typname, PhysicalType::FIXED_BYTES,
					static_cast<uint16_t>(typlen),
					kCapPassThroughSafe, kFlagNone,
					static_cast<uint32_t>(eff_coll), canonical, peeled_typmod);
				break;
			}
			if (typlen == -1)
			{
				lt = reg.RegisterExternal(
					"pg." + typname, PhysicalType::VAR_BYTES, 0,
					kCapPassThroughSafe, kFlagNone,
					static_cast<uint32_t>(eff_coll), canonical, peeled_typmod);
				break;
			}
			return false;
		}
	}

	out.logical_type = lt;
	out.codec = BuildColumnCodecSpec(lt, reg);
	if (out.codec.pg_type_oid == 0)
	{
		out.codec.pg_type_oid = static_cast<uint32_t>(canonical);
		out.codec.pg_typmod = peeled_typmod;
		out.codec.kind = ClassifyPgTypeOidCodec(
			out.codec.pg_type_oid, lt.physical_type, out.codec.fixed_len, out.codec.byval_len);
	}
	return true;
}

TypeBindResult
TypeBinder::BindType(uint32_t type_oid,
					 int32_t typmod,
					 uint32_t collation_oid,
					 TypeRegistry &reg)
{
	TypeBindResult res;
	if (!TryBindType(type_oid, typmod, collation_oid, reg, res))
		throw yaap::UnsupportedQueryException(
			"Unsupported query shape: PostgreSQL type oid=" + std::to_string(type_oid) +
			" typmod=" + std::to_string(typmod));
	return res;
}

}  // namespace yaap::adapter::postgres
