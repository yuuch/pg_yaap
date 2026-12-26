extern "C" {
#include "postgres.h"
#include "access/htup_details.h"
#include "catalog/pg_collation_d.h"
#include "catalog/pg_type.h"
#include "mb/pg_wchar.h"
#include "utils/lsyscache.h"
#include "utils/pg_locale.h"
#include "utils/syscache.h"
}

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/types/pg_numeric_layout.h"
#include "postgres/types/type_binder.hpp"
#include "expression/expression.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <string>

namespace yaap::postgres {

using namespace yaap::core;

namespace {

inline uint8_t
ComputeStringCapabilities(Oid coll_oid)
{
	uint8_t caps = kCapPassThroughSafe;
	const bool is_det = !OidIsValid(coll_oid) ||
		InvokePgKernelCall([&]() { return get_collation_isdeterministic(coll_oid); });
	if (is_det)
		caps |= kCapByteHashEq;
	const bool is_c = InvokePgKernelCall([&]() { return pg_yaap_compat_collation_is_c(coll_oid); });
	if (is_c)
		caps |= kCapByteOrderable;
	return caps;
}

}  // namespace

bool
TypeBinder::ExtractNumericPrecScale(int32_t typmod, uint8_t &prec, int8_t &scale) noexcept
{
	return PgDecodeNumericTypmod(typmod, prec, scale);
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
	Oid canonical = InvokePgKernelCall([&]() {
		return getBaseTypeAndTypmod(static_cast<Oid>(type_oid), &peeled_typmod);
	});
	if (!OidIsValid(canonical))
		canonical = static_cast<Oid>(type_oid);

	ScopedSysCacheTuple tp = ScopedSysCacheTuple::Search1(TYPEOID, ObjectIdGetDatum(canonical));
	if (!tp.valid())
		return false;

	Form_pg_type tform = reinterpret_cast<Form_pg_type>(GETSTRUCT(tp.get()));
	const char typtype = tform->typtype;
	const int16 typlen = tform->typlen;
	const bool typbyval = tform->typbyval;
	const bool typisdefined = tform->typisdefined;
	const Oid typcollation = tform->typcollation;
	std::string typname(NameStr(tform->typname));
	tp.Reset();

	if (!typisdefined || typtype == TYPTYPE_PSEUDO || canonical == UNKNOWNOID)
		return false;

	Oid eff_coll = OidIsValid(collation_oid) ? static_cast<Oid>(collation_oid) : typcollation;
	out.canonical_oid = static_cast<uint32_t>(canonical);
	out.canonical_typmod = peeled_typmod;

	LogicalType lt = LogicalType::Invalid();
	switch (canonical)
	{
		case BOOLOID:        lt = LogicalType::Boolean(); break;
		case CHAROID:        lt = LogicalType::SingleByteChar(); break;
		case INT2OID:        lt = LogicalType::Smallint(); break;
		case INT4OID:        lt = LogicalType::Integer(); break;
		case INT8OID:        lt = LogicalType::Bigint(); break;
		case FLOAT4OID:      lt = LogicalType::Real(); break;
		case FLOAT8OID:      lt = LogicalType::Double(); break;
		case DATEOID:        lt = LogicalType::Date(); break;
		case TIMEOID:        lt = LogicalType::Time(); break;
		case TIMETZOID:      lt = LogicalType::Timetz(kCapPassThroughSafe | kCapByteHashEq); break;
		case TIMESTAMPOID:   lt = LogicalType::Timestamp(); break;
		case TIMESTAMPTZOID: lt = LogicalType::Timestamptz(); break;
		case INTERVALOID:    lt = LogicalType::Interval(kCapPassThroughSafe); break;
		case UUIDOID:        lt = LogicalType::Uuid(); break;
		case BYTEAOID:       lt = LogicalType::Varbinary(); break;
		case NUMERICOID:
		{
			uint8_t prec = 0;
			int8_t scale = kDefaultNumericScale;
			if (pg_yaap_numeric_mode == YAAP_NUMERIC_STRICT)
			{
				if (peeled_typmod < VARHDRSZ || !ExtractNumericPrecScale(peeled_typmod, prec, scale))
				{
					lt = LogicalType::VarNumeric();
					break;
				}
				lt = LogicalType::Decimal(prec, scale);
				break;
			}
			if (!ExtractNumericPrecScale(peeled_typmod, prec, scale))
				return false;
			lt = LogicalType::Decimal(prec, scale);
			if (peeled_typmod < VARHDRSZ)
				lt.flags |= kFlagUnconstrainedDecimal;
			break;
		}
		case TEXTOID:
		case VARCHAROID:
			lt = LogicalType::Varchar(static_cast<uint32_t>(eff_coll), ComputeStringCapabilities(eff_coll));
			break;
		case BPCHAROID:
		{
			const uint16_t max_len = (peeled_typmod > VARHDRSZ)
				? static_cast<uint16_t>(std::min<int32>(peeled_typmod - VARHDRSZ, 65535))
				: 0;
			const bool single_byte_enc = InvokePgKernelCall([]() {
				return pg_database_encoding_max_length() == 1;
			});
			lt = LogicalType::Bpchar(
				max_len,
				static_cast<uint32_t>(eff_coll),
				ComputeStringCapabilities(eff_coll),
				single_byte_enc);
			break;
		}
		case OIDOID:
			lt = LogicalType::UInteger();
			break;
		case REGPROCOID:
		case REGPROCEDUREOID:
		case REGOPEROID:
		case REGOPERATOROID:
		case REGCLASSOID:
		case REGTYPEOID:
		case REGROLEOID:
		case REGNAMESPACEOID:
			lt = reg.RegisterExternal(
				"pg." + typname, PhysicalType::UINT32, sizeof(Oid),
				LogicalType::kFullCaps, kFlagNone, 0, canonical, peeled_typmod);
			break;
		case XIDOID:
		case CIDOID:
			lt = reg.RegisterExternal(
				"pg." + typname, PhysicalType::UINT32, sizeof(Oid),
				kCapPassThroughSafe | kCapByteHashEq, kFlagNone, 0, canonical, peeled_typmod);
			break;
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
					kCapPassThroughSafe, kFlagNone,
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
	out.codec.host_type_tag = static_cast<uint32_t>(canonical);
	out.codec.host_type_mod = peeled_typmod;
	out.codec.kind = ClassifyPgTypeOidCodec(
		out.codec.host_type_tag, lt.physical_type, out.codec.fixed_len, out.codec.byval_len);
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

}  // namespace yaap::postgres
