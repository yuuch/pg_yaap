#pragma once

/*
 * postgres/types/pg_codec_spec.hpp
 *
 * PostgreSQL wire/typmod layout arithmetic, tuple-deform decode descriptors,
 * and PostgreSQL-layer aliases over executor/common/codec_spec.hpp.
 * Restricted to src/postgres/ (and edge tuple deform/sink modules via
 * pg_edge_codec.hpp).
 */

#include "common/codec_spec.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace yaap::postgres {

inline constexpr int kPgNumericDecDigits = 4;
inline constexpr int kPgNumericNBase = 10000;
inline constexpr int32_t kPgVarHdrSz = 4;

inline int
PgGetNumericScaleFromTypmod(int32_t typmod) noexcept
{
	if (typmod < kPgVarHdrSz)
		return yaap::core::kDefaultNumericScale;
	return ((((typmod - kPgVarHdrSz) & 0x7ff) ^ 1024) - 1024);
}

inline int
PgGetNumericPrecisionFromTypmod(int32_t typmod) noexcept
{
	if (typmod < kPgVarHdrSz)
		return -1;
	return ((typmod - kPgVarHdrSz) >> 16) & 0xffff;
}

inline bool
PgDecodeNumericTypmod(int32_t typmod, uint8_t &prec, int8_t &scale) noexcept
{
	if (typmod < kPgVarHdrSz)
	{
		prec = static_cast<uint8_t>(yaap::core::kDefaultNumericPrecision);
		scale = static_cast<int8_t>(yaap::core::kDefaultNumericScale);
		return true;
	}
	const uint32_t raw = static_cast<uint32_t>(typmod - kPgVarHdrSz);
	const int raw_prec = static_cast<int>((raw >> 16) & 0xFFFF);
	const int raw_scale = static_cast<int>(((raw & 0x7FF) ^ 1024) - 1024);
	if (raw_scale < 0 || raw_scale > 18 || raw_prec > 38)
		return false;
	prec = static_cast<uint8_t>(std::max(0, raw_prec));
	scale = static_cast<int8_t>(raw_scale);
	return true;
}

inline int32_t
PgMakeNumericTypmod(int precision, int scale) noexcept
{
	return ((precision << 16) | (scale & 0x7ff)) + kPgVarHdrSz;
}

enum class PgDeformKind : uint8_t {
	kInt16 = 0,
	kInt32,
	kInt64,
	kDate32,
	kFloat8,
	kNumeric,
	kNumeric128,
	kStringRef,
	kName,
	kBpchar1,
	kBool1,
	kChar1,
	kUInt32,
	kFloat4,
	kFixedBytes,
	kVarlenaRaw,
};

struct PgDeformSpec {
	PgDeformKind kind = PgDeformKind::kInt64;
	uint16_t     fixed_byte_len = 0;
};

static_assert(std::is_trivially_copyable_v<PgDeformSpec>);

using PgCodecKind = pg_yaap::ColumnCodecKind;
using VarNumericAggOp = pg_yaap::VarNumericAggOp;
using PgColumnCodecSpec = pg_yaap::ColumnCodecSpec;

inline constexpr uint8_t kPgCodecFlagAllowNumericRound = pg_yaap::kCodecFlagAllowNumericRound;

}  // namespace yaap::postgres
