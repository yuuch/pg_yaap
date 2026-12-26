#pragma once

/*
 * postgres/types/pg_codec_spec.hpp
 *
 * PostgreSQL-layer aliases over core/types/codec_spec.hpp.
 * Must only be included within src/postgres/ (or edge tuple deform/sink
 * modules via pg_edge_codec.hpp); non-edge src/executor/ modules include
 * "types/codec_spec.hpp" directly.
 */

#include "types/codec_spec.hpp"

namespace yaap::postgres {

inline constexpr int kPgNumericDecDigits = yaap::core::kCompactNumericDecDigits;
inline constexpr int kPgNumericNBase = yaap::core::kCompactNumericNBase;
inline constexpr int32_t kPgVarHdrSz = yaap::core::kPackedTypmodHeaderBias;

inline int
PgGetNumericScaleFromTypmod(int32_t typmod) noexcept
{
	return yaap::core::GetNumericScaleFromPackedTypmod(typmod);
}

inline int
PgGetNumericPrecisionFromTypmod(int32_t typmod) noexcept
{
	return yaap::core::GetNumericPrecisionFromPackedTypmod(typmod);
}

inline bool
PgDecodeNumericTypmod(int32_t typmod, uint8_t &prec, int8_t &scale) noexcept
{
	return yaap::core::DecodePackedNumericTypmod(typmod, prec, scale);
}

inline int32_t
PgMakeNumericTypmod(int precision, int scale) noexcept
{
	return yaap::core::MakePackedNumericTypmod(precision, scale);
}

using PgDeformKind = yaap::core::DeformDecodeKind;
using PgDeformSpec = yaap::core::DeformDecodeSpec;
using PgCodecKind = yaap::core::ColumnCodecKind;
using VarNumericAggOp = yaap::core::VarNumericAggOp;
using PgColumnCodecSpec = yaap::core::ColumnCodecSpec;

inline constexpr uint8_t kPgCodecFlagAllowNumericRound = yaap::core::kCodecFlagAllowNumericRound;

}  // namespace yaap::postgres
