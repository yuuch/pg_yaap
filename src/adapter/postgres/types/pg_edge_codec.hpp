#pragma once

#include "expression/eval_batch.hpp"
#include "types/decimal.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <type_traits>

namespace yaap::core {
struct StepOperand;
}  // namespace yaap::core

namespace yaap::adapter::postgres {

enum class PgCodecKind : uint8_t {
	kNone = 0,
	kBool,
	kChar1,
	kInt2,
	kInt4,
	kInt8,
	kUInt32Oid,
	kFloat4,
	kFloat8,
	kNumericScaled,
	kDate,
	kTime,
	kTimestamp,
	kTimestamptz,
	kText,
	kVarchar,
	kBpchar,
	kName,
	kUuid,
	kBytea,
	kByValPassThrough,
	kFixedPassThrough,
	kVarlenaPassThrough,
	kCString,
};

struct PgColumnCodecSpec {
	uint32_t pg_type_oid = 0;
	int32_t  pg_typmod = -1;
	PgCodecKind kind = PgCodecKind::kNone;
	uint8_t  physical_type = 0; /* yaap::core::PhysicalType */
	uint8_t  byval_len = 0;
	int8_t   scale = 0;
	uint16_t fixed_len = 0;
	uint16_t _pad = 0;
};

static_assert(std::is_trivially_copyable_v<PgColumnCodecSpec>);

PgColumnCodecSpec BuildColumnCodecSpec(const yaap::core::LogicalType &type,
									   const yaap::core::TypeRegistry &reg) noexcept;

PgCodecKind ClassifyPgTypeOidCodec(uint32_t pg_type_oid,
								   yaap::core::PhysicalType phys,
								   uint16_t fixed_len,
								   uint8_t byval_len) noexcept;

#ifdef POSTGRES_H
/* PG host-side datum <-> batch vector codec (available inside PG TUs). */
class PgEdgeCodec {
public:
	static Datum EncodeInt32SlotDatum(const PgColumnCodecSpec &spec, int32_t val);
	static Datum EncodeInt64SlotDatum(const PgColumnCodecSpec &spec, int64_t val);
	static Datum EncodeScaledInt64SlotDatum(const PgColumnCodecSpec &spec,
											int64_t val,
											int16_t scale_override = -1);
	static Datum EncodeWide128SlotDatum(const PgColumnCodecSpec &spec,
										yaap::core::NumericWideInt val,
										int16_t scale_override = -1);
	static Datum EncodeDoubleSlotDatum(const PgColumnCodecSpec &spec, double val);
	static Datum EncodeStringSlotDatum(const PgColumnCodecSpec &spec,
									   const char *ptr,
									   uint32_t len);

	static Datum EncodeDatumFromEvalRow(const PgColumnCodecSpec &spec,
										const yaap::core::EvalBatch &batch,
										const yaap::core::StepOperand &op,
										uint16_t row);

	static void DecodeDatumToEvalSlot(const PgColumnCodecSpec &spec,
									  Datum datum,
									  bool is_null,
									  yaap::core::EvalBatchArena &arena,
									  const yaap::core::StepOperand &out,
									  uint16_t row);

	static void DecodeDatumToEvalConst(const PgColumnCodecSpec &spec,
									   Datum datum,
									   bool is_null,
									   yaap::core::EvalBatchArena &arena,
									   const yaap::core::StepOperand &out);
};
#endif

}  // namespace yaap::adapter::postgres
