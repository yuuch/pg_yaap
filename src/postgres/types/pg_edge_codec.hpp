#pragma once

#include "eval/eval_batch.hpp"
#include "types/decimal.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"
#include "types/value.hpp"

#include <cstdint>
#include <type_traits>
#include <vector>

namespace yaap::core {
struct StepOperand;
}  // namespace yaap::core

namespace yaap::postgres {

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

inline constexpr uint8_t kPgCodecFlagAllowNumericRound = 1u << 0;

enum class VarNumericAggOp : uint8_t {
	kSum = 0,
	kAvg = 1,
	kStddevSamp = 2,
	kStddevPop = 3,
	kVarSamp = 4,
	kVarPop = 5,
};

struct PgColumnCodecSpec {
	uint32_t pg_type_oid = 0;
	int32_t  pg_typmod = -1;
	PgCodecKind kind = PgCodecKind::kNone;
	uint8_t  physical_type = 0; /* yaap::core::PhysicalType */
	uint8_t  byval_len = 0;
	int8_t   scale = 0;
	uint16_t fixed_len = 0;
	uint8_t  flags = 0;
	uint8_t  _pad = 0;
};

static_assert(std::is_trivially_copyable_v<PgColumnCodecSpec>);

PgColumnCodecSpec BuildColumnCodecSpec(const yaap::core::LogicalType &type,
									   const yaap::core::TypeRegistry &reg) noexcept;

PgCodecKind ClassifyPgTypeOidCodec(uint32_t pg_type_oid,
								   yaap::core::PhysicalType phys,
								   uint16_t fixed_len,
								   uint8_t byval_len) noexcept;

bool BuildPgDeformSpec(const PgColumnCodecSpec &codec,
					   uint32_t pg_type_oid,
					   int16_t typlen,
					   yaap::core::PhysicalType storage_phys,
					   bool is_single_byte_char,
					   bool is_decimal,
					   const yaap::core::LogicalType &logical_type,
					   PgDeformSpec &out_spec) noexcept;

bool BuildPgDeformSpecFromAttr(uint32_t attr_type_oid,
							   int16_t attr_typlen,
							   bool attr_byval,
							   bool has_attr,
							   yaap::core::PhysicalType source_phys,
							   bool source_is_single_byte_char,
							   bool source_is_decimal,
							   PgDeformSpec &out_spec) noexcept;

#ifdef POSTGRES_H
/* PG host-side datum <-> batch vector codec (available inside PG TUs). */
class PgEdgeCodec {
public:
	static Oid PgTypeOidForLogicalType(const yaap::core::LogicalType &type) noexcept;
	static Oid PgIntervalTypeOid() noexcept;
	static Oid PgByteaTypeOid() noexcept;
	static Oid PgDefaultCollationOid() noexcept;
	static Oid PgCCollationOid() noexcept;

	static bool IsPgSingleByteCharType(Oid type_oid, int32 typmod) noexcept;
	static bool IsPgDateOid(Oid oid) noexcept;
	static bool IsPgTimestampOid(Oid oid) noexcept;
	static bool IsPgTimestamptzOid(Oid oid) noexcept;
	static bool IsPgTimeOid(Oid oid) noexcept;
	static bool IsPgBoolOid(Oid oid) noexcept;
	static bool IsPgInt2Oid(Oid oid) noexcept;
	static bool IsPgInt4Oid(Oid oid) noexcept;
	static bool IsPgInt8Oid(Oid oid) noexcept;
	static bool IsPgFloat4Oid(Oid oid) noexcept;
	static bool IsPgFloat8Oid(Oid oid) noexcept;
	static bool IsPgNumericOid(Oid oid) noexcept;
	static bool IsPgOidTypeOid(Oid oid) noexcept;
	static bool IsPgBpcharOid(Oid oid) noexcept;
	static bool IsPgCharOid(Oid oid) noexcept;
	static bool IsPgNameOid(Oid oid) noexcept;
	static bool IsPgUuidOid(Oid oid) noexcept;
	static bool IsPgVarlenaStringOid(Oid oid) noexcept;

	static int CompareTextDefaultCollation(const char *a,
										   uint32_t alen,
										   const char *b,
										   uint32_t blen);

	static int CompareTextCollation(const char *a,
									uint32_t alen,
									const char *b,
									uint32_t blen,
									Oid collation_oid);

	static bool WindowKeyInRangeInterval(Oid key_type_oid,
										 int64_t val,
										 int64_t base,
										 const uint8_t interval_bytes[16],
										 bool sub,
										 bool less);

	static bool ConvertTextToDatum(const char *cstr,
								   const yaap::core::LogicalType &target_type,
								   int32 typmod,
								   Datum &out);

	static bool ConvertTextToDatumOid(const char *cstr,
									  Oid target_type,
									  int32 typmod,
									  Datum &out);

	static bool ValueToDatum(const yaap::core::Value &val,
							 Oid target_oid,
							 int32 target_typmod,
							 const yaap::core::TypeRegistry &reg,
							 Datum &out_datum,
							 bool &out_isnull);

	static bool ExtractConstantStringBytes(const char *cstr,
										   bool is_null,
										   Oid type_oid,
										   int32 typmod,
										   std::vector<char> &out_bytes);

	static yaap::core::LogicalType TryBindLogicalTypeFallback(
		Oid type_oid,
		int32 typmod,
		yaap::core::PhysicalType storage_phys,
		bool is_single_byte_char,
		bool is_decimal) noexcept;

	static yaap::core::PhysicalType ClassifyPgOidStorageType(
		Oid type_oid,
		int32 typmod,
		bool &out_is_single_byte_char,
		bool &out_is_decimal,
		bool &out_supported) noexcept;

	static Datum EncodeUInt8SlotDatum(const PgColumnCodecSpec &spec, uint8_t val);
	static Datum EncodeInt16SlotDatum(const PgColumnCodecSpec &spec, int16_t val);
	static Datum EncodeInt32SlotDatum(const PgColumnCodecSpec &spec, int32_t val);
	static Datum EncodeUInt32SlotDatum(const PgColumnCodecSpec &spec, uint32_t val);
	static Datum EncodeInt64SlotDatum(const PgColumnCodecSpec &spec, int64_t val);
	static Datum EncodeScaledInt64SlotDatum(const PgColumnCodecSpec &spec,
											int64_t val,
											int16_t scale_override = -1);
	static Datum EncodeWide128SlotDatum(const PgColumnCodecSpec &spec,
										yaap::core::NumericWideInt val,
										int16_t scale_override = -1);
	static Datum EncodeWideDecimalDatum(yaap::core::NumericWideInt val, int scale);
	static Datum EncodeTemporalDatum(const char *ptr, uint32_t len, bool is_interval);
	static Oid PgElementOidForArrayOid(Oid array_oid);
	static void LerpIntervalBytes(const char lo[16], const char hi[16], double prop, char out[16]);
	static bool EvalVarNumericStatAgg(VarNumericAggOp op,
									  yaap::core::PhysicalType input_phys,
									  int16_t input_scale,
									  uint8_t input_flags,
									  const void *const *ptrs,
									  const uint32_t *lens,
									  size_t count,
									  std::vector<char> &out_varlena_body);
	static void AddVarNumericPayloads(const char *lhs_ptr,
									  uint32_t lhs_len,
									  const char *rhs_ptr,
									  uint32_t rhs_len,
									  std::vector<char> &out_varlena_body);
	static void DivVarNumericPayloadByCount(const char *sum_ptr,
											uint32_t sum_len,
											int64_t count,
											std::vector<char> &out_varlena_body);
	static bool BuildArray1DBytes(Oid elem_oid,
								  int32_t elem_typmod,
								  yaap::core::PhysicalType elem_phys,
								  int16_t elem_scale,
								  uint8_t elem_flags,
								  const void *const *elem_ptrs,
								  const uint32_t *elem_lens,
								  const uint8_t *elem_nulls,
								  size_t n_elems,
								  std::vector<char> &out_varlena_body);
	static Datum EncodeFloat32SlotDatum(const PgColumnCodecSpec &spec, float val);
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

	static bool DatumToValue(Oid type_oid,
							 int32 typmod,
							 Oid collid,
							 Datum value,
							 bool is_null,
							 const yaap::core::TypeRegistry &const_reg,
							 yaap::core::TypeRegistry *mutable_reg,
							 yaap::core::Value &out_val,
							 std::string *out_err = nullptr,
							 const yaap::core::LogicalType *fixed_target_type = nullptr);
};
#endif

}  // namespace yaap::postgres
