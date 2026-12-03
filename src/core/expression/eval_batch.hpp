#pragma once

#include "types/decimal.hpp"
#include "types/logical_type.hpp"
#include "util/validity_mask.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace yaap::core {

struct EvalStringRef {
	uint32_t len = 0;
	uint32_t offset = 0;
	uint64_t prefix = 0;
};

static_assert(sizeof(EvalStringRef) == 16, "EvalStringRef must match VecStringRef 16-byte layout");
inline constexpr uint32_t kEvalStringInlineOffset = UINT32_MAX;

inline bool
EvalStringIsInline(const EvalStringRef &ref) noexcept
{
	return ref.len > 0 && ref.len <= 8 && ref.offset == kEvalStringInlineOffset;
}

inline const char *
EvalStringDataPtr(const EvalStringRef &ref, const char *arena_base) noexcept
{
	if (ref.len == 0)
		return "";
	if (EvalStringIsInline(ref))
		return reinterpret_cast<const char *>(&ref.prefix);
	if (arena_base == nullptr)
		return nullptr;
	return arena_base + ref.offset;
}

enum class CoreErrorCode : uint8_t {
	INTERNAL = 0,
	DIVISION_BY_ZERO = 1,
	NUMERIC_OUT_OF_RANGE = 2,
	INVALID_TEXT_REPRESENTATION = 3,
};

class CoreEvalError : public std::runtime_error {
public:
	CoreEvalError(CoreErrorCode code, const std::string &msg, int host_sqlstate = 0)
		: std::runtime_error(msg), code_(code), host_sqlstate_(host_sqlstate) {}
	CoreErrorCode code() const noexcept { return code_; }
	int host_sqlstate() const noexcept { return host_sqlstate_; }

private:
	CoreErrorCode code_;
	int host_sqlstate_ = 0;
};

class EvalBatchArena {
public:
	virtual ~EvalBatchArena() = default;

	virtual EvalStringRef StoreStringBytes(const char *data, uint32_t len) = 0;
	virtual const char *StringArenaData() const noexcept = 0;
	virtual char *ReserveStringArena(uint32_t min_extra,
									 uint32_t &out_offset,
									 uint32_t &out_avail) = 0;
	virtual void TruncateStringArena(uint32_t used_size) noexcept = 0;

	virtual uint8_t *EnsureUInt8Slot(uint8_t slot) = 0;
	virtual int16_t *EnsureInt16Slot(uint8_t slot) = 0;
	virtual int32_t *EnsureInt32Slot(uint8_t slot) = 0;
	virtual uint32_t *EnsureUInt32Slot(uint8_t slot) = 0;
	virtual int64_t *EnsureInt64Slot(uint8_t slot) = 0;
	virtual NumericWideInt *EnsureInt128Slot(uint8_t slot) = 0;
	virtual float *EnsureFloat32Slot(uint8_t slot) = 0;
	virtual double *EnsureDoubleSlot(uint8_t slot) = 0;
	virtual EvalStringRef *EnsureStringSlot(uint8_t slot) = 0;
	virtual EvalValidityMask *EnsureValiditySlot(uint8_t slot) = 0;

	virtual const uint8_t *TryUInt8Slot(uint8_t slot) const noexcept = 0;
	virtual const int16_t *TryInt16Slot(uint8_t slot) const noexcept = 0;
	virtual const int32_t *TryInt32Slot(uint8_t slot) const noexcept = 0;
	virtual const uint32_t *TryUInt32Slot(uint8_t slot) const noexcept = 0;
	virtual const int64_t *TryInt64Slot(uint8_t slot) const noexcept = 0;
	virtual const NumericWideInt *TryInt128Slot(uint8_t slot) const noexcept = 0;
	virtual const float *TryFloat32Slot(uint8_t slot) const noexcept = 0;
	virtual const double *TryDoubleSlot(uint8_t slot) const noexcept = 0;
	virtual const EvalStringRef *TryStringSlot(uint8_t slot) const noexcept = 0;
	virtual const EvalValidityMask *TryValiditySlot(uint8_t slot) const noexcept = 0;

	virtual bool IsConstant(uint8_t slot) const noexcept = 0;
	virtual void ClearConstant(uint8_t slot) = 0;
	virtual void MaterializeConstant(uint8_t slot) = 0;
	virtual bool ConstantIsNull(uint8_t slot) const noexcept = 0;
	virtual PhysicalType ConstantBankType(uint8_t slot) const noexcept = 0;
	virtual uint8_t ConstantUInt8(uint8_t slot) const noexcept = 0;
	virtual int16_t ConstantInt16(uint8_t slot) const noexcept = 0;
	virtual int32_t ConstantInt32(uint8_t slot) const noexcept = 0;
	virtual uint32_t ConstantUInt32(uint8_t slot) const noexcept = 0;
	virtual int64_t ConstantInt64(uint8_t slot) const noexcept = 0;
	virtual NumericWideInt ConstantInt128(uint8_t slot) const noexcept = 0;
	virtual float ConstantFloat32(uint8_t slot) const noexcept = 0;
	virtual double ConstantDouble(uint8_t slot) const noexcept = 0;
	virtual EvalStringRef ConstantString(uint8_t slot) const noexcept = 0;

	virtual void SetNullConstant(uint8_t slot, PhysicalType bank_type) = 0;
	virtual void SetUInt8Constant(uint8_t slot, uint8_t val, bool is_null) = 0;
	virtual void SetInt16Constant(uint8_t slot, int16_t val, bool is_null) = 0;
	virtual void SetInt32Constant(uint8_t slot, int32_t val, bool is_null) = 0;
	virtual void SetUInt32Constant(uint8_t slot, uint32_t val, bool is_null) = 0;
	virtual void SetInt64Constant(uint8_t slot, int64_t val, bool is_null) = 0;
	virtual void SetInt128Constant(uint8_t slot, NumericWideInt val, bool is_null) = 0;
	virtual void SetFloat32Constant(uint8_t slot, float val, bool is_null) = 0;
	virtual void SetDoubleConstant(uint8_t slot, double val, bool is_null) = 0;
	virtual void SetStringConstant(uint8_t slot, const char *ptr, uint32_t len, bool is_null) = 0;
	virtual void CopyConstantSlot(uint8_t dst_slot, uint8_t src_slot) = 0;

	virtual bool HasDictionary(uint8_t slot) const noexcept = 0;
	virtual uint8_t DictionarySourceSlot(uint8_t slot) const noexcept = 0;
	virtual const uint16_t *DictionaryIndices(uint8_t slot) const noexcept = 0;
	virtual void MaterializeDictionary(uint8_t slot) = 0;
	virtual void SetDictionary(uint8_t slot,
							   PhysicalType bank_type,
							   uint8_t source_slot,
							   const uint16_t *indices,
							   uint16_t logical_count) = 0;
};

struct EvalCtx {
	void *host_scratch_context = nullptr;
	void *host_exec_state = nullptr;
	const uint16_t *active_rows_override = nullptr;
	uint16_t active_count_override = 0;
	bool partial_selection = false;
};

struct EvalBatch {
	uint16_t physical_count = 0;
	bool has_selection = false;
	const uint16_t *sel_rows = nullptr;
	uint16_t sel_count = 0;
	EvalBatchArena *arena = nullptr;

	inline bool HasMask(const EvalCtx &ctx) const noexcept
	{
		return ctx.active_rows_override != nullptr || has_selection;
	}

	inline bool IsDenseFlat(const EvalCtx &ctx) const noexcept
	{
		return ctx.active_rows_override == nullptr && !has_selection;
	}

	inline bool IsDenseForArithmetic(const EvalCtx &ctx) const noexcept
	{
		if (ctx.active_rows_override != nullptr)
			return false;
		if (!has_selection)
			return true;
		if (sel_count == 0)
			return false;
		return static_cast<uint32_t>(sel_count) * 4u >=
			   static_cast<uint32_t>(physical_count);
	}

	inline uint16_t ActiveCount(const EvalCtx &ctx) const noexcept
	{
		if (ctx.active_rows_override != nullptr)
			return ctx.active_count_override;
		return has_selection ? sel_count : physical_count;
	}

	template <typename Fn>
	inline void ForEachActiveRow(const EvalCtx &ctx, Fn &&fn) const
	{
		if (ctx.active_rows_override != nullptr)
		{
			const uint16_t n = ctx.active_count_override;
			const uint16_t *__restrict rows = ctx.active_rows_override;
			for (uint16_t i = 0; i < n; ++i)
				fn(rows[i]);
			return;
		}
		if (!has_selection)
		{
			const uint16_t n = physical_count;
			for (uint16_t row = 0; row < n; ++row)
				fn(row);
			return;
		}
		const uint16_t n = sel_count;
		const uint16_t *__restrict rows = sel_rows;
		for (uint16_t i = 0; i < n; ++i)
			fn(rows[i]);
	}

	inline const char *GetStringPtr(const EvalStringRef &ref) const noexcept
	{
		return EvalStringDataPtr(ref, arena != nullptr ? arena->StringArenaData() : nullptr);
	}
};

}  // namespace yaap::core
