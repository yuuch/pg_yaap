#pragma once

#include "types/decimal.hpp"
#include "types/logical_type.hpp"
#include "util/validity_mask.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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

protected:
	/* Storage of the per-vector property, see DecimalMayHaveSpecial(). */
	uint64_t *dec_chunk_mask_ = nullptr;
	uint64_t *dec_scratch_mask_ = nullptr;
	uint8_t dec_scratch_base_ = UINT8_MAX;

public:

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

	/*
	 * Per-vector property "this DECIMAL vector may hold a special NUMERIC value".
	 * False is a promise by the producer of the vector that it holds none; true
	 * (also the state of a freshly reset vector) means "unknown or some".  It is
	 * consulted only once the query has produced a special value
	 * (EvalCtx::decimal_special_seen), so both accessors are plain inline code:
	 * the hot DECIMAL kernels call them once per batch.  An arena that binds no
	 * masks reports "may" for every slot and ignores the promises.
	 */
	void BindDecimalSpecialMasks(uint64_t *chunk_mask_words,
								 uint64_t *scratch_mask_words,
								 uint8_t scratch_base) noexcept
	{
		dec_chunk_mask_ = chunk_mask_words;
		dec_scratch_mask_ = scratch_mask_words;
		dec_scratch_base_ = scratch_base;
	}

	bool DecimalMayHaveSpecial(uint8_t slot) const noexcept
	{
		if (slot >= dec_scratch_base_)
		{
			return dec_scratch_mask_ == nullptr ||
				   ((*dec_scratch_mask_ >> (slot - dec_scratch_base_)) & uint64_t{1}) != 0;
		}
		return dec_chunk_mask_ == nullptr ||
			   ((dec_chunk_mask_[slot >> 6] >> (slot & 63u)) & uint64_t{1}) != 0;
	}

	void SetDecimalMayHaveSpecial(uint8_t slot, bool may) noexcept
	{
		uint64_t *word = nullptr;
		unsigned shift = 0;
		if (slot >= dec_scratch_base_)
		{
			if (dec_scratch_mask_ == nullptr)
				return;
			word = dec_scratch_mask_;
			shift = static_cast<unsigned>(slot - dec_scratch_base_);
		}
		else
		{
			if (dec_chunk_mask_ == nullptr)
				return;
			word = dec_chunk_mask_ + (slot >> 6);
			shift = slot & 63u;
		}
		const uint64_t bit = uint64_t{1} << shift;
		*word = may ? (*word | bit) : (*word & ~bit);
	}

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

inline constexpr uint16_t kMaxMaskChunkRows = 2048;

struct MaskFrame {
	uint16_t remaining[kMaxMaskChunkRows];
	uint16_t taken[kMaxMaskChunkRows];
	uint16_t remaining_count = 0;
	uint16_t taken_count = 0;
	const uint16_t *parent_override = nullptr;
	uint16_t parent_count = 0;
	bool parent_partial = false;
	uint8_t out_slot = 0;
};

struct MaskFramePool {
	std::vector<std::unique_ptr<MaskFrame>> frames;
	size_t depth = 0;

	MaskFrame *Push()
	{
		if (depth >= frames.size())
			frames.emplace_back(std::make_unique<MaskFrame>());
		return frames[depth++].get();
	}

	MaskFrame *Top(size_t base_depth) const noexcept
	{
		return (depth > base_depth) ? frames[depth - 1].get() : nullptr;
	}

	void Pop(size_t base_depth) noexcept
	{
		if (depth > base_depth)
			--depth;
	}

	void ResetDepth(size_t base_depth) noexcept
	{
		depth = base_depth;
	}
};

struct EvalCtx {
	void *host_scratch_context = nullptr;
	void *host_exec_state = nullptr;
	MaskFramePool *mask_frame_pool = nullptr;
	const uint16_t *active_rows_override = nullptr;
	uint16_t active_count_override = 0;
	bool partial_selection = false;
	/*
	 * True once the query has produced a special NUMERIC value (-Infinity,
	 * Infinity, NaN); see decimal_special::Seen().  While it is false the DECIMAL
	 * kernels know that no vector holds one and skip their special-value paths.
	 * The executor sets it at entry; a kernel that produces one sets it for the
	 * steps after it.  The default is the conservative value for kernels that are
	 * called directly.
	 */
	bool decimal_special_seen = true;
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
