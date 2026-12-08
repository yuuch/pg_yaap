#pragma once

#include "../vector/data_chunk.hpp"
#include "types/decimal.hpp"
#include "types/logical_type.hpp"
#include "util/validity_mask.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace yaap::core {

using EvalStringRef = VecStringRef;
static_assert(sizeof(EvalStringRef) == 16, "EvalStringRef must match VecStringRef 16-byte layout");
inline constexpr uint32_t kEvalStringInlineOffset = kVecStringInlineOffset;

inline bool
EvalStringIsInline(const EvalStringRef &ref) noexcept
{
	return VecStringRefIsInline(ref);
}

inline const char *
EvalStringDataPtr(const EvalStringRef &ref, const char *arena_base) noexcept
{
	return VecStringRefDataPtr(ref, arena_base);
}

inline constexpr uint16_t kExprMaxChunkSlots = kDataChunkMaxSlots;
inline constexpr uint16_t kExprScratchSlotBase = kDataChunkMaxSlots;
inline constexpr uint16_t kExprScratchSlotCount = 64;

enum class CoreErrorCode : uint8_t {
	INTERNAL = 0,
	DIVISION_BY_ZERO = 1,
	NUMERIC_OUT_OF_RANGE = 2,
	INVALID_TEXT_REPRESENTATION = 3,
	INVALID_ESCAPE_SEQUENCE = 4,
};

class CoreEvalError : public std::runtime_error {
public:
	CoreEvalError(CoreErrorCode code, const std::string &msg, int host_sqlstate = 0)
		: std::runtime_error(msg), code_(code), host_sqlstate_(host_sqlstate) {}
	CoreEvalError(CoreErrorCode code, const char *msg, int host_sqlstate = 0)
		: std::runtime_error(msg != nullptr ? msg : ""), code_(code), host_sqlstate_(host_sqlstate) {}
	CoreErrorCode code() const noexcept { return code_; }
	int host_sqlstate() const noexcept { return host_sqlstate_; }

private:
	CoreErrorCode code_;
	int host_sqlstate_ = 0;
};

[[noreturn]] void ThrowCoreEvalError(CoreErrorCode code, const char *msg, int host_sqlstate = 0);

inline constexpr uint16_t kMaxMaskChunkRows = kDefaultChunkCapacity;

struct MaskFrame : public CoreHostObject {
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
	CoreHostVector<std::unique_ptr<MaskFrame>> frames;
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

struct ExprScratchBank {
	static constexpr uint16_t kScratchSlotBase = kExprScratchSlotBase;
	static constexpr uint16_t kScratchSlotCount = kExprScratchSlotCount;
	static constexpr uint16_t kSlotCapacity = kDefaultChunkCapacity;

	uint8_t *scratch_u8[kScratchSlotCount]{};
	int16_t *scratch_i16[kScratchSlotCount]{};
	int32_t *scratch_i32[kScratchSlotCount]{};
	uint32_t *scratch_u32[kScratchSlotCount]{};
	int64_t *scratch_i64[kScratchSlotCount]{};
	NumericWideInt *scratch_i128[kScratchSlotCount]{};
	float *scratch_f32[kScratchSlotCount]{};
	double *scratch_f64[kScratchSlotCount]{};
	EvalStringRef *scratch_str[kScratchSlotCount]{};
	EvalValidityMask *scratch_validity[kScratchSlotCount]{};

	uint64_t scratch_const_mask = 0;
	uint64_t scratch_validity_dirty_mask = 0;
	/* Scratch DECIMAL vectors that may hold a special NUMERIC value (bit set):
	 * all of them until the kernel that writes one promises otherwise. */
	uint64_t dec_special_mask = ~uint64_t{0};
	VecConstantSlot scratch_const[kScratchSlotCount]{};
	MaskFramePool mask_frame_pool;

	const ChunkAllocatorOps *alloc_ops = nullptr;
	void *alloc_context = nullptr;
	bool owns_buffers = true;

	ExprScratchBank() = default;
	ExprScratchBank(const ExprScratchBank &) = delete;
	ExprScratchBank &operator=(const ExprScratchBank &) = delete;
	~ExprScratchBank() { Destroy(); }

	void Init(const ChunkAllocatorOps *ops, void *context, bool own_buffers) noexcept
	{
		Destroy();
		alloc_ops = ops;
		alloc_context = context;
		owns_buffers = own_buffers;
		dec_special_mask = ~uint64_t{0};
	}

	void ResetEphemeralState() noexcept
	{
		scratch_const_mask = 0;
		mask_frame_pool.depth = 0;
		uint64_t dirty = scratch_validity_dirty_mask;
		scratch_validity_dirty_mask = 0;
		while (dirty != 0)
		{
			const unsigned idx = static_cast<unsigned>(__builtin_ctzll(dirty));
			dirty &= (dirty - 1);
			if (scratch_validity[idx] != nullptr)
				scratch_validity[idx]->set_all_valid();
		}
	}

	void Destroy() noexcept
	{
		if (owns_buffers && alloc_ops != nullptr)
		{
			auto free_arr = [&](auto *arr) {
				for (uint16_t i = 0; i < kScratchSlotCount; ++i)
				{
					if (arr[i] != nullptr)
					{
						alloc_ops->free_ptr(alloc_context, arr[i]);
						arr[i] = nullptr;
					}
				}
			};
			free_arr(scratch_u8);
			free_arr(scratch_i16);
			free_arr(scratch_i32);
			free_arr(scratch_u32);
			free_arr(scratch_i64);
			free_arr(scratch_i128);
			free_arr(scratch_f32);
			free_arr(scratch_f64);
			free_arr(scratch_str);
			free_arr(scratch_validity);
		}
		else
		{
			std::memset(scratch_u8, 0, sizeof(scratch_u8));
			std::memset(scratch_i16, 0, sizeof(scratch_i16));
			std::memset(scratch_i32, 0, sizeof(scratch_i32));
			std::memset(scratch_u32, 0, sizeof(scratch_u32));
			std::memset(scratch_i64, 0, sizeof(scratch_i64));
			std::memset(scratch_i128, 0, sizeof(scratch_i128));
			std::memset(scratch_f32, 0, sizeof(scratch_f32));
			std::memset(scratch_f64, 0, sizeof(scratch_f64));
			std::memset(scratch_str, 0, sizeof(scratch_str));
			std::memset(scratch_validity, 0, sizeof(scratch_validity));
		}
		scratch_const_mask = 0;
		scratch_validity_dirty_mask = 0;
		dec_special_mask = ~uint64_t{0};
		for (auto &c : scratch_const)
			c = VecConstantSlot{};
		mask_frame_pool.depth = 0;
		mask_frame_pool.frames.clear();
		alloc_ops = nullptr;
		alloc_context = nullptr;
		owns_buffers = true;
	}

	template <typename T>
	T *AllocArray()
	{
		EnsureAllocator();
		const size_t align =
			std::max<size_t>(kVectorSimdAlignment, std::max<size_t>(alignof(T), alignof(void *)));
		return static_cast<T *>(
			alloc_ops->alloc_aligned(alloc_context, sizeof(T) * kSlotCapacity, align, true));
	}

	EvalValidityMask *AllocValidityMask()
	{
		EnsureAllocator();
		const size_t align = std::max<size_t>(alignof(EvalValidityMask), alignof(void *));
		void *raw = alloc_ops->alloc_aligned(alloc_context, sizeof(EvalValidityMask), align, false);
		return new (raw) EvalValidityMask();
	}

private:
	void EnsureAllocator() noexcept
	{
		if (alloc_ops == nullptr)
		{
			alloc_ops = GetDefaultChunkAllocatorOps();
			if (alloc_context == nullptr)
				alloc_context = alloc_ops->capture_context();
		}
	}
};

class EvalBatchArena {
public:
	EvalBatchArena() noexcept = default;
	explicit EvalBatchArena(DataChunk<kDefaultChunkCapacity> &chunk,
							ExprScratchBank *scratch = nullptr) noexcept
		: chunk_(&chunk),
		  scratch_(scratch)
	{
	}

	inline EvalStringRef StoreStringBytes(const char *data, uint32_t len)
	{
		return chunk_->store_string_bytes(data, len);
	}

	inline const char *StringArenaData() const noexcept
	{
		return chunk_->string_arena.empty() ? nullptr : chunk_->string_arena.data();
	}

	inline char *ReserveStringArena(uint32_t min_extra,
									uint32_t &out_offset,
									uint32_t &out_avail)
	{
		const size_t cur = chunk_->string_arena.size();
		out_offset = static_cast<uint32_t>(cur);
		const size_t needed = cur + static_cast<size_t>(min_extra);
		const size_t cur_cap = chunk_->string_arena.capacity();
		const size_t target = (needed <= cur_cap)
			? cur_cap
			: std::max<size_t>(needed, cur_cap * 2 + 4096);
		chunk_->string_arena.resize(target);
		out_avail = static_cast<uint32_t>(chunk_->string_arena.size() - cur);
		return chunk_->string_arena.data() + cur;
	}

	inline void TruncateStringArena(uint32_t used_size) noexcept
	{
		if (used_size <= chunk_->string_arena.size())
			chunk_->string_arena.resize(used_size);
	}

	inline uint8_t *EnsureUInt8Slot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->uint8_columns,
							   scratch_ != nullptr ? scratch_->scratch_u8 : nullptr);
	}

	inline int16_t *EnsureInt16Slot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->int16_columns,
							   scratch_ != nullptr ? scratch_->scratch_i16 : nullptr);
	}

	inline int32_t *EnsureInt32Slot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->int32_columns,
							   scratch_ != nullptr ? scratch_->scratch_i32 : nullptr);
	}

	inline uint32_t *EnsureUInt32Slot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->uint32_columns,
							   scratch_ != nullptr ? scratch_->scratch_u32 : nullptr);
	}

	inline int64_t *EnsureInt64Slot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->int64_columns,
							   scratch_ != nullptr ? scratch_->scratch_i64 : nullptr);
	}

	inline NumericWideInt *EnsureInt128Slot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->int128_columns,
							   scratch_ != nullptr ? scratch_->scratch_i128 : nullptr);
	}

	inline float *EnsureFloat32Slot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->float32_columns,
							   scratch_ != nullptr ? scratch_->scratch_f32 : nullptr);
	}

	inline double *EnsureDoubleSlot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->double_columns,
							   scratch_ != nullptr ? scratch_->scratch_f64 : nullptr);
	}

	inline EvalStringRef *EnsureStringSlot(uint8_t slot)
	{
		return EnsureTypedSlot(slot, chunk_->string_columns,
							   scratch_ != nullptr ? scratch_->scratch_str : nullptr);
	}

	inline EvalValidityMask *EnsureValiditySlot(uint8_t slot)
	{
		if (slot < kDataChunkMaxSlots)
			return &chunk_->validity(slot);
		assert(scratch_ != nullptr);
		const uint16_t idx = ScratchIdx(slot);
		if (scratch_->scratch_validity[idx] == nullptr)
			scratch_->scratch_validity[idx] = scratch_->AllocValidityMask();
		scratch_->scratch_validity_dirty_mask |= (uint64_t{1} << idx);
		return scratch_->scratch_validity[idx];
	}

	inline const uint8_t *TryUInt8Slot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->uint8_columns,
							scratch_ != nullptr ? scratch_->scratch_u8 : nullptr);
	}

	inline const int16_t *TryInt16Slot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->int16_columns,
							scratch_ != nullptr ? scratch_->scratch_i16 : nullptr);
	}

	inline const int32_t *TryInt32Slot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->int32_columns,
							scratch_ != nullptr ? scratch_->scratch_i32 : nullptr);
	}

	inline const uint32_t *TryUInt32Slot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->uint32_columns,
							scratch_ != nullptr ? scratch_->scratch_u32 : nullptr);
	}

	inline const int64_t *TryInt64Slot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->int64_columns,
							scratch_ != nullptr ? scratch_->scratch_i64 : nullptr);
	}

	inline const NumericWideInt *TryInt128Slot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->int128_columns,
							scratch_ != nullptr ? scratch_->scratch_i128 : nullptr);
	}

	inline const float *TryFloat32Slot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->float32_columns,
							scratch_ != nullptr ? scratch_->scratch_f32 : nullptr);
	}

	inline const double *TryDoubleSlot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->double_columns,
							scratch_ != nullptr ? scratch_->scratch_f64 : nullptr);
	}

	inline const EvalStringRef *TryStringSlot(uint8_t slot) const noexcept
	{
		return TryTypedSlot(slot, chunk_->string_columns,
							scratch_ != nullptr ? scratch_->scratch_str : nullptr);
	}

	inline const EvalValidityMask *TryValiditySlot(uint8_t slot) const noexcept
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_->validity_masks.try_get(slot);
		if (scratch_ == nullptr)
			return nullptr;
		return scratch_->scratch_validity[ScratchIdx(slot)];
	}

	inline bool IsConstant(uint8_t slot) const noexcept
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_->is_constant(slot);
		if (scratch_ == nullptr)
			return false;
		const uint16_t idx = ScratchIdx(slot);
		return (scratch_->scratch_const_mask & (uint64_t{1} << idx)) != 0;
	}

	inline void ClearConstant(uint8_t slot)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->clear_constant(slot);
			return;
		}
		assert(scratch_ != nullptr);
		const uint16_t idx = ScratchIdx(slot);
		scratch_->scratch_const_mask &= ~(uint64_t{1} << idx);
		scratch_->scratch_const[idx] = VecConstantSlot{};
	}

	void MaterializeConstant(uint8_t slot)
	{
		if (!IsConstant(slot))
			return;
		const uint16_t n = chunk_->count;
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->materialize_constant_slot(slot, n);
			return;
		}
		assert(scratch_ != nullptr);
		const uint16_t idx = ScratchIdx(slot);
		const VecConstantSlot sc = scratch_->scratch_const[idx];
		ClearConstant(slot);

		if (sc.is_null)
			EnsureValiditySlot(slot)->set_all_null(n);
		else if (scratch_->scratch_validity[idx] != nullptr)
			scratch_->scratch_validity[idx]->set_all_valid();

		switch (CanonicalBankType(sc.kind))
		{
			case PhysicalType::INT8:    FillScratchConst(EnsureUInt8Slot(slot), sc.val.u8, n); break;
			case PhysicalType::INT16:   FillScratchConst(EnsureInt16Slot(slot), sc.val.i16, n); break;
			case PhysicalType::INT32:   FillScratchConst(EnsureInt32Slot(slot), sc.val.i32, n); break;
			case PhysicalType::UINT32:  FillScratchConst(EnsureUInt32Slot(slot), sc.val.u32, n); break;
			case PhysicalType::INT64:   FillScratchConst(EnsureInt64Slot(slot), sc.val.i64, n); break;
			case PhysicalType::INT128:  FillScratchConst(EnsureInt128Slot(slot), sc.val.i128, n); break;
			case PhysicalType::FLOAT32: FillScratchConst(EnsureFloat32Slot(slot), sc.val.f32, n); break;
			case PhysicalType::FLOAT64: FillScratchConst(EnsureDoubleSlot(slot), sc.val.f64, n); break;
			case PhysicalType::STRING:  FillScratchConst(EnsureStringSlot(slot), sc.val.str, n); break;
			default:
				break;
		}
	}

	inline bool ConstantIsNull(uint8_t slot) const noexcept
	{
		return ConstSlotRef(slot).is_null;
	}

	inline PhysicalType ConstantBankType(uint8_t slot) const noexcept
	{
		return CanonicalBankType(ConstSlotRef(slot).kind);
	}

	inline uint8_t ConstantUInt8(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.u8; }
	inline int16_t ConstantInt16(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.i16; }
	inline int32_t ConstantInt32(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.i32; }
	inline uint32_t ConstantUInt32(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.u32; }
	inline int64_t ConstantInt64(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.i64; }
	inline NumericWideInt ConstantInt128(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.i128; }
	inline float ConstantFloat32(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.f32; }
	inline double ConstantDouble(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.f64; }
	inline EvalStringRef ConstantString(uint8_t slot) const noexcept { return ConstSlotRef(slot).val.str; }

	inline void SetNullConstant(uint8_t slot, PhysicalType bank_type)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_null_constant(slot, bank_type);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = CanonicalBankType(bank_type);
		cs.is_null = true;
		SetScratchConst(slot, cs);
	}

	inline void SetUInt8Constant(uint8_t slot, uint8_t val, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_uint8_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT8;
		cs.is_null = is_null;
		cs.val.u8 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	inline void SetInt16Constant(uint8_t slot, int16_t val, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_int16_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT16;
		cs.is_null = is_null;
		cs.val.i16 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	inline void SetInt32Constant(uint8_t slot, int32_t val, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_int32_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT32;
		cs.is_null = is_null;
		cs.val.i32 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	inline void SetUInt32Constant(uint8_t slot, uint32_t val, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_uint32_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::UINT32;
		cs.is_null = is_null;
		cs.val.u32 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	inline void SetInt64Constant(uint8_t slot, int64_t val, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_int64_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT64;
		cs.is_null = is_null;
		cs.val.i64 = is_null ? 0 : val;
		SetScratchConst(slot, cs);
	}

	inline void SetInt128Constant(uint8_t slot, NumericWideInt val, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_int128_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::INT128;
		cs.is_null = is_null;
		cs.val.i128 = is_null ? WideIntFromInt64(0) : val;
		SetScratchConst(slot, cs);
	}

	inline void SetFloat32Constant(uint8_t slot, float val, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_float32_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::FLOAT32;
		cs.is_null = is_null;
		cs.val.f32 = is_null ? 0.0f : val;
		SetScratchConst(slot, cs);
	}

	inline void SetDoubleConstant(uint8_t slot, double val, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_double_constant(slot, val, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::FLOAT64;
		cs.is_null = is_null;
		cs.val.f64 = is_null ? 0.0 : val;
		SetScratchConst(slot, cs);
	}

	inline void SetStringConstant(uint8_t slot, const char *ptr, uint32_t len, bool is_null)
	{
		if (slot < kDataChunkMaxSlots)
		{
			chunk_->set_string_constant(slot, ptr, len, is_null);
			return;
		}
		VecConstantSlot cs{};
		cs.kind = PhysicalType::STRING;
		cs.is_null = is_null;
		cs.val.str = is_null ? VecStringRef{0, 0, 0} : StoreStringBytes(ptr, len);
		SetScratchConst(slot, cs);
	}

	inline void CopyConstantSlot(uint8_t dst_slot, uint8_t src_slot)
	{
		if (dst_slot == src_slot)
			return;
		if (dst_slot < kDataChunkMaxSlots && src_slot < kDataChunkMaxSlots)
		{
			chunk_->copy_constant_slot(dst_slot, src_slot);
			return;
		}
		const VecConstantSlot &sc = ConstSlotRef(src_slot);
		if (dst_slot < kDataChunkMaxSlots)
		{
			chunk_->clear_dictionary(dst_slot);
			chunk_->constants[dst_slot] = sc;
			chunk_->set_constant_bit(dst_slot);
			SetDecimalMayHaveSpecial(dst_slot, DecimalMayHaveSpecial(src_slot));
			return;
		}
		SetScratchConst(dst_slot, sc);
		SetDecimalMayHaveSpecial(dst_slot, DecimalMayHaveSpecial(src_slot));
	}

	/*
	 * Per-vector property "this DECIMAL vector may hold a special NUMERIC value".
	 * False is a promise by the producer of the vector that it holds none; true
	 * (also the state of a freshly reset vector) means "unknown or some".  It is
	 * consulted only once the query has produced a special value
	 * (EvalCtx::decimal_special_seen), so both accessors are plain inline code:
	 * the hot DECIMAL kernels call them once per batch.
	 */
	inline bool DecimalMayHaveSpecial(uint8_t slot) const noexcept
	{
		if (slot >= kExprScratchSlotBase)
		{
			return scratch_ == nullptr ||
				   ((scratch_->dec_special_mask >> (slot - kExprScratchSlotBase)) & uint64_t{1}) != 0;
		}
		return chunk_->has_dec_special_bit(slot);
	}

	inline void SetDecimalMayHaveSpecial(uint8_t slot, bool may) noexcept
	{
		if (slot >= kExprScratchSlotBase)
		{
			if (scratch_ == nullptr)
				return;
			const uint64_t bit = uint64_t{1} << static_cast<unsigned>(slot - kExprScratchSlotBase);
			scratch_->dec_special_mask =
				may ? (scratch_->dec_special_mask | bit) : (scratch_->dec_special_mask & ~bit);
			return;
		}
		if (may)
			chunk_->set_dec_may_have_special(slot);
		else
			chunk_->clear_dec_special_bit(slot);
	}

	inline bool HasDictionary(uint8_t slot) const noexcept
	{
		return slot < kDataChunkMaxSlots && chunk_->has_dictionary(slot);
	}

	inline uint8_t DictionarySourceSlot(uint8_t slot) const noexcept
	{
		return slot < kDataChunkMaxSlots ? chunk_->dictionary_source_slot(slot) : slot;
	}

	inline const uint16_t *DictionaryIndices(uint8_t slot) const noexcept
	{
		return slot < kDataChunkMaxSlots ? chunk_->dictionary_indices(slot) : nullptr;
	}

	inline void MaterializeDictionary(uint8_t slot)
	{
		if (slot < kDataChunkMaxSlots)
			chunk_->materialize_dictionary_slot(slot, chunk_->count);
	}

	void SetDictionary(uint8_t slot,
					   PhysicalType bank_type,
					   uint8_t source_slot,
					   const uint16_t *indices,
					   uint16_t logical_count)
	{
		if (slot < kDataChunkMaxSlots && source_slot < kDataChunkMaxSlots)
		{
			chunk_->set_dictionary(slot, bank_type, source_slot, indices, logical_count);
			return;
		}

		/* Scatter into flat storage when either side is in scratch slots. */
		ClearConstant(slot);
		SetDecimalMayHaveSpecial(slot, DecimalMayHaveSpecial(source_slot));
		const EvalValidityMask *src_vm = TryValiditySlot(source_slot);
		const bool has_src_nulls = (src_vm != nullptr && !src_vm->all_valid);
		if (!has_src_nulls)
		{
			EvalValidityMask *dst_vm = (slot < kDataChunkMaxSlots)
				? chunk_->validity_masks.try_get(slot)
				: (scratch_ != nullptr ? scratch_->scratch_validity[ScratchIdx(slot)] : nullptr);
			if (dst_vm != nullptr)
				dst_vm->set_all_valid();
		}
		EvalValidityMask tmp_vm;
		switch (CanonicalBankType(bank_type))
		{
			case PhysicalType::INT8:
				ScatterDictBank(EnsureUInt8Slot(source_slot), EnsureUInt8Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::INT16:
				ScatterDictBank(EnsureInt16Slot(source_slot), EnsureInt16Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::INT32:
				ScatterDictBank(EnsureInt32Slot(source_slot), EnsureInt32Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::UINT32:
				ScatterDictBank(EnsureUInt32Slot(source_slot), EnsureUInt32Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::INT64:
				ScatterDictBank(EnsureInt64Slot(source_slot), EnsureInt64Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::INT128:
				ScatterDictBank(EnsureInt128Slot(source_slot), EnsureInt128Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::FLOAT32:
				ScatterDictBank(EnsureFloat32Slot(source_slot), EnsureFloat32Slot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::FLOAT64:
				ScatterDictBank(EnsureDoubleSlot(source_slot), EnsureDoubleSlot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			case PhysicalType::STRING:
				ScatterDictBank(EnsureStringSlot(source_slot), EnsureStringSlot(slot),
					indices, logical_count, has_src_nulls, src_vm, tmp_vm);
				break;
			default:
				ThrowCoreEvalError(CoreErrorCode::INTERNAL,
								   "unsupported bank_type in SetDictionary");
		}
		if (has_src_nulls)
		{
			if (!tmp_vm.all_valid)
			{
				EnsureValiditySlot(slot)->copy_from(tmp_vm, logical_count);
			}
			else
			{
				EvalValidityMask *dst_vm = (slot < kDataChunkMaxSlots)
					? chunk_->validity_masks.try_get(slot)
					: (scratch_ != nullptr ? scratch_->scratch_validity[ScratchIdx(slot)] : nullptr);
				if (dst_vm != nullptr)
					dst_vm->set_all_valid();
			}
		}
	}

private:
	template <typename T>
	inline T *EnsureTypedSlot(uint8_t slot,
							  DataChunkColumnBank<T, kDefaultChunkCapacity> &chunk_bank,
							  T **scratch_arr)
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_bank[slot];
		assert(scratch_ != nullptr && scratch_arr != nullptr);
		const uint16_t idx = ScratchIdx(slot);
		if (scratch_arr[idx] == nullptr)
			scratch_arr[idx] = scratch_->AllocArray<T>();
		return scratch_arr[idx];
	}

	template <typename T>
	inline const T *TryTypedSlot(uint8_t slot,
								   const DataChunkColumnBank<T, kDefaultChunkCapacity> &chunk_bank,
								   T *const *scratch_arr) const noexcept
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_bank.try_get(slot);
		if (scratch_ == nullptr || scratch_arr == nullptr)
			return nullptr;
		return scratch_arr[ScratchIdx(slot)];
	}

	inline const VecConstantSlot &ConstSlotRef(uint8_t slot) const noexcept
	{
		if (slot < kDataChunkMaxSlots)
			return chunk_->constants[slot];
		assert(scratch_ != nullptr);
		return scratch_->scratch_const[ScratchIdx(slot)];
	}

	inline void SetScratchConst(uint8_t slot, const VecConstantSlot &cs) noexcept
	{
		assert(scratch_ != nullptr);
		const uint16_t idx = ScratchIdx(slot);
		scratch_->scratch_const_mask |= (uint64_t{1} << idx);
		scratch_->scratch_const[idx] = cs;
		const PhysicalType kind = CanonicalBankType(cs.kind);
		const bool may = !cs.is_null &&
						 ((kind == PhysicalType::INT64 &&
						   IsDecimalSpecial(cs.val.i64)) ||
						  (kind == PhysicalType::INT128 &&
						   IsDecimalSpecial(cs.val.i128)));
		SetDecimalMayHaveSpecial(slot, may);
	}

	template <typename T>
	static void FillScratchConst(T *dst, T val, uint16_t n) noexcept
	{
		for (uint16_t r = 0; r < n; ++r)
			dst[r] = val;
	}

	template <typename T>
	static void ScatterDictBank(const T *src,
								T *dst,
								const uint16_t *indices,
								uint16_t logical_count,
								bool has_src_nulls,
								const EvalValidityMask *src_vm,
								EvalValidityMask &tmp_vm) noexcept
	{
		for (uint16_t r = 0; r < logical_count; ++r)
		{
			const uint16_t src_r = indices[r];
			if (has_src_nulls && src_vm->row_is_null(src_r))
				tmp_vm.set_null(r);
			else
				dst[r] = src[src_r];
		}
	}

	static inline uint16_t ScratchIdx(uint8_t slot) noexcept
	{
		assert(slot >= kExprScratchSlotBase);
		const uint16_t idx = static_cast<uint16_t>(slot - kExprScratchSlotBase);
		assert(idx < kExprScratchSlotCount);
		return idx;
	}

	DataChunk<kDefaultChunkCapacity> *chunk_ = nullptr;
	ExprScratchBank *scratch_ = nullptr;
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
