#pragma once

#include "vector/data_chunk.hpp"
#include "types/decimal.hpp"
#include "types/logical_type.hpp"
#include "util/concepts.hpp"
#include "util/validity_mask.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace yaap::core {

using EvalStringRef = YaapStringView;
static_assert(sizeof(EvalStringRef) == 16, "EvalStringRef must match YaapStringView 16-byte layout");

inline constexpr bool
EvalStringIsInline(const EvalStringRef &ref) noexcept
{
	return ref.is_inline();
}

inline const char *
EvalStringDataPtr(const EvalStringRef &ref, const char * /*unused_arena*/ = nullptr) noexcept
{
	return ref.data();
}

const char *EvalStringDataPtr(EvalStringRef &&, const char * = nullptr) = delete;

inline constexpr uint16_t kExprMaxChunkSlots = kDataChunkMaxSlots;
inline constexpr uint16_t kExprScratchSlotBase = kExprScratchSlotTag;
inline constexpr uint16_t kExprMaxScratchSlots = 0x8000u;

inline constexpr bool
IsExprScratchSlot(uint16_t slot) noexcept
{
	return (slot & kExprScratchSlotTag) != 0;
}

inline constexpr uint16_t
MakeExprScratchSlot(uint16_t idx) noexcept
{
	assert(idx < kExprMaxScratchSlots);
	return static_cast<uint16_t>(kExprScratchSlotTag | idx);
}

inline constexpr uint16_t
ExprScratchSlotIndex(uint16_t slot) noexcept
{
	assert(IsExprScratchSlot(slot));
	return static_cast<uint16_t>(slot & kExprSlotIndexMask);
}

enum class CoreErrorCode : uint8_t {
	INTERNAL = 0,
	DIVISION_BY_ZERO = 1,
	NUMERIC_OUT_OF_RANGE = 2,
	INVALID_TEXT_REPRESENTATION = 3,
	INVALID_ESCAPE_SEQUENCE = 4,
	INVALID_ROW_COUNT_IN_LIMIT_CLAUSE = 5,
	INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE = 6,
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

enum class MaskFrameKind : uint8_t {
	CASE_OR_COALESCE = 0,
	BOOL_AND         = 1,
	BOOL_OR          = 2,
};

struct MaskFrame : public CoreHostObject {
	uint16_t remaining[kMaxMaskChunkRows];
	uint16_t taken[kMaxMaskChunkRows];
	uint16_t remaining_count = 0;
	uint16_t taken_count = 0;
	const uint16_t *parent_override = nullptr;
	uint16_t parent_count = 0;
	bool parent_partial = false;
	MaskFrameKind kind = MaskFrameKind::CASE_OR_COALESCE;
	uint16_t out_slot = 0;
};

struct MaskFramePool {
	CoreHostVector<std::unique_ptr<MaskFrame>> frames;
	size_t depth = 0;

	MaskFramePool() = default;
	MaskFramePool(const ChunkAllocatorOps *ops, void *ctx) noexcept
		: frames(CoreHostAllocator<std::unique_ptr<MaskFrame>>(ops, ctx))
	{
	}

	void RebindAllocator(const ChunkAllocatorOps *ops, void *ctx) noexcept
	{
		assert(frames.empty());
		frames = CoreHostVector<std::unique_ptr<MaskFrame>>(
			CoreHostAllocator<std::unique_ptr<MaskFrame>>(ops, ctx));
	}

	MaskFrame *Push()
	{
		if (depth >= frames.size())
		{
			const auto alloc = frames.get_allocator();
			frames.emplace_back(std::unique_ptr<MaskFrame>(
				new (alloc.ops(), alloc.context()) MaskFrame()));
		}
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

/*
 * Ephemeral expression scratch register file backed by self-contained
 * ColumnVectors sharing the active DataChunk's VectorBufferPool.
 *
 * Eliminates the 10 typed pointer arrays + 64-bit dirty bitmasks of 1.0 and
 * ensures any string or dictionary slab shared from a scratch slot into an
 * output DataChunk column belongs to the same VectorBufferPool.
 */
struct ExprScratchBank : public CoreHostObject {
	static constexpr uint16_t kScratchSlotBase = kExprScratchSlotBase;
	static constexpr uint16_t kMaxScratchSlots = kExprMaxScratchSlots;
	static constexpr uint16_t kSlotCapacity = kDefaultChunkCapacity;

	MaskFramePool mask_frame_pool;

	const ChunkAllocatorOps *alloc_ops = nullptr;
	void *alloc_context = nullptr;
	bool owns_buffers = true;

	ExprScratchBank() = default;
	ExprScratchBank(const ChunkAllocatorOps *ops, void *context) noexcept
		: mask_frame_pool(ops, context),
		  alloc_ops(ops),
		  alloc_context(context),
		  cols_(CoreHostAllocator<ColumnVector>(ops, context))
	{
	}
	ExprScratchBank(const ExprScratchBank &) = delete;
	ExprScratchBank &operator=(const ExprScratchBank &) = delete;
	~ExprScratchBank() { Destroy(); }

	void Init(const ChunkAllocatorOps *ops,
			  void *context,
			  bool own_buffers,
			  uint16_t initial_slots = 0)
	{
		Destroy();
		alloc_ops = ops;
		alloc_context = context;
		owns_buffers = own_buffers;
		mask_frame_pool.RebindAllocator(ops, context);
		cols_ = CoreHostVector<ColumnVector>(CoreHostAllocator<ColumnVector>(ops, context));
		if (initial_slots > 0)
			ReserveSlots(initial_slots);
	}

	void ReserveSlots(uint16_t slot_count)
	{
		assert(slot_count <= kMaxScratchSlots);
		if (slot_count <= cols_.size())
			return;
		cols_.reserve(slot_count);
		VectorBufferPool *pool = bound_pool_.get();
		if (pool != nullptr)
		{
			while (cols_.size() < slot_count)
				cols_.emplace_back(pool);
		}
		else
		{
			while (cols_.size() < slot_count)
				cols_.emplace_back(alloc_ops, alloc_context);
		}
	}

	uint16_t SlotCapacity() const noexcept
	{
		return static_cast<uint16_t>(cols_.size());
	}

	void BindChunkPool(VectorBufferPool *pool)
	{
		if (pool == nullptr)
			return;
		if (bound_pool_.get() != pool)
		{
			for (ColumnVector &c : cols_)
				c.ReleaseAll();
			bound_pool_ = VectorBufferPoolPtr::Retain(pool);
			for (ColumnVector &c : cols_)
				c.BindPool(pool);
		}
	}

	inline ColumnVector *TryCol(uint16_t idx) noexcept
	{
		return idx < cols_.size() ? &cols_[idx] : nullptr;
	}

	inline const ColumnVector *TryCol(uint16_t idx) const noexcept
	{
		return idx < cols_.size() ? &cols_[idx] : nullptr;
	}

	inline ColumnVector &Col(uint16_t idx)
	{
		assert(idx < kMaxScratchSlots);
		if (__builtin_expect(idx >= cols_.size(), 0))
		{
			VectorBufferPool *pool = EnsurePool();
			cols_.reserve(static_cast<size_t>(idx) + 1u);
			while (cols_.size() <= idx)
				cols_.emplace_back(pool);
		}
		return cols_[idx];
	}

	void ResetEphemeralState() noexcept
	{
		mask_frame_pool.depth = 0;
		for (ColumnVector &c : cols_)
			c.PrepareForReuse();
	}

	void Destroy() noexcept
	{
		for (ColumnVector &c : cols_)
			c.ReleaseAll();
		{
			CoreHostVector<ColumnVector> empty_cols(cols_.get_allocator());
			cols_.swap(empty_cols);
		}
		bound_pool_.Reset();
		mask_frame_pool.depth = 0;
		{
			CoreHostVector<std::unique_ptr<MaskFrame>> empty_frames(
				mask_frame_pool.frames.get_allocator());
			mask_frame_pool.frames.swap(empty_frames);
		}
		alloc_ops = nullptr;
		alloc_context = nullptr;
		owns_buffers = true;
	}

private:
	VectorBufferPool *EnsurePool()
	{
		if (!bound_pool_)
		{
			ChunkMemoryResource res = (alloc_ops != nullptr)
				? ChunkMemoryResource{alloc_ops, alloc_context != nullptr ? alloc_context : alloc_ops->capture_context()}
				: ChunkMemoryResource::Default();
			bound_pool_ = VectorBufferPoolPtr::Create(res);
		}
		return bound_pool_.get();
	}

	VectorBufferPoolPtr bound_pool_;
	CoreHostVector<ColumnVector> cols_;
};

/*
 * EvalBatchArena 2.0 ("EvalFrame"): Unified uint16_t slot accessor over a
 * DataChunk's dynamic ColumnVectors (bit 15 == 0, index in [0 .. 32767)) and an
 * ExprScratchBank's ColumnVectors (bit 15 == 1, index in [0 .. 32768)).
 */
class EvalBatchArena {
public:
	EvalBatchArena() noexcept = default;
	explicit EvalBatchArena(DataChunk<kDefaultChunkCapacity> &chunk,
							ExprScratchBank *scratch = nullptr)
		: chunk_(&chunk),
		  scratch_(scratch)
	{
		if (scratch_ != nullptr)
			scratch_->BindChunkPool(chunk.buffer_pool_ptr());
	}

	inline DataChunk<kDefaultChunkCapacity> &Chunk() noexcept { return *chunk_; }
	inline const DataChunk<kDefaultChunkCapacity> &Chunk() const noexcept { return *chunk_; }

	inline ColumnVector &Col(uint16_t slot)
	{
		if (!IsExprScratchSlot(slot))
			return chunk_->col(slot);
		if (scratch_ == nullptr)
		{
			if (!fallback_scratch_)
			{
				const ChunkMemoryResource &res = chunk_->buffer_pool().resource();
				fallback_scratch_.reset(
					new (res.ops, res.context) ExprScratchBank(res.ops, res.context));
				fallback_scratch_->BindChunkPool(chunk_->buffer_pool_ptr());
			}
			scratch_ = fallback_scratch_.get();
		}
		return scratch_->Col(ScratchIdx(slot));
	}

	inline ColumnVector *TryCol(uint16_t slot) noexcept
	{
		if (!IsExprScratchSlot(slot))
			return chunk_->try_col(slot);
		return scratch_ != nullptr ? scratch_->TryCol(ScratchIdx(slot)) : nullptr;
	}

	inline const ColumnVector *TryCol(uint16_t slot) const noexcept
	{
		if (!IsExprScratchSlot(slot))
			return chunk_->try_col(slot);
		return scratch_ != nullptr ? scratch_->TryCol(ScratchIdx(slot)) : nullptr;
	}

	/* ---- String Storage & Zero-Copy Sharing ---- */
	inline EvalStringRef StoreColumnStringBytes(uint16_t slot, const char *data, uint32_t len)
	{
		return Col(slot).StoreString(data, len);
	}

	inline EvalStringRef StoreStringBytes(const char *data, uint32_t len)
	{
		return chunk_->store_string_bytes(data, len);
	}

	inline const char *StringArenaData() const noexcept
	{
		return nullptr;
	}

	inline void ShareStringBuffers(uint16_t dst_slot, uint16_t src_slot)
	{
		if (dst_slot == src_slot)
			return;
		const ColumnVector *src = TryCol(src_slot);
		const bool src_has_col_bufs = (src != nullptr && !src->string_bufs().Empty());
		const bool src_has_chunk_bufs = (!IsExprScratchSlot(src_slot) && !chunk_->shared_string_bufs().Empty());
		if (!src_has_col_bufs && !src_has_chunk_bufs)
			return;
		ColumnVector &dst = Col(dst_slot);
		if (src_has_col_bufs)
		{
			src = TryCol(src_slot);
			dst.ShareStringBuffersFrom(*src);
		}
		if (src_has_chunk_bufs)
			dst.ShareStringBuffers(chunk_->shared_string_bufs());
	}

	/* ---- Writable Flat Slot Accessors (Copy-on-Write) ---- */
	template <typename T>
	inline T *EnsureWritableTypedSlot(uint16_t slot)
	{
		if (!IsExprScratchSlot(slot))
			return chunk_->flat_col<T>(slot);
		return Col(slot).EnsureWritableFlat<T>(chunk_->count, false);
	}

	/* Read-only flat slot accessor avoiding CoW forks on shared FLAT inputs. */
	template <typename T>
	inline const T *ReadFlatTypedSlot(uint16_t slot, uint16_t logical_count)
	{
		return Col(slot).ReadFlat<T>(logical_count);
	}

	inline uint8_t *EnsureUInt8Slot(uint16_t slot) { return EnsureWritableTypedSlot<uint8_t>(slot); }
	inline int16_t *EnsureInt16Slot(uint16_t slot) { return EnsureWritableTypedSlot<int16_t>(slot); }
	inline int32_t *EnsureInt32Slot(uint16_t slot) { return EnsureWritableTypedSlot<int32_t>(slot); }
	inline uint32_t *EnsureUInt32Slot(uint16_t slot) { return EnsureWritableTypedSlot<uint32_t>(slot); }
	inline int64_t *EnsureInt64Slot(uint16_t slot) { return EnsureWritableTypedSlot<int64_t>(slot); }
	inline NumericWideInt *EnsureInt128Slot(uint16_t slot) { return EnsureWritableTypedSlot<NumericWideInt>(slot); }
	inline float *EnsureFloat32Slot(uint16_t slot) { return EnsureWritableTypedSlot<float>(slot); }
	inline double *EnsureDoubleSlot(uint16_t slot) { return EnsureWritableTypedSlot<double>(slot); }
	inline EvalStringRef *EnsureStringSlot(uint16_t slot) { return EnsureWritableTypedSlot<EvalStringRef>(slot); }

	inline EvalValidityMask *EnsureValiditySlot(uint16_t slot)
	{
		return &Col(slot).EnsureWritableValidity(chunk_->count);
	}

	inline void ResetSlotAllValid(uint16_t slot) noexcept
	{
		if (ColumnVector *c = TryCol(slot))
			c->ResetValidityAllValid();
	}

	/* ---- Read-Only Payload / Validity Accessors ---- */
	template <typename T>
	inline const T *TryPayloadTypedSlot(uint16_t slot) const noexcept
	{
		const ColumnVector *c = TryCol(slot);
		return c != nullptr ? c->TryPayloadData<T>() : nullptr;
	}

	inline const uint8_t *TryUInt8Slot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<uint8_t>(slot); }
	inline const int16_t *TryInt16Slot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<int16_t>(slot); }
	inline const int32_t *TryInt32Slot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<int32_t>(slot); }
	inline const uint32_t *TryUInt32Slot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<uint32_t>(slot); }
	inline const int64_t *TryInt64Slot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<int64_t>(slot); }
	inline const NumericWideInt *TryInt128Slot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<NumericWideInt>(slot); }
	inline const float *TryFloat32Slot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<float>(slot); }
	inline const double *TryDoubleSlot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<double>(slot); }
	inline const EvalStringRef *TryStringSlot(uint16_t slot) const noexcept { return TryPayloadTypedSlot<EvalStringRef>(slot); }

	inline const EvalValidityMask *TryValiditySlot(uint16_t slot) const noexcept
	{
		const ColumnVector *c = TryCol(slot);
		return c != nullptr ? c->try_validity() : nullptr;
	}

	/* ---- Constant Encoding ---- */
	inline bool IsConstant(uint16_t slot) const noexcept
	{
		const ColumnVector *c = TryCol(slot);
		return c != nullptr && c->is_active() && c->is_constant();
	}

	inline void ClearConstant(uint16_t slot)
	{
		ColumnVector *c = TryCol(slot);
		if (c != nullptr && c->is_constant())
			c->InitializeFlat(c->ptype(), false);
	}

	inline void MaterializeConstant(uint16_t slot, uint16_t logical_count)
	{
		ColumnVector *c = TryCol(slot);
		if (c != nullptr && c->is_constant())
			c->Flatten(logical_count);
	}

	inline void MaterializeConstant(uint16_t slot)
	{
		MaterializeConstant(slot, chunk_->count);
	}

	inline bool ConstantIsNull(uint16_t slot) const noexcept
	{
		return ConstSlotRef(slot).is_null;
	}

	inline PhysicalType ConstantBankType(uint16_t slot) const noexcept
	{
		return CanonicalBankType(ConstSlotRef(slot).kind);
	}

	inline uint8_t ConstantUInt8(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.u8; }
	inline int16_t ConstantInt16(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.i16; }
	inline int32_t ConstantInt32(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.i32; }
	inline uint32_t ConstantUInt32(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.u32; }
	inline int64_t ConstantInt64(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.i64; }
	inline NumericWideInt ConstantInt128(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.i128; }
	inline float ConstantFloat32(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.f32; }
	inline double ConstantDouble(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.f64; }
	inline EvalStringRef ConstantString(uint16_t slot) const noexcept { return ConstSlotRef(slot).val.str; }

	inline void SetNullConstant(uint16_t slot, PhysicalType bank_type)
	{
		Col(slot).SetNullConstant(bank_type);
	}

	inline void SetUInt8Constant(uint16_t slot, uint8_t val, bool is_null)
	{
		Col(slot).SetUInt8Constant(val, is_null);
	}

	inline void SetInt16Constant(uint16_t slot, int16_t val, bool is_null)
	{
		Col(slot).SetInt16Constant(val, is_null);
	}

	inline void SetInt32Constant(uint16_t slot, int32_t val, bool is_null)
	{
		Col(slot).SetInt32Constant(val, is_null);
	}

	inline void SetUInt32Constant(uint16_t slot, uint32_t val, bool is_null)
	{
		Col(slot).SetUInt32Constant(val, is_null);
	}

	inline void SetInt64Constant(uint16_t slot, int64_t val, bool is_null)
	{
		Col(slot).SetInt64Constant(val, is_null);
	}

	inline void SetInt128Constant(uint16_t slot, NumericWideInt val, bool is_null)
	{
		Col(slot).SetInt128Constant(val, is_null);
	}

	inline void SetFloat32Constant(uint16_t slot, float val, bool is_null)
	{
		Col(slot).SetFloat32Constant(val, is_null);
	}

	inline void SetDoubleConstant(uint16_t slot, double val, bool is_null)
	{
		Col(slot).SetDoubleConstant(val, is_null);
	}

	inline void SetStringConstant(uint16_t slot, const char *ptr, uint32_t len, bool is_null)
	{
		Col(slot).SetStringConstant(ptr, len, is_null);
	}

	inline void CopyConstantSlot(uint16_t dst_slot, uint16_t src_slot)
	{
		if (dst_slot == src_slot)
			return;
		ColumnVector &dst = Col(dst_slot);
		const ColumnVector *src = TryCol(src_slot);
		if (src == nullptr || !src->is_constant()) [[unlikely]]
			ThrowCoreEvalError(CoreErrorCode::INTERNAL,
			                   "ExprScratchBank::CopyConstantSlot requires constant source slot");
		dst.Reference(*src);
	}

	/* ---- DECIMAL Special Value Tracking ---- */
	inline bool DecimalMayHaveSpecial(uint16_t slot) const noexcept
	{
		const ColumnVector *c = TryCol(slot);
		return c == nullptr || c->dec_may_have_special();
	}

	inline void SetDecimalMayHaveSpecial(uint16_t slot, bool may) noexcept
	{
		Col(slot).set_dec_may_have_special(may);
	}

	/* ---- Dictionary Encoding & Peeling ---- */
	inline bool HasDictionary(uint16_t slot) const noexcept
	{
		const ColumnVector *c = TryCol(slot);
		return c != nullptr && c->is_active() && c->is_dictionary();
	}

	inline uint16_t DictionarySourceSlot(uint16_t slot) const noexcept
	{
		return slot;
	}

	inline uint16_t DictionarySize(uint16_t slot) const noexcept
	{
		const ColumnVector *c = TryCol(slot);
		return c != nullptr ? c->dict_size() : 0;
	}

	inline const uint16_t *DictionaryIndices(uint16_t slot) const noexcept
	{
		const ColumnVector *c = TryCol(slot);
		return c != nullptr ? c->dict_indices() : nullptr;
	}

	inline bool SameDictionarySelection(uint16_t lhs_slot, uint16_t rhs_slot) const noexcept
	{
		const ColumnVector *l = TryCol(lhs_slot);
		const ColumnVector *r = TryCol(rhs_slot);
		if (l == nullptr || r == nullptr || !l->is_dictionary() || !r->is_dictionary())
			return false;
		return l->sel_buf() &&
			   l->sel_buf().header() == r->sel_buf().header() &&
			   l->dict_size() > 0 &&
			   l->dict_size() == r->dict_size();
	}

	inline void MaterializeDictionary(uint16_t slot, uint16_t logical_count)
	{
		if (ColumnVector *c = TryCol(slot))
		{
			if (c->is_dictionary())
				c->Flatten(logical_count);
		}
	}

	inline void MaterializeDictionary(uint16_t slot)
	{
		MaterializeDictionary(slot, chunk_->count);
	}

	void SetDictionary(uint16_t slot,
					   PhysicalType bank_type,
					   uint16_t source_slot,
					   const uint16_t *indices,
					   uint16_t logical_count,
					   uint16_t dict_size_in = 0)
	{
		(void)Col(slot);
		(void)Col(source_slot);
		ColumnVector &src = Col(source_slot);
		if (!src.is_active())
			src.InitializeFlat(bank_type, false);
		if (slot == source_slot)
		{
			ColumnVector snapshot(src);
			src.Slice(snapshot, indices, logical_count, dict_size_in);
		}
		else
		{
			Col(slot).Slice(src, indices, logical_count, dict_size_in);
		}
	}

private:
	inline const VecConstantSlot &ConstSlotRef(uint16_t slot) const noexcept
	{
		static const VecConstantSlot kEmpty{};
		const ColumnVector *c = TryCol(slot);
		return c != nullptr ? c->constant_slot() : kEmpty;
	}

	static inline uint16_t ScratchIdx(uint16_t slot) noexcept
	{
		return ExprScratchSlotIndex(slot);
	}

	DataChunk<kDefaultChunkCapacity> *chunk_ = nullptr;
	ExprScratchBank *scratch_ = nullptr;
	std::unique_ptr<ExprScratchBank> fallback_scratch_;
};

enum class RuntimeParamSourceKind : uint8_t {
	PARAM_EXTERN   = 0,  /* host session parameters, $1 .. $N */
	SQL_VALUE_FUNC = 1,  /* CURRENT_TIMESTAMP, CURRENT_DATE, CURRENT_USER, etc. */
};

struct RuntimeParamSpec {
	RuntimeParamSourceKind kind = RuntimeParamSourceKind::PARAM_EXTERN;
	uint8_t                _pad0 = 0;
	uint16_t               slot_idx = 0;
	uint32_t               param_id_or_op = 0;  /* 1-based param id, or host SQL-value-function op tag */
	uint32_t               host_type_tag = 0;   /* opaque ExternalTypeDesc::host_type_tag; interpreted by the host layer only */
	int32_t                typmod = -1;
	uint32_t               collation_tag = 0;
	LogicalType            target_type{};
};

static_assert(RelocatablePod<RuntimeParamSpec>,
			  "RuntimeParamSpec must remain relocatable POD for CompiledPlanArena");

struct RuntimeParamEntry {
	PhysicalType bank_type = PhysicalType::INVALID;
	uint8_t      is_null = 1;
	uint8_t      is_decimal_special = 0;
	uint8_t      _pad0 = 0;
	uint32_t     str_offset = 0;
	uint32_t     str_len = 0;
	uint32_t     _pad1 = 0;
	union {
		uint8_t        u8;
		int16_t        i16;
		int32_t        i32;
		uint32_t       u32;
		int64_t        i64;
		NumericWideInt i128;
		float          f32;
		double         f64;
	} val{};
};

static_assert(RelocatablePod<RuntimeParamEntry>,
			  "RuntimeParamEntry must remain relocatable POD for DSA placement");

struct RuntimeParamTableView {
	const RuntimeParamEntry *entries = nullptr;
	uint32_t                 count = 0;
	const char              *str_blob = nullptr;
	uint32_t                 str_blob_len = 0;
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
	RuntimeParamTableView runtime_params{};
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
		return ref.data();
	}

	const char *GetStringPtr(EvalStringRef &&) const = delete;
};

}  // namespace yaap::core
