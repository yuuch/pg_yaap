#pragma once

#include "vector/allocator.hpp"
#include "vector/column_vector.hpp"
#include "vector/string_view.hpp"
#include "vector/vector_buffer.hpp"
#include "types/decimal.hpp"
#include "types/physical_type.hpp"
#include "util/bitmask_util.hpp"
#include "util/validity_mask.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace yaap::core {

using VecStringRef = YaapStringView;

inline constexpr bool
VecStringRefIsInline(const YaapStringView &ref) noexcept
{
	return ref.is_inline();
}

inline const char *
VecStringRefDataPtr(const YaapStringView &ref, const char * /*unused_arena*/ = nullptr) noexcept
{
	return ref.data();
}

const char *VecStringRefDataPtr(YaapStringView &&, const char * = nullptr) = delete;

/*
 * Lazy SelectionVector backed by a 64B-aligned VectorBufferPool slab.
 * Unfiltered chunks pay 0 heap bytes and only 16 bytes of struct metadata
 * instead of embedding a 4 KiB uint16_t[2048] array inside every DataChunk.
 */
struct SelectionVector {
	BufferPtr buf;
	uint16_t count = 0;

	void clear() noexcept { count = 0; }

	void release() noexcept
	{
		count = 0;
		buf.Reset();
	}

	inline const uint16_t *data() const noexcept
	{
		return buf ? buf.as<const uint16_t>() : nullptr;
	}

	inline std::span<const uint16_t> view() const noexcept
	{
		const uint16_t *ptr = data();
		return (ptr != nullptr && count > 0) ? std::span<const uint16_t>{ptr, count}
											 : std::span<const uint16_t>{};
	}

	inline uint16_t *mutable_data(VectorBufferPool &pool,
								  uint16_t capacity = kDefaultChunkCapacity,
								  uint16_t preserve_count = 0)
	{
		const uint32_t req_bytes = static_cast<uint32_t>(capacity) * sizeof(uint16_t);
		if (buf && buf.IsUnique() && buf->capacity_bytes >= req_bytes)
			return buf.as<uint16_t>();
		BufferPtr fresh = pool.AllocateSelection(capacity);
		const uint16_t keep = std::min<uint16_t>(preserve_count, capacity);
		if (buf && keep > 0)
			std::memcpy(fresh.as<uint16_t>(), buf.as<const uint16_t>(), keep * sizeof(uint16_t));
		buf = std::move(fresh);
		return buf.as<uint16_t>();
	}

	inline uint16_t operator[](uint16_t idx) const noexcept
	{
		assert(buf != nullptr && idx < count);
		return buf.as<const uint16_t>()[idx];
	}

	void init_identity(VectorBufferPool &pool,
					   uint16_t n,
					   uint16_t capacity = kDefaultChunkCapacity)
	{
		uint16_t *dst = mutable_data(pool, capacity, 0);
		count = n;
		for (uint16_t i = 0; i < n; ++i)
			dst[i] = i;
	}
};

/* Unified, zero-allocation descriptor over a single logical column slot so
 * vectorized kernels & hash/agg operators resolve encoding/null/data pointers
 * once per batch. */
struct ColumnVectorView {
	PhysicalType physical_type = PhysicalType::INT32;
	VecEncodingKind encoding = VecEncodingKind::FLAT;
	uint16_t slot = 0;
	uint16_t source_slot = 0;
	uint16_t dict_size = 0;
	const void *flat_data = nullptr;
	const EvalValidityMask *validity = nullptr;
	const uint16_t *dict_indices = nullptr;
	const VecConstantSlot *constant = nullptr;
};

/*
 * DataChunk 2.0: Compact, schema-dynamic columnar batch container built over
 * self-contained ColumnVectors and a non-atomic VectorBufferPool.
 *
 * Replaces the 28.7 KiB 11-bank x 192-slot register-file DataChunk 1.0:
 *   - sizeof(DataChunk<2048>) <= 192 bytes (fits in 3 cache lines).
 *   - Supports up to kDataChunkMaxSlots (0x7FFF = 32767) columns via uint16_t slots;
 *     slots [0x8000..0xFFFF] are reserved for ExprScratchBank.
 *   - Zero-copy Reference / ReferenceColumn / Slice with Copy-on-Write safety.
 *   - String slab ownership invariant: any ColumnVector referencing or slicing
 *     strings from another chunk MUST retain intrusive BufferPtr references to
 *     both the source column's string_bufs_ and the source chunk's shared_string_bufs_.
 *   - Zero zombie-slot compaction via LocalChunkPool::Release -> reset_pool_lease().
 */
template <uint16_t Capacity = kDefaultChunkCapacity>
struct alignas(kVectorSimdAlignment) DataChunk {
	static_assert(Capacity == kDefaultChunkCapacity,
				  "DataChunk 2.0 operates on kDefaultChunkCapacity (2048) vectors");

	static void *operator new(std::size_t size)
	{
		const ChunkAllocatorOps *ops = GetDefaultChunkAllocatorOps();
		return ops->alloc_aligned(ops->capture_context(), size, alignof(DataChunk), false);
	}

	static void *operator new(std::size_t size, const ChunkAllocatorOps *ops, void *context)
	{
		const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
		void *ctx = (context != nullptr) ? context : use_ops->capture_context();
		return use_ops->alloc_aligned(ctx, size, alignof(DataChunk), false);
	}

	static void operator delete(void *ptr) noexcept
	{
		if (ptr != nullptr)
			GetDefaultChunkAllocatorOps()->free_ptr(nullptr, ptr);
	}

	static void operator delete(void *ptr, std::size_t) noexcept
	{
		if (ptr != nullptr)
			GetDefaultChunkAllocatorOps()->free_ptr(nullptr, ptr);
	}

	static void operator delete(void *ptr, const ChunkAllocatorOps *ops, void *context) noexcept
	{
		if (ptr != nullptr)
		{
			const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
			use_ops->free_ptr(context, ptr);
		}
	}

	uint16_t count = 0;
	bool has_selection = false;
	SelectionVector sel;

private:
	VectorBufferPoolPtr pool_;
	CoreHostVector<ColumnVector> columns_;
	/* Shared string slab list for chunk-level store_string_bytes() (e.g. LLVM
	 * deform JIT helper ABI where dst_col is not passed). Kept uniquely owned
	 * by the chunk during batch population so AppendBytes() stays on its fast
	 * path; lazily shared onto destination ColumnVectors only when columns are
	 * referenced/sliced out of this chunk. */
	StringBufferList shared_string_bufs_;
	size_t shared_string_bytes_ = 0;

public:
	explicit DataChunk(const ChunkAllocatorOps *alloc_ops = GetDefaultChunkAllocatorOps())
		: count(0),
		  has_selection(false),
		  pool_(VectorBufferPoolPtr::Create(ChunkMemoryResource::FromOps(alloc_ops))),
		  columns_(CoreHostAllocator<ColumnVector>(pool_->resource().ops, pool_->resource().context)),
		  shared_string_bufs_(pool_->resource().ops, pool_->resource().context)
	{
	}

	explicit DataChunk(const ChunkAllocatorOps *alloc_ops, void *context)
		: count(0),
		  has_selection(false),
		  pool_(VectorBufferPoolPtr::Create(ChunkMemoryResource::FromOps(alloc_ops, context))),
		  columns_(CoreHostAllocator<ColumnVector>(pool_->resource().ops, pool_->resource().context)),
		  shared_string_bufs_(pool_->resource().ops, pool_->resource().context)
	{
	}

	explicit DataChunk(VectorBufferPool *shared_pool)
		: count(0),
		  has_selection(false),
		  pool_(shared_pool != nullptr
					? VectorBufferPoolPtr::Retain(shared_pool)
					: VectorBufferPoolPtr::Create(ChunkMemoryResource::Default())),
		  columns_(CoreHostAllocator<ColumnVector>(pool_->resource().ops, pool_->resource().context)),
		  shared_string_bufs_(pool_->resource().ops, pool_->resource().context)
	{
	}

	/* Implicit whole-chunk deep copy is disabled to prevent accidental O(cols * rows)
	 * copies and silent allocator-context switching; use Reference() for zero-copy
	 * CoW sharing or DeepCopyFrom() when an isolated physical copy is intended. */
	DataChunk(const DataChunk &) = delete;
	DataChunk &operator=(const DataChunk &) = delete;

	DataChunk(DataChunk &&other) noexcept = default;
	DataChunk &operator=(DataChunk &&other) noexcept = default;

	inline VectorBufferPool &buffer_pool() noexcept { return *pool_.get(); }
	inline VectorBufferPool *buffer_pool_ptr() const noexcept { return pool_.get(); }
	inline const StringBufferList &shared_string_bufs() const noexcept { return shared_string_bufs_; }

	inline uint16_t column_capacity() const noexcept
	{
		return static_cast<uint16_t>(columns_.size());
	}

	inline bool has_column(uint16_t slot) const noexcept
	{
		return slot < columns_.size() && columns_[slot].is_active();
	}

	inline ColumnVector *try_col(uint16_t slot) noexcept
	{
		return slot < columns_.size() ? &columns_[slot] : nullptr;
	}

	inline const ColumnVector *try_col(uint16_t slot) const noexcept
	{
		return slot < columns_.size() ? &columns_[slot] : nullptr;
	}

	inline void EnsureColumnSlots(size_t n_cols)
	{
		if (n_cols < columns_.size())
		{
			columns_.resize(n_cols);
			return;
		}
		if (n_cols > columns_.size())
		{
			columns_.reserve(n_cols);
			while (columns_.size() < n_cols)
				columns_.emplace_back(pool_.get());
		}
	}

	inline ColumnVector &col(uint16_t slot)
	{
		assert(slot < kDataChunkMaxSlots);
		if (__builtin_expect(slot >= columns_.size(), 0))
			EnsureColumnSlots(static_cast<size_t>(slot) + 1u);
		return columns_[slot];
	}

	void Initialize(const PhysicalType *types,
					uint16_t n_cols,
					const bool *zero_copy_passthrough_mask = nullptr)
	{
		reset_pool_lease();
		if (n_cols == 0 || types == nullptr)
			return;
		EnsureColumnSlots(n_cols);
		for (uint16_t i = 0; i < n_cols; ++i)
		{
			columns_[i].BindPool(pool_.get());
			if (types[i] == PhysicalType::INVALID)
				continue;
			if (zero_copy_passthrough_mask != nullptr && zero_copy_passthrough_mask[i])
				continue;
			columns_[i].InitializeFlat(types[i], false);
		}
	}

	inline ColumnVector &ensure_column(uint16_t slot,
									   PhysicalType ptype,
									   uint16_t preserve_rows = 0)
	{
		ColumnVector &c = col(slot);
		const PhysicalType bank = CanonicalBankType(ptype);
		c.EnsureWritableFlatBytes(bank, preserve_rows, false);
		return c;
	}

	inline void *ensure_flat_data(uint16_t slot,
								  PhysicalType ptype,
								  uint16_t preserve_rows = 0)
	{
		return ensure_column(slot, ptype, preserve_rows).EnsureWritableFlatBytes(
			ptype, preserve_rows, false);
	}

	/* ---- Typed Flat Column Pointers ---- */
	template <typename T>
	inline T *flat_col(uint16_t slot)
	{
		ColumnVector &c = col(slot);
		return c.EnsureWritableFlat<T>(count, false);
	}

	template <typename T>
	inline const T *try_flat_col(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr ? c->TryFlatData<T>() : nullptr;
	}

	inline uint8_t *uint8_col(uint16_t slot) { return flat_col<uint8_t>(slot); }
	inline int16_t *int16_col(uint16_t slot) { return flat_col<int16_t>(slot); }
	inline int32_t *int32_col(uint16_t slot) { return flat_col<int32_t>(slot); }
	inline uint32_t *uint32_col(uint16_t slot) { return flat_col<uint32_t>(slot); }
	inline int64_t *int64_col(uint16_t slot) { return flat_col<int64_t>(slot); }
	inline NumericWideInt *int128_col(uint16_t slot) { return flat_col<NumericWideInt>(slot); }
	inline float *float32_col(uint16_t slot) { return flat_col<float>(slot); }
	inline double *double_col(uint16_t slot) { return flat_col<double>(slot); }
	inline YaapStringView *string_col(uint16_t slot) { return flat_col<YaapStringView>(slot); }

	inline const uint8_t *try_uint8_col(uint16_t slot) const noexcept { return try_flat_col<uint8_t>(slot); }
	inline const int16_t *try_int16_col(uint16_t slot) const noexcept { return try_flat_col<int16_t>(slot); }
	inline const int32_t *try_int32_col(uint16_t slot) const noexcept { return try_flat_col<int32_t>(slot); }
	inline const uint32_t *try_uint32_col(uint16_t slot) const noexcept { return try_flat_col<uint32_t>(slot); }
	inline const int64_t *try_int64_col(uint16_t slot) const noexcept { return try_flat_col<int64_t>(slot); }
	inline const NumericWideInt *try_int128_col(uint16_t slot) const noexcept { return try_flat_col<NumericWideInt>(slot); }
	inline const float *try_float32_col(uint16_t slot) const noexcept { return try_flat_col<float>(slot); }
	inline const double *try_double_col(uint16_t slot) const noexcept { return try_flat_col<double>(slot); }
	inline const YaapStringView *try_string_col(uint16_t slot) const noexcept { return try_flat_col<YaapStringView>(slot); }

	/* ---- Selection Vector Helpers ---- */
	inline uint16_t logical_count() const noexcept
	{
		return has_selection ? sel.count : count;
	}

	inline const uint16_t *sel_rows() const noexcept
	{
		return has_selection ? sel.data() : nullptr;
	}

	inline uint16_t *mutable_sel_rows(uint16_t preserve_count = 0)
	{
		return sel.mutable_data(buffer_pool(), Capacity, preserve_count);
	}

	inline void set_selection(const uint16_t *rows, uint16_t n)
	{
		uint16_t *dst = mutable_sel_rows(0);
		if (n > 0 && rows != nullptr && dst != rows)
			std::memcpy(dst, rows, static_cast<size_t>(n) * sizeof(uint16_t));
		sel.count = n;
		has_selection = true;
	}

	inline void set_selection(std::span<const uint16_t> rows)
	{
		assert(rows.size() <= Capacity);
		set_selection(rows.data(), static_cast<uint16_t>(rows.size()));
	}

	inline void clear_selection() noexcept
	{
		has_selection = false;
		sel.clear();
	}

	inline uint16_t physical_row(uint16_t logical_idx) const noexcept
	{
		return has_selection ? sel[logical_idx] : logical_idx;
	}

	/* ---- Zero-Copy Reference & Dictionary Slicing ---- */
	void Reference(const DataChunk &other)
	{
		if (this == &other)
			return;
		reset_pool_lease();
		count = other.count;
		const bool attach_shared_strings = !other.shared_string_bufs_.Empty();
		EnsureColumnSlots(other.columns_.size());
		for (size_t i = 0; i < other.columns_.size(); ++i)
		{
			columns_[i].BindPool(pool_.get());
			if (other.columns_[i].is_active())
			{
				columns_[i].Reference(other.columns_[i]);
				if (attach_shared_strings && other.columns_[i].ptype() == PhysicalType::STRING)
					columns_[i].ShareStringBuffers(other.shared_string_bufs_);
			}
		}
		has_selection = other.has_selection;
		if (other.has_selection)
		{
			sel.buf = other.sel.buf;
			sel.count = other.sel.count;
		}
	}

	inline void ReferenceColumn(uint16_t dst_slot, const DataChunk &src_chunk, uint16_t src_slot)
	{
		if (&src_chunk == this && dst_slot == src_slot)
			return;
		if (const ColumnVector *check = src_chunk.try_col(src_slot); check == nullptr || !check->is_active())
		{
			if (ColumnVector *dst = try_col(dst_slot))
				dst->ReleaseAll();
			return;
		}
		ColumnVector &dst = col(dst_slot);
		const ColumnVector *src = src_chunk.try_col(src_slot);
		dst.Reference(*src);
		if (&src_chunk != this && src->ptype() == PhysicalType::STRING && !src_chunk.shared_string_bufs_.Empty())
			dst.ShareStringBuffers(src_chunk.shared_string_bufs_);
	}

	/* Slices all active columns of `other` through one shared dictionary
	 * selection buffer (`sel_buf`) so binary kernels see `lhs.sel_buf() == rhs.sel_buf()`. */
	void Slice(const DataChunk &other,
			   const uint16_t *indices,
			   uint16_t sel_count,
			   uint16_t dict_domain_size = 0)
	{
		const uint16_t domain = dict_domain_size > 0 ? dict_domain_size : other.count;
		const uint16_t clamped = std::min<uint16_t>(sel_count, Capacity);
		bool need_sel_buf = false;
		for (const ColumnVector &c : other.columns_)
		{
			if (c.is_active() && !c.is_constant())
			{
				need_sel_buf = true;
				break;
			}
		}
		BufferPtr shared_sel;
		if (need_sel_buf)
		{
			shared_sel = pool_->AllocateSelection(std::max<uint16_t>(1u, clamped));
			if (clamped > 0 && indices != nullptr)
				std::memcpy(shared_sel.as<uint16_t>(), indices, clamped * sizeof(uint16_t));
		}

		if (this != &other)
		{
			reset_pool_lease();
			const bool attach_shared_strings = !other.shared_string_bufs_.Empty();
			EnsureColumnSlots(other.columns_.size());
			for (size_t i = 0; i < other.columns_.size(); ++i)
			{
				columns_[i].BindPool(pool_.get());
				if (other.columns_[i].is_active())
				{
					columns_[i].Slice(other.columns_[i], shared_sel, clamped, domain);
					if (attach_shared_strings && other.columns_[i].ptype() == PhysicalType::STRING)
						columns_[i].ShareStringBuffers(other.shared_string_bufs_);
				}
			}
		}
		else
		{
			for (ColumnVector &c : columns_)
			{
				if (c.is_active())
					c.Slice(c, shared_sel, clamped, domain);
			}
		}
		count = clamped;
		clear_selection();
	}

	/* Explicit deep value copy into this chunk's own VectorBufferPool / allocator. */
	void DeepCopyFrom(const DataChunk &other)
	{
		if (this == &other)
			return;
		reset_pool_lease();
		count = other.count;
		EnsureColumnSlots(other.columns_.size());
		for (size_t i = 0; i < other.columns_.size(); ++i)
		{
			columns_[i].BindPool(pool_.get());
			if (other.columns_[i].is_active())
				columns_[i].DeepCopyFrom(other.columns_[i], other.count);
		}
		if (other.has_selection)
			set_selection(other.sel.view());
		else
			clear_selection();
	}

	inline void copy_from(const DataChunk &other)
	{
		DeepCopyFrom(other);
	}

	/* ---- Resets & Pool Lifecycle ---- */
	/* Fast within-operator batch reset: preserves active columns' unique buffers
	 * in-place so pre-bound DeformBindings remain valid across scan page loops. */
	void reset_lightweight() noexcept
	{
		count = 0;
		clear_selection();
		for (ColumnVector &c : columns_)
			c.PrepareForReuse();
		shared_string_bufs_.PrepareForReuse(kMaxRetainedColumnStringBufferBytes);
		shared_string_bytes_ = 0;
	}

	void reset() noexcept
	{
		reset_lightweight();
	}

	/* Full lease reset when returning a DataChunk to LocalChunkPool: recycles
	 * all slabs to VectorBufferPool in O(1) and drops active column slots so
	 * subsequent narrower pipelines never compact or copy zombie slots. */
	void reset_pool_lease() noexcept
	{
		count = 0;
		sel.release();
		has_selection = false;
		for (ColumnVector &c : columns_)
			c.ReleaseAll();
		columns_.clear();
		shared_string_bufs_.Clear();
		shared_string_bytes_ = 0;
	}

	void trim_excess_buffers() noexcept
	{
		shared_string_bufs_.Clear();
		for (ColumnVector &c : columns_)
		{
			if (!c.is_active())
				c.ReleaseAll();
		}
		pool_->TrimFreeLists();
	}

	/* ---- Constant Helpers ---- */
	inline bool is_constant(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() && c->is_constant();
	}

	bool has_any_constant() const noexcept
	{
		for (const ColumnVector &c : columns_)
		{
			if (c.is_active() && c.is_constant())
				return true;
		}
		return false;
	}

	inline const VecConstantSlot &constant_slot(uint16_t slot) const noexcept
	{
		static const VecConstantSlot kEmpty{};
		const ColumnVector *c = try_col(slot);
		return c != nullptr ? c->constant_slot() : kEmpty;
	}

	inline void clear_constant(uint16_t slot)
	{
		ColumnVector *c = try_col(slot);
		if (c != nullptr && c->is_constant())
			c->InitializeFlat(c->ptype(), false);
	}

	void clear_constants()
	{
		for (ColumnVector &c : columns_)
		{
			if (c.is_active() && c.is_constant())
				c.InitializeFlat(c.ptype(), false);
		}
	}

	inline void set_null_constant(uint16_t slot, PhysicalType ptype)
	{
		col(slot).SetNullConstant(ptype);
	}

	inline void set_uint8_constant(uint16_t slot, uint8_t value, bool null_flag = false)
	{
		col(slot).SetUInt8Constant(value, null_flag);
	}

	inline void set_int16_constant(uint16_t slot, int16_t value, bool null_flag = false)
	{
		col(slot).SetInt16Constant(value, null_flag);
	}

	inline void set_int32_constant(uint16_t slot, int32_t value, bool null_flag = false)
	{
		col(slot).SetInt32Constant(value, null_flag);
	}

	inline void set_uint32_constant(uint16_t slot, uint32_t value, bool null_flag = false)
	{
		col(slot).SetUInt32Constant(value, null_flag);
	}

	inline void set_int64_constant(uint16_t slot, int64_t value, bool null_flag = false)
	{
		col(slot).SetInt64Constant(value, null_flag);
	}

	inline void set_int128_constant(uint16_t slot, NumericWideInt value, bool null_flag = false)
	{
		col(slot).SetInt128Constant(value, null_flag);
	}

	inline void set_float32_constant(uint16_t slot, float value, bool null_flag = false)
	{
		col(slot).SetFloat32Constant(value, null_flag);
	}

	inline void set_double_constant(uint16_t slot, double value, bool null_flag = false)
	{
		col(slot).SetDoubleConstant(value, null_flag);
	}

	inline void set_string_constant(uint16_t slot, const char *data, uint32_t len, bool null_flag = false)
	{
		col(slot).SetStringConstant(data, len, null_flag);
	}

	inline void copy_constant_slot(uint16_t dst_slot, uint16_t src_slot)
	{
		if (dst_slot == src_slot)
			return;
		ColumnVector &dst = col(dst_slot);
		const ColumnVector *src = try_col(src_slot);
		if (src == nullptr || !src->is_constant()) [[unlikely]]
			throw std::logic_error("DataChunk::copy_constant_slot requires constant source slot");
		dst.Reference(*src);
	}

	/* ---- DECIMAL Special Value Tracking ---- */
	inline bool has_dec_special_bit(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c == nullptr || c->dec_may_have_special();
	}

	inline void set_dec_may_have_special(uint16_t slot)
	{
		col(slot).set_dec_may_have_special(true);
	}

	inline void clear_dec_special_bit(uint16_t slot)
	{
		col(slot).set_dec_may_have_special(false);
	}

	/* ---- Dictionary Helpers ---- */
	bool has_any_dictionary() const noexcept
	{
		for (const ColumnVector &c : columns_)
		{
			if (c.is_active() && c.is_dictionary())
				return true;
		}
		return false;
	}

	inline bool has_dictionary(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() && c->is_dictionary();
	}

	inline bool has_any_dictionary_on_slot(uint16_t slot) const noexcept
	{
		return has_dictionary(slot);
	}

	inline bool is_encoded() const noexcept
	{
		if (has_selection)
			return true;
		for (const ColumnVector &c : columns_)
		{
			if (c.is_active() && !c.is_flat())
				return true;
		}
		return false;
	}

	inline bool has_int32_dictionary(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_dictionary() && c->ptype() == PhysicalType::INT32;
	}
	inline bool has_int64_dictionary(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_dictionary() && c->ptype() == PhysicalType::INT64;
	}
	inline bool has_double_dictionary(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_dictionary() && c->ptype() == PhysicalType::FLOAT64;
	}
	inline bool has_string_dictionary(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_dictionary() && c->ptype() == PhysicalType::STRING;
	}

	inline uint16_t dict_size(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr ? c->dict_size() : 0;
	}

	inline uint16_t dictionary_source_slot(uint16_t slot) const noexcept
	{
		return slot;
	}

	inline const uint16_t *dictionary_indices(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr ? c->dict_indices() : nullptr;
	}

	inline void clear_dictionary(uint16_t slot)
	{
		ColumnVector *c = try_col(slot);
		if (c != nullptr && c->is_dictionary())
			c->InitializeFlat(c->ptype(), false);
	}

	inline void clear_dictionaries()
	{
		for (ColumnVector &c : columns_)
		{
			if (c.is_active() && c.is_dictionary())
				c.InitializeFlat(c.ptype(), false);
		}
	}

	void set_dictionary(uint16_t slot,
						PhysicalType ptype,
						uint16_t source_slot,
						const uint16_t *indices,
						uint16_t logical_n,
						uint16_t dict_size_in = 0)
	{
		(void)col(std::max(slot, source_slot));
		ColumnVector &src = col(source_slot);
		if (!src.is_active())
			src.InitializeFlat(ptype, false);
		if (slot == source_slot)
		{
			ColumnVector snapshot(src);
			src.Slice(snapshot, indices, logical_n, dict_size_in);
		}
		else
		{
			col(slot).Slice(src, indices, logical_n, dict_size_in);
		}
	}

	inline void set_int32_dictionary(uint16_t slot, uint16_t source_slot, const uint16_t *indices,
									 uint16_t logical_n, uint16_t dict_size_in = 0)
	{
		set_dictionary(slot, PhysicalType::INT32, source_slot, indices, logical_n, dict_size_in);
	}

	inline void set_int64_dictionary(uint16_t slot, uint16_t source_slot, const uint16_t *indices,
									 uint16_t logical_n, uint16_t dict_size_in = 0)
	{
		set_dictionary(slot, PhysicalType::INT64, source_slot, indices, logical_n, dict_size_in);
	}

	inline void set_double_dictionary(uint16_t slot, uint16_t source_slot, const uint16_t *indices,
									  uint16_t logical_n, uint16_t dict_size_in = 0)
	{
		set_dictionary(slot, PhysicalType::FLOAT64, source_slot, indices, logical_n, dict_size_in);
	}

	inline void set_string_dictionary(uint16_t slot, uint16_t source_slot, const uint16_t *indices,
									  uint16_t logical_n, uint16_t dict_size_in = 0)
	{
		set_dictionary(slot, PhysicalType::STRING, source_slot, indices, logical_n, dict_size_in);
	}

	/* ---- Lazy Validity / Null Helpers ---- */
	inline const EvalValidityMask *try_validity(uint16_t slot) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr ? c->try_validity() : nullptr;
	}

	inline EvalValidityMask *try_validity(uint16_t slot)
	{
		ColumnVector *c = try_col(slot);
		return (c != nullptr && c->try_validity() != nullptr)
			? &c->EnsureWritableValidity(count)
			: nullptr;
	}

	inline EvalValidityMask &validity(uint16_t slot)
	{
		return col(slot).EnsureWritableValidity(count);
	}

	inline void set_null(uint16_t slot, uint16_t row_idx)
	{
		col(slot).SetNull(row_idx);
	}

	inline void set_valid(uint16_t slot, uint16_t row_idx) noexcept
	{
		if (ColumnVector *c = try_col(slot))
			c->SetValid(row_idx);
	}

	inline void set_row_null(uint16_t slot, uint16_t row_idx, bool is_null_flag)
	{
		if (is_null_flag)
			set_null(slot, row_idx);
		else
			set_valid(slot, row_idx);
	}

	inline bool is_null(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->IsNull(row_idx);
	}

	inline bool column_has_nulls(uint16_t slot, uint16_t row_count) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->HasNulls(row_count);
	}

	/* ---- Typed Value Getters ---- */
	inline uint8_t get_uint8(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() ? c->GetValue<uint8_t>(row_idx) : 0;
	}

	inline int16_t get_int16(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() ? c->GetValue<int16_t>(row_idx) : 0;
	}

	inline int32_t get_int32(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() ? c->GetValue<int32_t>(row_idx) : 0;
	}

	inline uint32_t get_uint32(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() ? c->GetValue<uint32_t>(row_idx) : 0;
	}

	inline int64_t get_int64(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() ? c->GetValue<int64_t>(row_idx) : 0;
	}

	inline NumericWideInt get_int128(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() ? c->GetValue<NumericWideInt>(row_idx) : WideIntFromInt64(0);
	}

	inline float get_float32(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() ? c->GetValue<float>(row_idx) : 0.0f;
	}

	inline double get_double(uint16_t slot, uint16_t row_idx) const noexcept
	{
		const ColumnVector *c = try_col(slot);
		return c != nullptr && c->is_active() ? c->GetValue<double>(row_idx) : 0.0;
	}

	inline const YaapStringView &get_string_ref(uint16_t slot, uint16_t row_idx) const noexcept
	{
		static const YaapStringView kEmpty{};
		const ColumnVector *c = try_col(slot);
		return (c != nullptr && c->is_active()) ? c->GetStringRef(row_idx) : kEmpty;
	}

	inline const char *get_string_ptr(uint16_t slot, uint16_t row_idx) const noexcept
	{
		return get_string_ref(slot, row_idx).data();
	}

	inline const char *get_string_ptr(const YaapStringView &ref) const noexcept
	{
		return ref.data();
	}

	/* ---- Materialization & Selection Compaction ---- */
	inline void materialize_constant_slot(uint16_t slot, uint16_t n)
	{
		if (ColumnVector *c = try_col(slot))
		{
			if (c->is_constant())
				c->Flatten(n);
		}
	}

	void materialize_constants()
	{
		for (ColumnVector &c : columns_)
		{
			if (c.is_active() && c.is_constant())
				c.Flatten(count);
		}
	}

	inline void materialize_dictionary_slot(uint16_t slot, uint16_t n)
	{
		if (ColumnVector *c = try_col(slot))
		{
			if (c->is_dictionary())
				c->Flatten(n);
		}
	}

	inline void materialize_dictionary(uint16_t slot)
	{
		materialize_dictionary_slot(slot, count);
	}

	void materialize_dictionaries()
	{
		for (ColumnVector &c : columns_)
		{
			if (c.is_active() && c.is_dictionary())
				c.Flatten(count);
		}
	}

	void compact_selection()
	{
		if (!has_selection)
			return;
		const uint16_t selected = sel.count;
		if (selected == 0)
		{
			reset_lightweight();
			return;
		}
		const uint16_t *__restrict sids = sel.data();
		assert(sids != nullptr);

		uint16_t first_diff = 0;
		if (selected <= count)
		{
			while (first_diff < selected && sids[first_diff] == first_diff)
				++first_diff;
		}
		const bool is_identity_prefix = (selected <= count && first_diff == selected);

		bool monotonic = true;
		if (!is_identity_prefix)
		{
			for (uint16_t i = first_diff; i < selected; ++i)
			{
				if (sids[i] < i || (i > 0 && sids[i] < sids[i - 1]))
				{
					monotonic = false;
					break;
				}
			}
		}

		for (ColumnVector &c : columns_)
		{
			if (c.is_active())
				c.CompactSelection(sids, selected, first_diff, is_identity_prefix, monotonic);
		}

		count = selected;
		clear_selection();
	}

	void flatten()
	{
		materialize_dictionaries();
		if (has_selection)
			compact_selection();
		materialize_constants();
	}

	/* ---- String Storage & Budget Tracking ---- */
	size_t total_string_bytes() const noexcept
	{
		size_t total = shared_string_bytes_;
		for (const ColumnVector &c : columns_)
		{
			if (c.is_active() && c.ptype() == PhysicalType::STRING)
				total += c.string_bytes();
		}
		return total;
	}

	inline bool string_budget_reached() const noexcept
	{
		return __builtin_expect(total_string_bytes() >= kTargetDataChunkStringBytes, 0);
	}

	inline YaapStringView store_column_string_bytes(uint16_t slot, const char *data, uint32_t len)
	{
		return col(slot).StoreString(data, len);
	}

	/* Chunk-wide string writer used by LLVM JIT deform helpers (where dst_col is
	 * opaque) and generic row-to-chunk gatherers. Keeps shared_string_bufs_
	 * uniquely owned during batch population so AppendBytes() stays O(1) without
	 * per-string slab reallocation; cross-chunk references attach these buffers
	 * lazily in Reference() / ReferenceColumn() / Slice(). */
	YaapStringView store_string_bytes(const char *data, uint32_t len)
	{
		if (len == 0 || data == nullptr)
			return YaapStringView::MakeEmpty();
		if (len > kMaxDataChunkStringBytes)
			throw std::length_error(
				"pg_yaap string length exceeds maximum string payload limit while materializing DataChunk");
		if (len <= YaapStringView::kInlineLength)
			return YaapStringView::MakeInline(data, len);

		char *stored = shared_string_bufs_.AppendBytes(*pool_.get(), data, len);
		shared_string_bytes_ += len;
		return YaapStringView::MakeExternal(stored, len);
	}

	ColumnVectorView vector_view(uint16_t slot, PhysicalType ptype) const noexcept
	{
		const PhysicalType bank = CanonicalBankType(ptype);
		ColumnVectorView v{};
		v.physical_type = bank;
		v.slot = slot;
		v.source_slot = slot;

		const ColumnVector *c = try_col(slot);
		if (c == nullptr || !c->is_active())
			return v;

		if (c->is_constant())
		{
			v.encoding = VecEncodingKind::CONSTANT;
			v.constant = &c->constant_slot();
			return v;
		}
		if (c->is_dictionary())
		{
			v.encoding = VecEncodingKind::DICTIONARY;
			v.dict_size = c->dict_size();
			v.dict_indices = c->dict_indices();
		}
		v.validity = c->try_validity();
		v.flat_data = c->raw_data();
		return v;
	}
};

static_assert(sizeof(DataChunk<kDefaultChunkCapacity>) <= 256u,
			  "DataChunk 2.0 metadata footprint must stay <= 256 bytes");

}  // namespace yaap::core
