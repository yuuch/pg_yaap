#pragma once

#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "core/types.hpp"
#include "core/memory.hpp"
#include "util/validity_mask.hpp"

#include <new>
#include <type_traits>

namespace pg_yaap
{

static constexpr size_t kVectorSimdAlignment = 64;
static constexpr uint16_t kDataChunkInlineSlots = 16;
static constexpr uint16_t kDataChunkMaxSlots = 192;

namespace detail {

static inline uint8_t
SwarPackNonZeroBytes8(uint64_t raw) noexcept
{
	return ::yaap::core::bitmask_util::SwarPackNonZeroBytes8(raw);
}

static inline uint64_t
PackNonZeroBytes64(const uint8_t *bytes, uint16_t limit) noexcept
{
	return ::yaap::core::bitmask_util::PackNonZeroBytes64(bytes, limit);
}

static inline void
UnpackMask8ToBytes(uint8_t mask8, uint8_t *dst) noexcept
{
	::yaap::core::bitmask_util::UnpackMask8ToBytes(mask8, dst);
}

} // namespace detail

struct SelectionVector {
	uint16_t row_ids[DEFAULT_CHUNK_SIZE];
	uint16_t count = 0;

	void clear() { count = 0; }
	void init_identity(uint16_t n)
	{
		count = n;
		for (uint16_t i = 0; i < n; ++i)
			row_ids[i] = i;
	}
};

struct VecStringRef { uint32_t len; uint32_t offset; uint64_t prefix; };
struct VecDictionaryDesc {
	bool active = false;
	uint8_t source_slot = 0;
	::yaap::core::PhysicalType ptype = ::yaap::core::PhysicalType::INVALID;
	uint8_t _pad = 0;
};
static_assert(std::is_trivially_copyable_v<VecDictionaryDesc>);
static constexpr uint32_t kVecStringInlineOffset = UINT32_MAX;

static inline bool
VecStringRefIsInline(const VecStringRef &ref)
{
	return ref.len > 0 && ref.len <= 8 && ref.offset == kVecStringInlineOffset;
}

static inline const char *
VecStringRefDataPtr(const VecStringRef &ref, const char *arena_base)
{
	if (ref.len == 0)
		return "";
	if (VecStringRefIsInline(ref))
		return reinterpret_cast<const char *>(&ref.prefix);
	if (arena_base == nullptr)
		return nullptr;
	return arena_base + ref.offset;
}

static inline const char *
VecStringRefDataPtr(VecStringRef &&, const char *) = delete;

enum class VecOutputStorageKind : uint8_t {
	Int32,
	Int64,
	Double,
	StringRef,
	NumericScaledInt64,
	NumericAvgPair
};

struct VecOutputColMeta {
	Oid sql_type = InvalidOid;
	VecOutputStorageKind storage_kind = VecOutputStorageKind::Int32;
	int scale = 0;
};

static_assert(DEFAULT_CHUNK_SIZE == ::yaap::core::kDefaultChunkCapacity,
			  "DataChunk capacity must match core ValidityMask capacity");

/*
 * 64-bit Validity Bitmask (1 = valid / non-null, 0 = NULL), 64B aligned for
 * branchless bitwise propagation across SIMD expression kernels and LLVM JIT.
 */
template <uint16_t Capacity>
using ValidityMask = ::yaap::core::ValidityMask<Capacity>;

/*
 * Lazy, 64-byte-aligned column bank. Eliminates the 1.45 MB per-chunk static
 * inline bloat while reusing allocated column slabs across chunk resets.
 */
template <typename T, uint16_t Capacity>
struct DataChunkColumnBank {
	T *ptrs[kDataChunkMaxSlots];
	uint16_t max_slot_count;
	MemoryContext owner_mcxt;

	DataChunkColumnBank()
		: max_slot_count(0),
		  owner_mcxt(CurrentMemoryContext)
	{
		std::memset(ptrs, 0, sizeof(ptrs));
	}

	~DataChunkColumnBank()
	{
		for (uint16_t i = 0; i < max_slot_count; ++i)
		{
			if (ptrs[i] != nullptr)
			{
				pfree(ptrs[i]);
				ptrs[i] = nullptr;
			}
		}
	}

	DataChunkColumnBank(const DataChunkColumnBank &other)
		: max_slot_count(0),
		  owner_mcxt(CurrentMemoryContext)
	{
		std::memset(ptrs, 0, sizeof(ptrs));
		copy_active_rows(other, Capacity);
	}

	DataChunkColumnBank &operator=(const DataChunkColumnBank &other)
	{
		if (this == &other)
			return *this;
		copy_active_rows(other, Capacity);
		return *this;
	}

	void copy_active_rows(const DataChunkColumnBank &other, uint16_t row_limit)
	{
		const uint16_t n = std::min<uint16_t>(row_limit, Capacity);
		const uint16_t limit = std::max(other.max_slot_count, max_slot_count);
		for (uint16_t i = 0; i < limit; ++i)
		{
			if (i < other.max_slot_count && other.ptrs[i] != nullptr)
			{
				T *dst = (ptrs[i] != nullptr) ? ptrs[i] : allocate_slot(i);
				if (n > 0)
					std::memcpy(dst, other.ptrs[i], sizeof(T) * n);
			}
			else if (i < max_slot_count && ptrs[i] != nullptr && n > 0)
			{
				std::memset(ptrs[i], 0, sizeof(T) * n);
			}
		}
	}

	T *allocate_slot(uint16_t slot)
	{
		Assert(slot < kDataChunkMaxSlots);
		if (ptrs[slot] == nullptr)
		{
			MemoryContext mcxt = (owner_mcxt != nullptr) ? owner_mcxt : CurrentMemoryContext;
			ptrs[slot] = static_cast<T *>(
				MemoryContextAllocAligned(mcxt,
										  sizeof(T) * Capacity,
										  kVectorSimdAlignment,
										  MCXT_ALLOC_ZERO));
			if constexpr (!std::is_trivially_default_constructible_v<T>)
			{
				for (uint16_t i = 0; i < Capacity; ++i)
					new (&ptrs[slot][i]) T();
			}
			if (slot + 1 > max_slot_count)
				max_slot_count = static_cast<uint16_t>(slot + 1);
		}
		return ptrs[slot];
	}

	inline T *operator[](size_t slot)
	{
		Assert(slot < kDataChunkMaxSlots);
		T *p = ptrs[slot];
		if (unlikely(p == nullptr))
			return allocate_slot(static_cast<uint16_t>(slot));
		return p;
	}

	inline const T *operator[](size_t slot) const
	{
		Assert(slot < kDataChunkMaxSlots);
		const T *p = ptrs[slot];
		if (unlikely(p == nullptr))
			return const_cast<DataChunkColumnBank *>(this)->allocate_slot(static_cast<uint16_t>(slot));
		return p;
	}

	inline const T *try_get(uint16_t slot) const
	{
		return slot < kDataChunkMaxSlots ? ptrs[slot] : nullptr;
	}

	inline T *try_get(uint16_t slot)
	{
		return slot < kDataChunkMaxSlots ? ptrs[slot] : nullptr;
	}

	inline bool has_slot(uint16_t slot) const
	{
		return slot < max_slot_count && ptrs[slot] != nullptr;
	}

	void zero_all(uint16_t row_limit = Capacity)
	{
		const uint16_t n = std::min<uint16_t>(row_limit, Capacity);
		if (n == 0)
			return;
		for (uint16_t i = 0; i < max_slot_count; ++i)
		{
			if (ptrs[i] != nullptr)
				std::memset(ptrs[i], 0, sizeof(T) * n);
		}
	}
};

struct VecConstantSlot {
	::yaap::core::PhysicalType kind = ::yaap::core::PhysicalType::INVALID;
	bool is_null = false;
	union {
		uint64_t raw[2];
		uint8_t u8;
		int16_t i16;
		int32_t i32;
		uint32_t u32;
		int64_t i64;
		NumericWideInt i128;
		float f32;
		double f64;
		VecStringRef str;
	} val{{0, 0}};
};
static_assert(std::is_trivially_copyable_v<VecConstantSlot>);

enum class VecEncodingKind : uint8_t {
	FLAT = 0,
	CONSTANT = 1,
	DICTIONARY = 2,
};

/* Unified, zero-allocation descriptor over a single logical column slot so
 * vectorized kernels resolve encoding/null/data pointers once per chunk. */
struct ColumnVectorView {
	::yaap::core::PhysicalType physical_type = ::yaap::core::PhysicalType::INT32;
	VecEncodingKind encoding = VecEncodingKind::FLAT;
	uint8_t slot = 0;
	uint8_t source_slot = 0;
	const void *flat_data = nullptr;
	const ValidityMask<DEFAULT_CHUNK_SIZE> *validity = nullptr;
	const uint16_t *dict_indices = nullptr;
	const VecConstantSlot *constant = nullptr;
	const char *string_arena_base = nullptr;
};

template <uint16_t Capacity>
struct alignas(kVectorSimdAlignment) DataChunk {
	static void *operator new(std::size_t size)
	{
		return MemoryContextAllocAligned(CurrentMemoryContext, size, alignof(DataChunk), 0);
	}

	static void operator delete(void *ptr) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	static void operator delete(void *ptr, std::size_t) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	uint16_t count;
	DataChunkColumnBank<uint8_t, Capacity> uint8_columns;
	DataChunkColumnBank<int16_t, Capacity> int16_columns;
	DataChunkColumnBank<int32_t, Capacity> int32_columns;
	DataChunkColumnBank<uint32_t, Capacity> uint32_columns;
	DataChunkColumnBank<int64_t, Capacity> int64_columns;
	DataChunkColumnBank<NumericWideInt, Capacity> int128_columns;
	DataChunkColumnBank<float, Capacity> float32_columns;
	DataChunkColumnBank<double, Capacity> double_columns;
	DataChunkColumnBank<VecStringRef, Capacity> string_columns;
	DataChunkColumnBank<ValidityMask<Capacity>, 1> validity_masks;
	DataChunkColumnBank<uint16_t, Capacity> dict_indices;
	VecDictionaryDesc dict[kDataChunkMaxSlots];
	uint64_t constant_slot_mask[3];
	VecConstantSlot constants[kDataChunkMaxSlots];
	SelectionVector sel;
	bool has_selection;
	bool any_dict_active;
	bool any_const_active;
	VolVecVector<char> string_arena;

	DataChunk()
		: count(0),
		  constant_slot_mask{0, 0, 0},
		  has_selection(false),
		  any_dict_active(false),
		  any_const_active(false),
		  string_arena(PgMemoryContextAllocator<char>(CurrentMemoryContext))
	{
		std::memset(dict, 0, sizeof(dict));
		for (uint16_t i = 0; i < kDataChunkMaxSlots; ++i)
			dict[i].ptype = ::yaap::core::PhysicalType::INVALID;
	}

	DataChunk(const DataChunk &other)
		: count(0),
		  constant_slot_mask{0, 0, 0},
		  has_selection(false),
		  any_dict_active(false),
		  any_const_active(false),
		  string_arena(PgMemoryContextAllocator<char>(CurrentMemoryContext))
	{
		std::memset(dict, 0, sizeof(dict));
		for (uint16_t i = 0; i < kDataChunkMaxSlots; ++i)
			dict[i].ptype = ::yaap::core::PhysicalType::INVALID;
		copy_from(other);
	}

	DataChunk &operator=(const DataChunk &other)
	{
		if (this != &other)
			copy_from(other);
		return *this;
	}

	void copy_from(const DataChunk &other)
	{
		count = other.count;
		uint8_columns.copy_active_rows(other.uint8_columns, other.count);
		int16_columns.copy_active_rows(other.int16_columns, other.count);
		int32_columns.copy_active_rows(other.int32_columns, other.count);
		uint32_columns.copy_active_rows(other.uint32_columns, other.count);
		int64_columns.copy_active_rows(other.int64_columns, other.count);
		int128_columns.copy_active_rows(other.int128_columns, other.count);
		float32_columns.copy_active_rows(other.float32_columns, other.count);
		double_columns.copy_active_rows(other.double_columns, other.count);
		string_columns.copy_active_rows(other.string_columns, other.count);
		const uint16_t max_vm_slots = std::max(other.validity_masks.max_slot_count,
											   validity_masks.max_slot_count);
		for (uint16_t slot = 0; slot < max_vm_slots; ++slot)
		{
			const ValidityMask<Capacity> *src = other.validity_masks.try_get(slot);
			if (src != nullptr && !src->all_valid)
				validity(static_cast<uint8_t>(slot)).copy_from(*src, other.count);
			else if (ValidityMask<Capacity> *dst = validity_masks.try_get(slot))
				dst->set_all_valid();
		}

		any_dict_active = other.any_dict_active;
		if (other.any_dict_active)
		{
			const uint16_t dict_rows = other.logical_count();
			dict_indices.copy_active_rows(other.dict_indices, dict_rows);
			std::memcpy(dict, other.dict, sizeof(dict));
		}
		else
		{
			clear_dictionaries();
		}

		any_const_active = other.any_const_active;
		std::memcpy(constant_slot_mask, other.constant_slot_mask, sizeof(constant_slot_mask));
		if (other.any_const_active)
		{
			for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
			{
				if (other.has_constant_bit(static_cast<uint8_t>(slot)))
					constants[slot] = other.constants[slot];
				else
					constants[slot].kind = ::yaap::core::PhysicalType::INVALID;
			}
		}

		has_selection = other.has_selection;
		if (other.has_selection)
		{
			sel.count = other.sel.count;
			if (sel.count > 0)
				std::memcpy(sel.row_ids, other.sel.row_ids, sel.count * sizeof(uint16_t));
		}
		else
		{
			sel.clear();
		}

		string_arena = other.string_arena;
	}

	inline uint16_t logical_count() const
	{
		return has_selection ? sel.count : count;
	}

	inline uint16_t physical_row(uint16_t logical_idx) const
	{
		return has_selection ? sel.row_ids[logical_idx] : logical_idx;
	}

	inline bool has_constant_bit(uint8_t slot) const
	{
		return (constant_slot_mask[slot >> 6] & (uint64_t{1} << (slot & 63u))) != 0;
	}

	inline void set_constant_bit(uint8_t slot)
	{
		constant_slot_mask[slot >> 6] |= (uint64_t{1} << (slot & 63u));
		any_const_active = true;
	}

	inline void clear_constant(uint8_t slot)
	{
		if (!any_const_active || !has_constant_bit(slot))
			return;
		constant_slot_mask[slot >> 6] &= ~(uint64_t{1} << (slot & 63u));
		constants[slot].kind = ::yaap::core::PhysicalType::INVALID;
		constants[slot].is_null = false;
		any_const_active =
			((constant_slot_mask[0] | constant_slot_mask[1] | constant_slot_mask[2]) != 0);
	}

	void clear_constants()
	{
		if (!any_const_active)
			return;
		for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
		{
			if (has_constant_bit(static_cast<uint8_t>(slot)))
			{
				constants[slot].kind = ::yaap::core::PhysicalType::INVALID;
				constants[slot].is_null = false;
			}
		}
		constant_slot_mask[0] = 0;
		constant_slot_mask[1] = 0;
		constant_slot_mask[2] = 0;
		any_const_active = false;
	}

	inline bool is_constant(uint8_t slot) const
	{
		return any_const_active && has_constant_bit(slot);
	}

	inline bool has_any_constant() const
	{
		return any_const_active;
	}

	void set_null_constant(uint8_t slot, ::yaap::core::PhysicalType ptype)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::CanonicalBankType(ptype);
		cs.is_null = true;
		set_constant_bit(slot);
	}

	void set_uint8_constant(uint8_t slot, uint8_t value, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::INT8;
		cs.is_null = null_flag;
		cs.val.u8 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_int16_constant(uint8_t slot, int16_t value, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::INT16;
		cs.is_null = null_flag;
		cs.val.i16 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_int32_constant(uint8_t slot, int32_t value, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::INT32;
		cs.is_null = null_flag;
		cs.val.i32 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_uint32_constant(uint8_t slot, uint32_t value, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::UINT32;
		cs.is_null = null_flag;
		cs.val.u32 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_int64_constant(uint8_t slot, int64_t value, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::INT64;
		cs.is_null = null_flag;
		cs.val.i64 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_int128_constant(uint8_t slot, NumericWideInt value, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::INT128;
		cs.is_null = null_flag;
		cs.val.i128 = null_flag ? WideIntFromInt64(0) : value;
		set_constant_bit(slot);
	}

	void set_float32_constant(uint8_t slot, float value, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::FLOAT32;
		cs.is_null = null_flag;
		cs.val.f32 = null_flag ? 0.0f : value;
		set_constant_bit(slot);
	}

	void set_double_constant(uint8_t slot, double value, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::FLOAT64;
		cs.is_null = null_flag;
		cs.val.f64 = null_flag ? 0.0 : value;
		set_constant_bit(slot);
	}

	void set_string_constant(uint8_t slot, const char *data, uint32_t len, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = ::yaap::core::PhysicalType::STRING;
		cs.is_null = null_flag;
		cs.val.str = null_flag ? VecStringRef{0, 0, 0} : store_string_bytes(data, len);
		set_constant_bit(slot);
	}

	void copy_constant_slot(uint8_t dst_slot, uint8_t src_slot)
	{
		if (dst_slot == src_slot)
			return;
		Assert(is_constant(src_slot));
		clear_dictionary(dst_slot);
		constants[dst_slot] = constants[src_slot];
		set_constant_bit(dst_slot);
	}

	void clear_dictionaries()
	{
		if (!any_dict_active)
			return;
		std::memset(dict, 0, sizeof(dict));
		for (uint16_t i = 0; i < kDataChunkMaxSlots; ++i)
			dict[i].ptype = ::yaap::core::PhysicalType::INVALID;
		any_dict_active = false;
	}

	void reset_lightweight()
	{
		count = 0;
		sel.clear();
		has_selection = false;
		clear_dictionaries();
		clear_constants();
		string_arena.clear();
		for (uint16_t slot = 0; slot < validity_masks.max_slot_count; ++slot)
		{
			if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
				vm->set_all_valid();
		}
	}

	void reset()
	{
		reset_lightweight();
	}

	bool has_any_dictionary() const
	{
		return any_dict_active;
	}

	bool is_encoded() const
	{
		return has_selection || any_const_active || any_dict_active;
	}

	bool has_dictionary(uint8_t slot) const
	{
		return any_dict_active && dict[slot].active;
	}

	void clear_dictionary(uint8_t slot)
	{
		if (!any_dict_active || !dict[slot].active)
			return;
		dict[slot] = VecDictionaryDesc{false, 0, ::yaap::core::PhysicalType::INVALID, 0};
		bool any = false;
		for (uint16_t i = 0; i < kDataChunkMaxSlots; ++i)
		{
			if (dict[i].active)
			{
				any = true;
				break;
			}
		}
		any_dict_active = any;
	}

	void set_dictionary(uint8_t slot,
						::yaap::core::PhysicalType ptype,
						uint8_t source_slot,
						const uint16_t *indices,
						uint16_t logical_n)
	{
		clear_constant(slot);
		dict[slot] = VecDictionaryDesc{true, source_slot, ::yaap::core::CanonicalBankType(ptype), 0};
		any_dict_active = true;
		if (logical_n > 0)
			std::memcpy(dict_indices[slot], indices, logical_n * sizeof(uint16_t));
	}

	uint8_t dictionary_source_slot(uint8_t slot) const
	{
		return dict[slot].source_slot;
	}

	const uint16_t *dictionary_indices(uint8_t slot) const
	{
		return dict[slot].active ? dict_indices.try_get(slot) : nullptr;
	}

	inline ValidityMask<Capacity> &validity(uint8_t slot)
	{
		return validity_masks[slot][0];
	}

	inline const ValidityMask<Capacity> &validity(uint8_t slot) const
	{
		return validity_masks[slot][0];
	}

	inline void set_null(uint8_t slot, uint16_t row_idx)
	{
		validity(slot).set_null(row_idx);
	}

	inline void set_valid(uint8_t slot, uint16_t row_idx)
	{
		if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
			vm->set_valid(row_idx);
	}

	inline void set_row_null(uint8_t slot, uint16_t row_idx, bool is_null_flag)
	{
		if (is_null_flag)
			set_null(slot, row_idx);
		else if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
			vm->set_valid(row_idx);
	}

	inline bool is_null(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].is_null;
		if (unlikely(any_dict_active && dict[slot].active))
			return is_null(dict[slot].source_slot, dict_indices[slot][row_idx]);
		const ValidityMask<Capacity> *vm = validity_masks.try_get(slot);
		return vm != nullptr && vm->row_is_null(row_idx);
	}

	bool column_has_nulls(uint8_t slot, uint16_t row_count) const
	{
		if (row_count == 0)
			return false;
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].is_null;
		if (unlikely(any_dict_active && dict[slot].active))
		{
			const uint8_t src_slot = dict[slot].source_slot;
			const uint16_t *indices = dict_indices.try_get(slot);
			if (indices != nullptr)
			{
				if (is_constant(src_slot))
					return constants[src_slot].is_null;
				const ValidityMask<Capacity> *vm = validity_masks.try_get(src_slot);
				if (vm == nullptr || vm->all_valid)
					return false;
				for (uint16_t r = 0; r < row_count; ++r)
				{
					if (vm->row_is_null(indices[r]))
						return true;
				}
				return false;
			}
		}
		const ValidityMask<Capacity> *vm = validity_masks.try_get(slot);
		return vm != nullptr && vm->has_any_null(row_count);
	}

	uint8_t get_uint8(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.u8;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_uint8(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return uint8_columns[slot][row_idx];
	}

	int16_t get_int16(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.i16;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_int16(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return int16_columns[slot][row_idx];
	}

	int32_t get_int32(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.i32;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_int32(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return int32_columns[slot][row_idx];
	}

	uint32_t get_uint32(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.u32;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_uint32(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return uint32_columns[slot][row_idx];
	}

	int64_t get_int64(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.i64;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_int64(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return int64_columns[slot][row_idx];
	}

	NumericWideInt get_int128(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.i128;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_int128(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return int128_columns[slot][row_idx];
	}

	float get_float32(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.f32;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_float32(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return float32_columns[slot][row_idx];
	}

	double get_double(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.f64;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_double(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return double_columns[slot][row_idx];
	}

	const VecStringRef &get_string_ref(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].val.str;
		if (unlikely(any_dict_active && dict[slot].active))
			return get_string_ref(dict[slot].source_slot, dict_indices[slot][row_idx]);
		return string_columns[slot][row_idx];
	}

	const char *get_string_ptr(uint8_t slot, uint16_t row_idx) const
	{
		return VecStringRefDataPtr(get_string_ref(slot, row_idx), string_arena.data());
	}

	template <typename T>
	void fill_constant_bank(DataChunkColumnBank<T, Capacity> &bank, uint8_t slot, T val, uint16_t n)
	{
		T *dst = bank[slot];
		for (uint16_t r = 0; r < n; ++r)
			dst[r] = val;
	}

	void materialize_constant_slot(uint8_t slot, uint16_t n)
	{
		if (!is_constant(slot))
			return;
		const VecConstantSlot cs = constants[slot];
		clear_constant(slot);
		if (cs.is_null && string_columns.has_slot(slot))
			std::memset(string_columns[slot], 0, n * sizeof(VecStringRef));
		if (cs.is_null)
			validity(slot).set_all_null(n);
		else if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
			vm->set_all_valid();
		switch (::yaap::core::CanonicalBankType(cs.kind))
		{
			case ::yaap::core::PhysicalType::INT8:    fill_constant_bank(uint8_columns, slot, cs.val.u8, n); break;
			case ::yaap::core::PhysicalType::INT16:   fill_constant_bank(int16_columns, slot, cs.val.i16, n); break;
			case ::yaap::core::PhysicalType::INT32:   fill_constant_bank(int32_columns, slot, cs.val.i32, n); break;
			case ::yaap::core::PhysicalType::UINT32:  fill_constant_bank(uint32_columns, slot, cs.val.u32, n); break;
			case ::yaap::core::PhysicalType::INT64:   fill_constant_bank(int64_columns, slot, cs.val.i64, n); break;
			case ::yaap::core::PhysicalType::INT128:  fill_constant_bank(int128_columns, slot, cs.val.i128, n); break;
			case ::yaap::core::PhysicalType::FLOAT32: fill_constant_bank(float32_columns, slot, cs.val.f32, n); break;
			case ::yaap::core::PhysicalType::FLOAT64: fill_constant_bank(double_columns, slot, cs.val.f64, n); break;
			case ::yaap::core::PhysicalType::STRING:  fill_constant_bank(string_columns, slot, cs.val.str, n); break;
			default: break;
		}
	}

	void materialize_constants()
	{
		if (!any_const_active)
			return;
		const uint16_t n = count;
		for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
		{
			if (has_constant_bit(static_cast<uint8_t>(slot)))
				materialize_constant_slot(static_cast<uint8_t>(slot), n);
		}
		any_const_active = false;
	}

	template <typename T>
	void compact_bank_monotonic(DataChunkColumnBank<T, Capacity> &bank,
								const uint16_t *__restrict sids,
								uint16_t first_diff,
								uint16_t selected)
	{
		for (uint16_t slot = 0; slot < bank.max_slot_count; ++slot)
		{
			if (!bank.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
				continue;
			T *col = bank[slot];
			for (uint16_t w = first_diff; w < selected; ++w)
				col[w] = col[sids[w]];
		}
	}

	template <typename T>
	__attribute__((noinline))
	void compact_bank_gather(DataChunkColumnBank<T, Capacity> &bank,
							 const uint16_t *__restrict sids,
							 uint16_t selected)
	{
		T tmp[Capacity];
		for (uint16_t slot = 0; slot < bank.max_slot_count; ++slot)
		{
			if (!bank.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
				continue;
			T *col = bank[slot];
			for (uint16_t i = 0; i < selected; ++i)
				tmp[i] = col[sids[i]];
			std::memcpy(col, tmp, selected * sizeof(T));
		}
	}

	/* Compacts flat columns in-place using `sel` while leaving Constant
	 * Vectors untouched (constants are row-position-invariant). */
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
		if (any_dict_active)
			materialize_dictionaries();

		uint16_t first_diff = 0;
		if (selected <= count)
		{
			while (first_diff < selected && sel.row_ids[first_diff] == first_diff)
				++first_diff;
		}
		const bool is_identity_prefix = (selected <= count && first_diff == selected);

		if (!is_identity_prefix)
		{
			const uint16_t *__restrict sids = sel.row_ids;
			bool monotonic = true;
			for (uint16_t i = first_diff; i < selected; ++i)
			{
				if (sids[i] < i || (i > 0 && sids[i] < sids[i - 1]))
				{
					monotonic = false;
					break;
				}
			}

			if (monotonic)
			{
				compact_bank_monotonic(uint8_columns, sids, first_diff, selected);
				compact_bank_monotonic(int16_columns, sids, first_diff, selected);
				compact_bank_monotonic(int32_columns, sids, first_diff, selected);
				compact_bank_monotonic(uint32_columns, sids, first_diff, selected);
				compact_bank_monotonic(int64_columns, sids, first_diff, selected);
				compact_bank_monotonic(int128_columns, sids, first_diff, selected);
				compact_bank_monotonic(float32_columns, sids, first_diff, selected);
				compact_bank_monotonic(double_columns, sids, first_diff, selected);
				compact_bank_monotonic(string_columns, sids, first_diff, selected);
			}
			else
			{
				compact_bank_gather(uint8_columns, sids, selected);
				compact_bank_gather(int16_columns, sids, selected);
				compact_bank_gather(int32_columns, sids, selected);
				compact_bank_gather(uint32_columns, sids, selected);
				compact_bank_gather(int64_columns, sids, selected);
				compact_bank_gather(int128_columns, sids, selected);
				compact_bank_gather(float32_columns, sids, selected);
				compact_bank_gather(double_columns, sids, selected);
				compact_bank_gather(string_columns, sids, selected);
			}
			for (uint16_t slot = 0; slot < validity_masks.max_slot_count; ++slot)
			{
				if (validity_masks.has_slot(slot) && !is_constant(static_cast<uint8_t>(slot)))
					validity_masks[slot]->compact_selection(sel.row_ids, selected);
			}
		}
		else
		{
			for (uint16_t slot = 0; slot < validity_masks.max_slot_count; ++slot)
			{
				if (validity_masks.has_slot(slot) && !is_constant(static_cast<uint8_t>(slot)))
					validity_masks[slot]->recompute_all_valid(selected);
			}
		}

		count = selected;
		sel.clear();
		has_selection = false;
	}

	template <typename T, typename GetterFn>
	__attribute__((noinline))
	void materialize_dict_bank_slot(uint8_t slot,
									DataChunkColumnBank<T, Capacity> &bank,
									uint16_t n,
									GetterFn &&getter)
	{
		T tmp[Capacity];
		ValidityMask<Capacity> vtmp;
		for (uint16_t r = 0; r < n; ++r)
		{
			tmp[r] = getter(slot, r);
			if (is_null(slot, r))
				vtmp.set_null(r);
		}
		clear_dictionary(slot);
		if (n > 0)
			std::memcpy(bank[slot], tmp, n * sizeof(T));
		if (!vtmp.all_valid)
			validity(slot).copy_from(vtmp, n);
		else if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
			vm->set_all_valid();
	}

	void materialize_dictionary_slot(uint8_t slot, uint16_t n)
	{
		if (!has_dictionary(slot))
			return;
		const auto ptype = ::yaap::core::CanonicalBankType(dict[slot].ptype);
		switch (ptype)
		{
			case ::yaap::core::PhysicalType::INT8:
				materialize_dict_bank_slot(slot, uint8_columns, n,
					[this](uint8_t s, uint16_t r) { return get_uint8(s, r); });
				break;
			case ::yaap::core::PhysicalType::INT16:
				materialize_dict_bank_slot(slot, int16_columns, n,
					[this](uint8_t s, uint16_t r) { return get_int16(s, r); });
				break;
			case ::yaap::core::PhysicalType::INT32:
				materialize_dict_bank_slot(slot, int32_columns, n,
					[this](uint8_t s, uint16_t r) { return get_int32(s, r); });
				break;
			case ::yaap::core::PhysicalType::UINT32:
				materialize_dict_bank_slot(slot, uint32_columns, n,
					[this](uint8_t s, uint16_t r) { return get_uint32(s, r); });
				break;
			case ::yaap::core::PhysicalType::INT64:
				materialize_dict_bank_slot(slot, int64_columns, n,
					[this](uint8_t s, uint16_t r) { return get_int64(s, r); });
				break;
			case ::yaap::core::PhysicalType::INT128:
				materialize_dict_bank_slot(slot, int128_columns, n,
					[this](uint8_t s, uint16_t r) { return get_int128(s, r); });
				break;
			case ::yaap::core::PhysicalType::FLOAT32:
				materialize_dict_bank_slot(slot, float32_columns, n,
					[this](uint8_t s, uint16_t r) { return get_float32(s, r); });
				break;
			case ::yaap::core::PhysicalType::FLOAT64:
				materialize_dict_bank_slot(slot, double_columns, n,
					[this](uint8_t s, uint16_t r) { return get_double(s, r); });
				break;
			case ::yaap::core::PhysicalType::STRING:
				materialize_dict_bank_slot(slot, string_columns, n,
					[this](uint8_t s, uint16_t r) { return get_string_ref(s, r); });
				break;
			default:
				clear_dictionary(slot);
				break;
		}
	}

	void materialize_dictionary(uint8_t slot)
	{
		materialize_dictionary_slot(slot, count);
	}

	void materialize_dictionaries()
	{
		if (!any_dict_active)
			return;
		const uint16_t n = count;
		for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
		{
			if (dict[slot].active)
				materialize_dictionary_slot(static_cast<uint8_t>(slot), n);
		}
		any_dict_active = false;
	}

	/* Normalizes any SelectionVector, Dictionary Vector, or Constant Vector
	 * into dense [0..count) flat arrays for consumers expecting flat columns. */
	void flatten()
	{
		if (any_dict_active)
			materialize_dictionaries();
		if (has_selection)
			compact_selection();
		if (any_const_active)
			materialize_constants();
	}

	VecStringRef store_string_bytes(const char *data, uint32_t len)
	{
		VecStringRef ref{len, 0, 0};

		if (len == 0 || data == nullptr)
			return ref;
		if (len > 65536)
			elog(ERROR, "pg_yaap suspicious string length %u while materializing DataChunk", len);
		std::memcpy(&ref.prefix, data, len > 8 ? 8 : len);
		if (len <= 8)
		{
			ref.offset = kVecStringInlineOffset;
			return ref;
		}
		ref.offset = static_cast<uint32_t>(string_arena.size());
		string_arena.insert(string_arena.end(), data, data + len);
		return ref;
	}

	const char *get_string_ptr(const VecStringRef &ref) const
	{
		return VecStringRefDataPtr(ref, string_arena.data());
	}

	ColumnVectorView vector_view(uint8_t slot, ::yaap::core::PhysicalType ptype) const
	{
		const ::yaap::core::PhysicalType bank = ::yaap::core::CanonicalBankType(ptype);
		ColumnVectorView v{};
		v.physical_type = bank;
		v.slot = slot;
		v.source_slot = slot;
		v.string_arena_base = string_arena.data();
		if (unlikely(any_const_active && has_constant_bit(slot)))
		{
			v.encoding = VecEncodingKind::CONSTANT;
			v.constant = &constants[slot];
			return v;
		}
		if (unlikely(any_dict_active && dict[slot].active))
		{
			v.encoding = VecEncodingKind::DICTIONARY;
			v.source_slot = dict[slot].source_slot;
			v.dict_indices = dict_indices.try_get(slot);
		}
		v.validity = validity_masks.try_get(v.source_slot);
		switch (bank)
		{
			case ::yaap::core::PhysicalType::INT8:    v.flat_data = uint8_columns.try_get(v.source_slot); break;
			case ::yaap::core::PhysicalType::INT16:   v.flat_data = int16_columns.try_get(v.source_slot); break;
			case ::yaap::core::PhysicalType::INT32:   v.flat_data = int32_columns.try_get(v.source_slot); break;
			case ::yaap::core::PhysicalType::UINT32:  v.flat_data = uint32_columns.try_get(v.source_slot); break;
			case ::yaap::core::PhysicalType::INT64:   v.flat_data = int64_columns.try_get(v.source_slot); break;
			case ::yaap::core::PhysicalType::INT128:  v.flat_data = int128_columns.try_get(v.source_slot); break;
			case ::yaap::core::PhysicalType::FLOAT32: v.flat_data = float32_columns.try_get(v.source_slot); break;
			case ::yaap::core::PhysicalType::FLOAT64: v.flat_data = double_columns.try_get(v.source_slot); break;
			case ::yaap::core::PhysicalType::STRING:  v.flat_data = string_columns.try_get(v.source_slot); break;
			default: break;
		}
		return v;
	}

	void get_double_ptrs(double **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = double_columns[i]; }
	void get_int64_ptrs(int64_t **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = int64_columns[i]; }
	void get_int32_ptrs(int32_t **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = int32_columns[i]; }
	void get_string_ptrs(VecStringRef **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = string_columns[i]; }
};

static_assert(sizeof(DataChunk<DEFAULT_CHUNK_SIZE>) < 64u * 1024u,
			  "DataChunk<2048> metadata must remain under 64 KB");

static constexpr int kMaxDeformTargets = kDataChunkMaxSlots;
struct DeformTarget {
	int att_index;
	uint16_t dst_col;
	yaap::adapter::postgres::PgDeformKind decode_kind;
	uint16_t fixed_byte_len = 0;
	uint8_t chunk_slot = 0;
};
struct DeformProgram {
	int ntargets;
	int last_att_index;
	DeformTarget targets[kMaxDeformTargets];
	void reset() { ntargets = 0; last_att_index = -1; }
	void add_target(int att, int dst, yaap::adapter::postgres::PgDeformKind k, uint16_t fixed_len = 0, uint8_t chunk_slot = 0) {
		if (ntargets < kMaxDeformTargets)
			targets[ntargets++] = {att, static_cast<uint16_t>(dst), k, fixed_len, chunk_slot};
	}
	void finalize() {
		for (int i = 1; i < ntargets; i++) {
			DeformTarget key = targets[i];
			int j = i - 1;
			while (j >= 0 && targets[j].att_index > key.att_index) {
				targets[j + 1] = targets[j];
				j--;
			}
			targets[j + 1] = key;
		}
		last_att_index = (ntargets > 0) ? targets[ntargets - 1].att_index : -1;
	}
};
struct DeformBindings { void *columns_data[kMaxDeformTargets]; ValidityMask<DEFAULT_CHUNK_SIZE> *columns_validity[kMaxDeformTargets]; int ncolumns; DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk; };
typedef void (*JitDeformFunc)(HeapTupleHeader tuphdr, void **col_data_ptrs, void **col_validity_ptrs, uint32 row_idx, DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk);
typedef void (*JitDeformBatchFunc)(const HeapTupleHeader *tuphdrs, uint32 n, void **col_data_ptrs, void **col_validity_ptrs, uint32 base_row_idx, DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk);

} // namespace pg_yaap
