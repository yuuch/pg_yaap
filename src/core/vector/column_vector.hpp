#pragma once

#include "vector/allocator.hpp"
#include "vector/string_view.hpp"
#include "vector/vector_buffer.hpp"
#include "types/decimal.hpp"
#include "types/physical_type.hpp"
#include "util/validity_mask.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

namespace yaap::core {

enum class VecEncodingKind : uint8_t {
	FLAT = 0,
	CONSTANT = 1,
	DICTIONARY = 2,
};

struct VecConstantSlot {
	PhysicalType kind = PhysicalType::INVALID;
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
		YaapStringView str;
	} val{{0, 0}};
};
static_assert(std::is_trivially_copyable_v<VecConstantSlot>,
			  "VecConstantSlot must remain trivially copyable");

/*
 * Unified ("Orrified") read-only view over any FLAT, CONSTANT, or DICTIONARY
 * ColumnVector so generic kernels and hash/agg loops can decode any encoding
 * through a single branchless index & validity interface.
 */
struct UnifiedVectorView {
	const void *data = nullptr;
	const EvalValidityMask *validity = nullptr;
	const uint16_t *sel = nullptr;
	PhysicalType ptype = PhysicalType::INVALID;
	VecEncodingKind encoding = VecEncodingKind::FLAT;
	bool is_constant = false;
	bool is_constant_null = false;
	uint16_t dict_size = 0;

	inline uint16_t ResolvedIndex(uint16_t row) const noexcept
	{
		if (__builtin_expect(is_constant, 0))
			return 0;
		return sel != nullptr ? sel[row] : row;
	}

	inline bool RowIsValid(uint16_t row) const noexcept
	{
		if (__builtin_expect(is_constant, 0))
			return !is_constant_null;
		if (validity == nullptr || validity->all_valid)
			return true;
		const uint16_t idx = sel != nullptr ? sel[row] : row;
		return validity->row_is_valid(idx);
	}

	inline bool RowIsNull(uint16_t row) const noexcept
	{
		return !RowIsValid(row);
	}

	template <typename T>
	inline const T &ValueAt(uint16_t row) const noexcept
	{
		return static_cast<const T *>(data)[ResolvedIndex(row)];
	}
};

template <typename T>
inline constexpr PhysicalType
PhysicalTypeForCppType() noexcept
{
	if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, bool>)
		return PhysicalType::INT8;
	else if constexpr (std::is_same_v<T, int16_t>)
		return PhysicalType::INT16;
	else if constexpr (std::is_same_v<T, int32_t>)
		return PhysicalType::INT32;
	else if constexpr (std::is_same_v<T, uint32_t>)
		return PhysicalType::UINT32;
	else if constexpr (std::is_same_v<T, int64_t>)
		return PhysicalType::INT64;
	else if constexpr (std::is_same_v<T, NumericWideInt>)
		return PhysicalType::INT128;
	else if constexpr (std::is_same_v<T, float>)
		return PhysicalType::FLOAT32;
	else if constexpr (std::is_same_v<T, double>)
		return PhysicalType::FLOAT64;
	else if constexpr (std::is_same_v<T, YaapStringView>)
		return PhysicalType::STRING;
	else
		return PhysicalType::INVALID;
}

template <typename T>
concept ColumnVectorElement = (PhysicalTypeForCppType<T>() != PhysicalType::INVALID);

/*
 * Self-contained vectorized column (DuckDB Vector + Velox BaseVector/FlatVector
 * hybrid) owning or sharing its primary value buffer, lazy null bitmap,
 * optional dictionary selection buffer, and string heap buffer(s).
 *
 * Key invariants:
 *   1. Non-virtual value-type object (~96 bytes) with non-atomic intrusive
 *      BufferPtr references into VectorBufferPool.
 *   2. validity_buf_ == nullptr represents a 100% NOT NULL column with zero
 *      allocation and zero memset cost across resets.
 *   3. Copy-on-Write (EnsureWritableFlat / EnsureWritableValidity): mutating a
 *      shared buffer (RefCount > 1) allocates a fresh slab from pool_ without
 *      disturbing upstream/sibling Reference()d vectors.
 *   4. Single-level DICTIONARY invariant: Slice() over an existing DICTIONARY
 *      vector composes indices into a flat uint16_t selection buffer so
 *      DICTIONARY vectors never form multi-hop chains or cross-slot hazards.
 */
class ColumnVector {
public:
	static constexpr uint8_t kFlagDecMayHaveSpecial = 1u << 0;

	ColumnVector() noexcept = default;

	explicit ColumnVector(VectorBufferPool *pool,
						  PhysicalType ptype = PhysicalType::INVALID,
						  uint16_t capacity = kDefaultChunkCapacity)
		: pool_(pool),
		  capacity_(capacity == 0 ? kDefaultChunkCapacity : capacity),
		  string_bufs_(pool != nullptr ? pool->resource().ops : GetDefaultChunkAllocatorOps(),
					   pool != nullptr ? pool->resource().context : nullptr)
	{
		if (ptype != PhysicalType::INVALID)
			InitializeFlat(ptype, false);
	}

	ColumnVector(const ColumnVector &other)
		: pool_(other.pool_),
		  ptype_(other.ptype_),
		  encoding_(other.encoding_),
		  flags_(other.flags_),
		  dict_size_(other.dict_size_),
		  capacity_(other.capacity_),
		  const_slot_(other.const_slot_),
		  data_buf_(other.data_buf_),
		  validity_buf_(other.validity_buf_),
		  sel_buf_(other.sel_buf_),
		  string_bufs_(other.string_bufs_),
		  string_bytes_(other.string_bytes_)
	{
	}

	ColumnVector(ColumnVector &&other) noexcept = default;
	ColumnVector &operator=(const ColumnVector &other) = default;
	ColumnVector &operator=(ColumnVector &&other) noexcept = default;
	~ColumnVector() noexcept = default;

	inline void BindPool(VectorBufferPool *pool) noexcept { pool_ = pool; }
	inline VectorBufferPool *pool() const noexcept { return pool_; }

	inline PhysicalType ptype() const noexcept { return ptype_; }
	inline VecEncodingKind encoding() const noexcept { return encoding_; }
	inline uint16_t capacity() const noexcept { return capacity_; }
	inline bool is_active() const noexcept { return ptype_ != PhysicalType::INVALID; }
	inline bool is_flat() const noexcept { return encoding_ == VecEncodingKind::FLAT; }
	inline bool is_constant() const noexcept { return encoding_ == VecEncodingKind::CONSTANT; }
	inline bool is_dictionary() const noexcept { return encoding_ == VecEncodingKind::DICTIONARY; }

	inline bool dec_may_have_special() const noexcept
	{
		return (flags_ & kFlagDecMayHaveSpecial) != 0;
	}

	inline void set_dec_may_have_special(bool may) noexcept
	{
		if (may)
			flags_ |= kFlagDecMayHaveSpecial;
		else
			flags_ &= static_cast<uint8_t>(~kFlagDecMayHaveSpecial);
	}

	/* Lightweight batch reset keeping unique primary/validity/<=1MiB string
	 * buffers attached at stable addresses while detaching any shared CoW buffers. */
	void PrepareForReuse() noexcept;

	/* Full release returning all buffers to VectorBufferPool and marking slot inactive. */
	void ReleaseAll() noexcept;

	/* Initialize or switch this vector to a writable FLAT vector of `ptype`. */
	void InitializeFlat(PhysicalType ptype, bool zero_data = false);

	/* Ensure this vector is a uniquely-owned writable FLAT buffer of `ptype`.
	 * If `preserve_rows > 0` and the vector currently holds active values of the
	 * same canonical bank type (in CONSTANT, DICTIONARY, or shared FLAT form),
	 * materializes/copies `[0..preserve_rows)` into the writable flat buffer. */
	void *EnsureWritableFlatBytes(PhysicalType ptype,
								  uint16_t preserve_rows = 0,
								  bool zero_on_fresh = false);

	template <ColumnVectorElement T>
	inline T *EnsureWritableFlat(uint16_t preserve_rows = 0, bool zero_on_fresh = false)
	{
		constexpr PhysicalType kBank = PhysicalTypeForCppType<T>();
		if (__builtin_expect(ptype_ == kBank &&
							 encoding_ == VecEncodingKind::FLAT &&
							 data_buf_.IsUnique(), 1))
		{
			return data_buf_.as<T>();
		}
		return static_cast<T *>(EnsureWritableFlatBytes(kBank, preserve_rows, zero_on_fresh));
	}

	template <ColumnVectorElement T>
	inline const T *TryFlatData() const noexcept
	{
		constexpr PhysicalType kBank = PhysicalTypeForCppType<T>();
		if (ptype_ != kBank || encoding_ != VecEncodingKind::FLAT || !data_buf_)
			return nullptr;
		return data_buf_.as<const T>();
	}

	/* Non-owning read-only span over `row_count` FLAT elements (empty if not FLAT or mismatched bank).
	 * Callers must pass the chunk's logical/physical row count because ColumnVector tracks buffer capacity. */
	template <ColumnVectorElement T>
	inline std::span<const T> TryFlatSpan(uint16_t row_count) const noexcept
	{
		const T *ptr = TryFlatData<T>();
		if (ptr == nullptr || row_count == 0)
			return {};
		assert(row_count <= capacity_);
		return std::span<const T>{ptr, row_count};
	}

	/* Returns read-only payload buffer for FLAT or DICTIONARY (underlying dict domain) vectors
	 * without triggering Copy-on-Write on shared buffers. */
	template <ColumnVectorElement T>
	inline const T *TryPayloadData() const noexcept
	{
		constexpr PhysicalType kBank = PhysicalTypeForCppType<T>();
		if (ptype_ != kBank || encoding_ == VecEncodingKind::CONSTANT || !data_buf_)
			return nullptr;
		return data_buf_.as<const T>();
	}

	template <ColumnVectorElement T>
	inline std::span<const T> TryPayloadSpan(uint16_t elem_count) const noexcept
	{
		const T *ptr = TryPayloadData<T>();
		if (ptr == nullptr || elem_count == 0)
			return {};
		assert(elem_count <= capacity_);
		return std::span<const T>{ptr, elem_count};
	}

	/* Returns read-only flat data pointer without triggering Copy-on-Write on
	 * shared FLAT buffers; flattens DICTIONARY/CONSTANT if needed. */
	template <ColumnVectorElement T>
	inline const T *ReadFlat(uint16_t logical_count = kDefaultChunkCapacity)
	{
		constexpr PhysicalType kBank = PhysicalTypeForCppType<T>();
		if (__builtin_expect(ptype_ == kBank &&
							 encoding_ == VecEncodingKind::FLAT &&
							 data_buf_ != nullptr, 1))
		{
			return data_buf_.as<const T>();
		}
		if (ptype_ == kBank && encoding_ != VecEncodingKind::FLAT)
		{
			Flatten(logical_count);
			return data_buf_.as<const T>();
		}
		return static_cast<const T *>(EnsureWritableFlatBytes(kBank, 0, true));
	}

	/* Converts an already-populated FLAT dictionary domain buffer on this vector
	 * into a DICTIONARY vector by attaching `sel_buffer` and `dict_domain_size`. */
	inline void AttachDictionarySelection(const BufferPtr &sel_buffer, uint16_t dict_domain_size) noexcept
	{
		assert(ptype_ != PhysicalType::INVALID && data_buf_ != nullptr && sel_buffer != nullptr);
		const_slot_ = VecConstantSlot{};
		sel_buf_ = sel_buffer;
		dict_size_ = dict_domain_size;
		encoding_ = VecEncodingKind::DICTIONARY;
	}

	inline const void *raw_data() const noexcept
	{
		if (encoding_ == VecEncodingKind::CONSTANT)
			return &const_slot_.val;
		return data_buf_ ? data_buf_.data() : nullptr;
	}

	inline const BufferPtr &data_buf() const noexcept { return data_buf_; }
	inline const BufferPtr &validity_buf() const noexcept { return validity_buf_; }
	inline const BufferPtr &sel_buf() const noexcept { return sel_buf_; }
	inline const StringBufferList &string_bufs() const noexcept { return string_bufs_; }
	inline size_t string_bytes() const noexcept { return string_bytes_; }

	/* ---- Lazy Null / Validity Management ---- */
	inline const EvalValidityMask *try_validity() const noexcept
	{
		return validity_buf_ ? validity_buf_.as<const EvalValidityMask>() : nullptr;
	}

	EvalValidityMask &EnsureWritableValidity(uint16_t preserve_rows = kDefaultChunkCapacity);

	inline void ResetValidityAllValid() noexcept
	{
		if (!validity_buf_)
			return;
		if (validity_buf_.IsUnique())
			validity_buf_.as<EvalValidityMask>()->set_all_valid();
		else
			validity_buf_.Reset();
	}

	inline void SetNull(uint16_t row)
	{
		assert(encoding_ == VecEncodingKind::FLAT);
		EnsureWritableValidity().set_null(row);
	}

	inline void SetValid(uint16_t row) noexcept
	{
		if (!validity_buf_)
			return;
		EnsureWritableValidity().set_valid(row);
	}

	inline void SetRowNull(uint16_t row, bool is_null_flag)
	{
		if (is_null_flag)
			SetNull(row);
		else
			SetValid(row);
	}

	inline bool IsNull(uint16_t row) const noexcept
	{
		if (__builtin_expect(encoding_ == VecEncodingKind::CONSTANT, 0))
			return const_slot_.is_null;
		if (!validity_buf_)
			return false;
		const auto *vm = validity_buf_.as<const EvalValidityMask>();
		if (vm->all_valid)
			return false;
		const uint16_t idx =
			(__builtin_expect(encoding_ == VecEncodingKind::DICTIONARY, 0) && sel_buf_)
				? sel_buf_.as<const uint16_t>()[row]
				: row;
		return vm->row_is_null(idx);
	}

	bool HasNulls(uint16_t row_count) const noexcept;

	/* ---- Constant Encoding ---- */
	inline const VecConstantSlot &constant_slot() const noexcept { return const_slot_; }
	inline bool ConstantIsNull() const noexcept { return const_slot_.is_null; }

	void SetNullConstant(PhysicalType ptype) noexcept;
	void SetUInt8Constant(uint8_t value, bool is_null = false) noexcept;
	void SetInt16Constant(int16_t value, bool is_null = false) noexcept;
	void SetInt32Constant(int32_t value, bool is_null = false) noexcept;
	void SetUInt32Constant(uint32_t value, bool is_null = false) noexcept;
	void SetInt64Constant(int64_t value, bool is_null = false) noexcept;
	void SetInt128Constant(NumericWideInt value, bool is_null = false) noexcept;
	void SetFloat32Constant(float value, bool is_null = false) noexcept;
	void SetDoubleConstant(double value, bool is_null = false) noexcept;
	void SetStringConstant(const char *data, uint32_t len, bool is_null = false);
	void SetStringViewConstant(const YaapStringView &sv,
							   const StringBufferList *owner_bufs = nullptr,
							   bool is_null = false);

	/* ---- Zero-Copy Reference, Dictionary Slice & Materialization ---- */
	void Reference(const ColumnVector &other);

	void Slice(const ColumnVector &source,
			   const BufferPtr &sel_buffer,
			   uint16_t sel_count,
			   uint16_t dict_domain_size = 0);

	void Slice(const ColumnVector &source,
			   const uint16_t *indices,
			   uint16_t sel_count,
			   uint16_t dict_domain_size = 0);

	inline const uint16_t *dict_indices() const noexcept
	{
		return (encoding_ == VecEncodingKind::DICTIONARY && sel_buf_)
			? sel_buf_.as<const uint16_t>()
			: nullptr;
	}

	inline uint16_t dict_size() const noexcept { return dict_size_; }

	/* Materializes CONSTANT or DICTIONARY in-place into unique FLAT storage. */
	void Flatten(uint16_t logical_count);

	/* Deep-copies `row_count` active rows from `other` into unique storage owned by `this`. */
	void DeepCopyFrom(const ColumnVector &other, uint16_t row_count);

	/* Compacts this column according to `sids[0..selected)`. */
	void CompactSelection(const uint16_t *sids,
						  uint16_t selected,
						  uint16_t first_diff,
						  bool is_identity_prefix,
						  bool monotonic);

	UnifiedVectorView ToUnifiedView() const noexcept;

	/* ---- Typed Row Getters (decode FLAT / CONSTANT / DICTIONARY transparently) ---- */
	template <ColumnVectorElement T>
	inline T GetValue(uint16_t row_idx) const noexcept
	{
		if (__builtin_expect(encoding_ == VecEncodingKind::CONSTANT, 0))
		{
			if constexpr (std::is_same_v<T, uint8_t>)
				return const_slot_.val.u8;
			else if constexpr (std::is_same_v<T, int16_t>)
				return const_slot_.val.i16;
			else if constexpr (std::is_same_v<T, int32_t>)
				return const_slot_.val.i32;
			else if constexpr (std::is_same_v<T, uint32_t>)
				return const_slot_.val.u32;
			else if constexpr (std::is_same_v<T, int64_t>)
				return const_slot_.val.i64;
			else if constexpr (std::is_same_v<T, NumericWideInt>)
				return const_slot_.val.i128;
			else if constexpr (std::is_same_v<T, float>)
				return const_slot_.val.f32;
			else if constexpr (std::is_same_v<T, double>)
				return const_slot_.val.f64;
			else if constexpr (std::is_same_v<T, YaapStringView>)
				return const_slot_.val.str;
		}
		assert(data_buf_ != nullptr);
		const uint16_t idx =
			(__builtin_expect(encoding_ == VecEncodingKind::DICTIONARY, 0) && sel_buf_)
				? sel_buf_.as<const uint16_t>()[row_idx]
				: row_idx;
		return data_buf_.as<const T>()[idx];
	}

	inline const YaapStringView &GetStringRef(uint16_t row_idx) const noexcept
	{
		if (__builtin_expect(encoding_ == VecEncodingKind::CONSTANT, 0))
			return const_slot_.val.str;
		assert(data_buf_ != nullptr);
		const uint16_t idx =
			(__builtin_expect(encoding_ == VecEncodingKind::DICTIONARY, 0) && sel_buf_)
				? sel_buf_.as<const uint16_t>()[row_idx]
				: row_idx;
		return data_buf_.as<const YaapStringView>()[idx];
	}

	/* ---- String Heap Operations ---- */
	YaapStringView StoreString(const char *data, uint32_t len);

	inline void ShareStringBuffer(const BufferPtr &buf)
	{
		string_bufs_.AddSharedRef(buf);
	}

	inline void ShareStringBuffersFrom(const ColumnVector &other)
	{
		string_bufs_.AddSharedRefsFrom(other.string_bufs_);
	}

	inline void ShareStringBuffers(const StringBufferList &list)
	{
		string_bufs_.AddSharedRefsFrom(list);
	}

	char *ReserveStringHeap(uint32_t min_bytes, uint32_t &out_avail);
	void CommitStringHeap(uint32_t written_bytes) noexcept;

private:
	VectorBufferPool &EnsurePool();

	VectorBufferPool *pool_ = nullptr;
	PhysicalType ptype_ = PhysicalType::INVALID;
	VecEncodingKind encoding_ = VecEncodingKind::FLAT;
	uint8_t flags_ = kFlagDecMayHaveSpecial;
	uint16_t dict_size_ = 0;
	uint16_t capacity_ = kDefaultChunkCapacity;
	VecConstantSlot const_slot_{};
	BufferPtr data_buf_;
	BufferPtr validity_buf_;
	BufferPtr sel_buf_;
	StringBufferList string_bufs_;
	size_t string_bytes_ = 0;
	VectorBufferPoolPtr fallback_pool_;
};

}  // namespace yaap::core
