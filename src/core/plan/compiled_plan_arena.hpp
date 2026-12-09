#pragma once

/*
 * core/plan/compiled_plan_arena.hpp
 *
 * 64-byte aligned, relocatable in-memory arena and RelSlice<T>/RelOffset
 * relative-offset primitives for CompiledPhysicalPlan images.
 *
 * Strictly PostgreSQL-free (lives in libyaap_core). Designed for same-binary,
 * same-host CachedPlan storage and single-memcpy cross-process DSA publication.
 */

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "expression/expr_executor.hpp"
#include "vector/allocator.hpp"

namespace yaap::core {

inline constexpr size_t   kCompiledPlanAlignment = 64;
inline constexpr uint32_t kCompiledPlanMagic     = 0x50414159u; /* 'YAAP' */
inline constexpr uint32_t kMaxCompiledPlanBytes  = 256u * 1024u * 1024u; /* 256 MiB safety cap */

/*
 * RelSlice<T>: 32-bit byte-offset slice relative to the 64B-aligned image base.
 * Enforces strict relocatability at compile time so no raw pointers, STL
 * containers, or polymorphic objects can ever enter a compiled plan image.
 */
template <typename T>
struct RelSlice {
	static_assert(std::is_trivially_copyable_v<T>,
	              "RelSlice<T> requires trivially copyable T");
	static_assert(std::is_trivially_destructible_v<T>,
	              "RelSlice<T> requires trivially destructible T");
	static_assert(std::is_standard_layout_v<T>,
	              "RelSlice<T> requires standard-layout T");
	static_assert(!std::is_polymorphic_v<T>,
	              "RelSlice<T> forbids polymorphic types");
	static_assert(alignof(T) <= kCompiledPlanAlignment,
	              "RelSlice<T> alignment exceeds 64-byte arena base alignment");

	uint32_t byte_offset = 0; /* 0 = empty slice */
	uint32_t count       = 0;

	constexpr bool empty() const noexcept { return count == 0 || byte_offset == 0; }

	const T *Resolve(const void *image_base, uint32_t total_bytes) const noexcept {
		if (empty())
			return nullptr;
		assert(image_base != nullptr);
		assert(reinterpret_cast<uintptr_t>(image_base) % kCompiledPlanAlignment == 0);
		const uint64_t end_off = static_cast<uint64_t>(byte_offset) +
		                         static_cast<uint64_t>(count) * sizeof(T);
		assert(end_off <= total_bytes);
		(void) end_off;
		(void) total_bytes;
		const auto *ptr = static_cast<const uint8_t *>(image_base) + byte_offset;
		assert(reinterpret_cast<uintptr_t>(ptr) % alignof(T) == 0);
		return reinterpret_cast<const T *>(ptr);
	}
};

static_assert(std::is_trivially_copyable_v<RelSlice<uint32_t>>);
static_assert(std::is_standard_layout_v<RelSlice<uint32_t>>);

/*
 * RelOffset: Strongly-typed 32-bit byte offset relative to the 64B-aligned
 * CompiledPlanImage base (for single POD or flexible-array-member structures
 * such as SchemaDescriptor or TupleDataLayout). Intentionally NOT implicitly
 * convertible to integer or pointer/dsa_pointer types.
 */
struct RelOffset {
	uint32_t byte_offset = 0; /* 0 = empty / null */

	constexpr bool empty() const noexcept { return byte_offset == 0; }

	const void *ResolveRaw(const void *image_base,
	                       uint32_t total_bytes,
	                       size_t min_bytes = 1,
	                       size_t align = 1) const noexcept {
		if (empty())
			return nullptr;
		assert(image_base != nullptr);
		assert(reinterpret_cast<uintptr_t>(image_base) % kCompiledPlanAlignment == 0);
		const uint64_t end_off = static_cast<uint64_t>(byte_offset) +
		                         static_cast<uint64_t>(min_bytes);
		assert(end_off <= total_bytes);
		(void) end_off;
		(void) total_bytes;
		const auto *ptr = static_cast<const uint8_t *>(image_base) + byte_offset;
		assert(reinterpret_cast<uintptr_t>(ptr) % align == 0);
		(void) align;
		return ptr;
	}

	template <typename T>
	const T *Resolve(const void *image_base, uint32_t total_bytes) const noexcept {
		static_assert(std::is_trivially_copyable_v<T>);
		static_assert(std::is_standard_layout_v<T>);
		static_assert(alignof(T) <= kCompiledPlanAlignment);
		return static_cast<const T *>(ResolveRaw(image_base, total_bytes, sizeof(T), alignof(T)));
	}
};

static_assert(std::is_trivially_copyable_v<RelOffset>);
static_assert(std::is_standard_layout_v<RelOffset>);

/*
 * FlatExprProgramDesc: Arena-packed equivalent of yaap::core::ExprProgram.
 * Zero per-vector DSA allocations; unpacked directly from the plan image base.
 */
struct FlatExprProgramDesc {
	RelSlice<BoundExprDesc>             exprs;
	RelSlice<SerializedExprStep>        steps;
	RelSlice<StepOperand>               extra_args;
	RelSlice<char>                      const_bytes;
	RelSlice<SerializedFunctionBinding> func_bindings;
	RelSlice<uint8_t>                   host_func_blob;
	uint16_t                            max_scratch_slots = 0;
	uint16_t                            _pad0 = 0;
};

static_assert(std::is_trivially_copyable_v<FlatExprProgramDesc>);
static_assert(std::is_standard_layout_v<FlatExprProgramDesc>);

/*
 * AlignedByteBuffer: Owns a 64-byte aligned contiguous byte allocation.
 * Unlike std::vector<uint8_t>, base alignment is guaranteed >= 64 bytes.
 */
class AlignedByteBuffer {
public:
	AlignedByteBuffer() noexcept : res_(ChunkMemoryResource::Default()) {}
	explicit AlignedByteBuffer(ChunkMemoryResource res) noexcept : res_(res) {}
	~AlignedByteBuffer() { Reset(); }

	AlignedByteBuffer(const AlignedByteBuffer &) = delete;
	AlignedByteBuffer &operator=(const AlignedByteBuffer &) = delete;

	AlignedByteBuffer(AlignedByteBuffer &&other) noexcept
		: data_(other.data_), size_(other.size_), capacity_(other.capacity_), res_(other.res_) {
		other.data_ = nullptr;
		other.size_ = 0;
		other.capacity_ = 0;
	}

	AlignedByteBuffer &operator=(AlignedByteBuffer &&other) noexcept {
		if (this != &other) {
			Reset();
			data_ = other.data_;
			size_ = other.size_;
			capacity_ = other.capacity_;
			res_ = other.res_;
			other.data_ = nullptr;
			other.size_ = 0;
			other.capacity_ = 0;
		}
		return *this;
	}

	void Reserve(size_t new_cap) {
		if (new_cap <= capacity_)
			return;
		const size_t aligned_cap = AlignUp(new_cap, kCompiledPlanAlignment);
		auto *next = static_cast<uint8_t *>(
			res_.AllocAligned(aligned_cap, kCompiledPlanAlignment, false));
		if (size_ > 0 && data_ != nullptr)
			std::memcpy(next, data_, size_);
		if (data_ != nullptr)
			res_.Free(data_);
		data_ = next;
		capacity_ = aligned_cap;
	}

	void ResizeZero(size_t new_size) {
		if (new_size > capacity_) {
			size_t grown = capacity_ == 0 ? 4096u : capacity_;
			while (grown < new_size) {
				if (grown > std::numeric_limits<size_t>::max() / 2u) {
					grown = new_size;
					break;
				}
				grown *= 2u;
			}
			Reserve(grown);
		}
		if (new_size > size_)
			std::memset(data_ + size_, 0, new_size - size_);
		size_ = new_size;
	}

	void Reset() noexcept {
		if (data_ != nullptr) {
			res_.Free(data_);
			data_ = nullptr;
		}
		size_ = 0;
		capacity_ = 0;
	}

	uint8_t       *data() noexcept { return data_; }
	const uint8_t *data() const noexcept { return data_; }
	size_t         size() const noexcept { return size_; }
	size_t         capacity() const noexcept { return capacity_; }
	bool           empty() const noexcept { return size_ == 0 || data_ == nullptr; }

	static constexpr size_t AlignUp(size_t v, size_t align) noexcept {
		return (v + align - 1u) & ~(align - 1u);
	}

private:
	uint8_t            *data_     = nullptr;
	size_t              size_     = 0;
	size_t              capacity_ = 0;
	ChunkMemoryResource res_{};
};

/*
 * FrozenCompiledPlan: Immutable, 64B-aligned compiled plan image.
 * Once produced by CompiledPlanArenaBuilder::Freeze(), no mutation is possible.
 */
class FrozenCompiledPlan {
public:
	FrozenCompiledPlan() = default;
	explicit FrozenCompiledPlan(AlignedByteBuffer &&buf) noexcept
		: buf_(std::move(buf)) {}

	FrozenCompiledPlan(const FrozenCompiledPlan &) = delete;
	FrozenCompiledPlan &operator=(const FrozenCompiledPlan &) = delete;
	FrozenCompiledPlan(FrozenCompiledPlan &&) noexcept = default;
	FrozenCompiledPlan &operator=(FrozenCompiledPlan &&) noexcept = default;

	const void *data() const noexcept { return buf_.data(); }
	uint32_t    size() const noexcept { return static_cast<uint32_t>(buf_.size()); }
	bool        empty() const noexcept { return buf_.empty(); }

	FrozenCompiledPlan Clone(ChunkMemoryResource res = ChunkMemoryResource::Default()) const {
		if (empty())
			return FrozenCompiledPlan{};
		AlignedByteBuffer copy(res);
		copy.ResizeZero(buf_.size());
		std::memcpy(copy.data(), buf_.data(), buf_.size());
		return FrozenCompiledPlan(std::move(copy));
	}

	template <typename HeaderT>
	const HeaderT *Header() const noexcept {
		static_assert(std::is_trivially_copyable_v<HeaderT>);
		static_assert(std::is_standard_layout_v<HeaderT>);
		static_assert(alignof(HeaderT) <= kCompiledPlanAlignment);
		if (buf_.size() < sizeof(HeaderT) || buf_.data() == nullptr)
			return nullptr;
		assert(reinterpret_cast<uintptr_t>(buf_.data()) % alignof(HeaderT) == 0);
		return reinterpret_cast<const HeaderT *>(buf_.data());
	}

private:
	AlignedByteBuffer buf_;
};

/*
 * CompiledPlanArenaBuilder: Append-only builder that packs POD structures into
 * a single 64B-aligned buffer with checked 32-bit relative offsets.
 */
class CompiledPlanArenaBuilder {
public:
	explicit CompiledPlanArenaBuilder(uint32_t max_bytes = kMaxCompiledPlanBytes,
	                                  ChunkMemoryResource res = ChunkMemoryResource::Default())
		: buf_(res), max_bytes_(max_bytes) {}

	template <typename HeaderT>
	HeaderT *ReserveHeader() {
		static_assert(std::is_trivially_copyable_v<HeaderT>);
		static_assert(std::is_standard_layout_v<HeaderT>);
		static_assert(alignof(HeaderT) <= kCompiledPlanAlignment);
		EnsureMutable();
		if (buf_.size() != 0)
			throw std::logic_error("CompiledPlanArenaBuilder::ReserveHeader must be called first");
		if (sizeof(HeaderT) > max_bytes_)
			throw std::overflow_error("CompiledPlanArena header exceeds max_bytes");
		buf_.ResizeZero(sizeof(HeaderT));
		return reinterpret_cast<HeaderT *>(buf_.data());
	}

	template <typename HeaderT>
	HeaderT *MutableHeader() {
		EnsureMutable();
		if (buf_.size() < sizeof(HeaderT))
			throw std::logic_error("CompiledPlanArenaBuilder header not reserved");
		return reinterpret_cast<HeaderT *>(buf_.data());
	}

	RelOffset AllocateRawBytes(size_t byte_size, size_t align = 8) {
		EnsureMutable();
		RelOffset out{};
		if (byte_size == 0)
			return out;
		if (align == 0 || align > kCompiledPlanAlignment || (align & (align - 1u)) != 0)
			throw std::invalid_argument("CompiledPlanArena AllocateRawBytes invalid alignment");
		const size_t eff_align = align > 8u ? align : 8u;
		const uint64_t aligned_off = AlignedByteBuffer::AlignUp(buf_.size(), eff_align);
		if (aligned_off == 0 || aligned_off > max_bytes_ || byte_size > max_bytes_ - aligned_off)
			throw std::overflow_error("CompiledPlanArena exceeded 32-bit/max_bytes offset limit");
		buf_.ResizeZero(static_cast<size_t>(aligned_off + byte_size));
		out.byte_offset = static_cast<uint32_t>(aligned_off);
		return out;
	}

	void *MutableRawPtr(RelOffset off, size_t byte_size = 1) {
		EnsureMutable();
		if (off.empty())
			return nullptr;
		const uint64_t end_off = static_cast<uint64_t>(off.byte_offset) + byte_size;
		if (end_off > buf_.size())
			throw std::out_of_range("CompiledPlanArena MutableRawPtr out of bounds");
		return buf_.data() + off.byte_offset;
	}

	RelOffset PackRawBytes(const void *src, size_t byte_size, size_t align = 8) {
		RelOffset off = AllocateRawBytes(byte_size, align);
		if (!off.empty() && src != nullptr && byte_size > 0)
			std::memcpy(MutableRawPtr(off, byte_size), src, byte_size);
		return off;
	}

	template <typename T>
	RelOffset PackPod(const T &val) {
		static_assert(std::is_trivially_copyable_v<T>);
		static_assert(std::is_standard_layout_v<T>);
		static_assert(alignof(T) <= kCompiledPlanAlignment);
		return PackRawBytes(&val, sizeof(T), alignof(T));
	}

	template <typename T>
	RelSlice<T> AllocateSlice(size_t count) {
		EnsureMutable();
		RelSlice<T> slice{};
		if (count == 0)
			return slice;
		if (count > std::numeric_limits<uint32_t>::max())
			throw std::overflow_error("CompiledPlanArena slice count exceeds uint32_t");
		const uint64_t elem_size = sizeof(T);
		if (count > std::numeric_limits<uint64_t>::max() / elem_size)
			throw std::overflow_error("CompiledPlanArena slice byte size overflow");
		const uint64_t byte_size = static_cast<uint64_t>(count) * elem_size;
		const size_t align = alignof(T) > 8u ? alignof(T) : 8u;
		const uint64_t aligned_off =
			AlignedByteBuffer::AlignUp(buf_.size(), align);
		if (aligned_off == 0 || aligned_off > max_bytes_ || byte_size > max_bytes_ - aligned_off)
			throw std::overflow_error("CompiledPlanArena exceeded 32-bit/max_bytes offset limit");
		buf_.ResizeZero(static_cast<size_t>(aligned_off + byte_size));
		slice.byte_offset = static_cast<uint32_t>(aligned_off);
		slice.count = static_cast<uint32_t>(count);
		return slice;
	}

	template <typename T>
	T *MutableSlicePtr(RelSlice<T> slice) {
		EnsureMutable();
		if (slice.empty())
			return nullptr;
		const uint64_t end_off = static_cast<uint64_t>(slice.byte_offset) +
		                         static_cast<uint64_t>(slice.count) * sizeof(T);
		if (end_off > buf_.size())
			throw std::out_of_range("CompiledPlanArena MutableSlicePtr out of bounds");
		return reinterpret_cast<T *>(buf_.data() + slice.byte_offset);
	}

	template <typename T>
	RelSlice<T> AppendSlice(const T *src, size_t count) {
		RelSlice<T> slice = AllocateSlice<T>(count);
		if (!slice.empty()) {
			T *dst = MutableSlicePtr(slice);
			std::memcpy(dst, src, count * sizeof(T));
		}
		return slice;
	}

	template <typename T, typename Alloc>
	RelSlice<T> AppendVector(const std::vector<T, Alloc> &vec) {
		return AppendSlice(vec.data(), vec.size());
	}

	FlatExprProgramDesc PackExprProgram(const ExprProgram &program) {
		FlatExprProgramDesc out{};
		const auto ev = program.ExprsView();
		const auto sv = program.StepsView();
		const auto av = program.ExtraArgsView();
		const auto cv = program.ConstBytesView();
		const auto fv = program.FuncBindingsView();
		const auto hv = program.HostFuncBlobView();
		out.exprs = AppendSlice(ev.data(), ev.size());
		out.steps = AppendSlice(sv.data(), sv.size());
		out.extra_args = AppendSlice(av.data(), av.size());
		out.const_bytes = AppendSlice(cv.data(), cv.size());
		out.func_bindings = AppendSlice(fv.data(), fv.size());
		out.host_func_blob = AppendSlice(hv.data(), hv.size());
		out.max_scratch_slots = program.max_scratch_slots > 0
			? program.max_scratch_slots
			: program.ComputeMaxScratchSlots();
		return out;
	}

	static ExprProgramView ResolveExprProgramView(const void *image_base,
	                                              uint32_t total_bytes,
	                                              const FlatExprProgramDesc &desc) noexcept {
		ExprProgramView view{};
		auto bind = [&](auto slice, auto &span) noexcept {
			if (!slice.empty()) {
				span.ptr = slice.Resolve(image_base, total_bytes);
				span.count = span.ptr != nullptr ? slice.count : 0u;
			}
		};
		bind(desc.exprs, view.exprs);
		bind(desc.steps, view.steps);
		bind(desc.extra_args, view.extra_args);
		bind(desc.const_bytes, view.const_bytes);
		bind(desc.func_bindings, view.func_bindings);
		bind(desc.host_func_blob, view.host_func_blob);
		return view;
	}

	static ExprProgram BindExprProgramView(const void *image_base,
	                                       uint32_t total_bytes,
	                                       const FlatExprProgramDesc &desc) noexcept {
		ExprProgram prog;
		prog.BindExternalView(
			ResolveExprProgramView(image_base, total_bytes, desc),
			desc.max_scratch_slots);
		return prog;
	}

	static ExprProgram UnpackExprProgram(const void *image_base,
	                                     uint32_t total_bytes,
	                                     const FlatExprProgramDesc &desc) {
		ExprProgram prog;
		auto load = [&](auto slice, auto &vec) {
			if (!slice.empty()) {
				const auto *ptr = slice.Resolve(image_base, total_bytes);
				vec.assign(ptr, ptr + slice.count);
			}
		};
		load(desc.exprs, prog.exprs);
		load(desc.steps, prog.steps);
		load(desc.extra_args, prog.extra_args);
		load(desc.const_bytes, prog.const_bytes);
		load(desc.func_bindings, prog.func_bindings);
		load(desc.host_func_blob, prog.host_func_blob);
		prog.max_scratch_slots = desc.max_scratch_slots > 0
			? desc.max_scratch_slots
			: prog.ComputeMaxScratchSlots();
		return prog;
	}

	uint32_t CurrentBytes() const noexcept { return static_cast<uint32_t>(buf_.size()); }
	bool     IsFrozen() const noexcept { return frozen_; }

	FrozenCompiledPlan Freeze() {
		EnsureMutable();
		const uint64_t padded =
			AlignedByteBuffer::AlignUp(buf_.size(), kCompiledPlanAlignment);
		if (padded > max_bytes_)
			throw std::overflow_error("CompiledPlanArena padded size exceeds max_bytes");
		buf_.ResizeZero(static_cast<size_t>(padded));
		frozen_ = true;
		return FrozenCompiledPlan(std::move(buf_));
	}

private:
	void EnsureMutable() const {
		if (frozen_)
			throw std::logic_error("CompiledPlanArenaBuilder cannot be mutated after Freeze()");
	}

	AlignedByteBuffer buf_;
	uint32_t          max_bytes_ = kMaxCompiledPlanBytes;
	bool              frozen_    = false;
};

}  // namespace yaap::core
