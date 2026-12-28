#include "vector/column_vector.hpp"

#include <stdexcept>

namespace yaap::core {

namespace {

template <typename T>
inline void
FillArrayConstant(T *__restrict dst, T val, uint16_t n) noexcept
{
	for (uint16_t i = 0; i < n; ++i)
		dst[i] = val;
}

template <typename T>
inline void
GatherDictionaryValues(const T *__restrict src,
					   const uint16_t *__restrict sel,
					   T *__restrict dst,
					   uint16_t n) noexcept
{
	for (uint16_t i = 0; i < n; ++i)
		dst[i] = src[sel[i]];
}

template <typename T>
inline void
CompactFlatMonotonic(T *__restrict col,
					 const uint16_t *__restrict sids,
					 uint16_t first_diff,
					 uint16_t selected) noexcept
{
	for (uint16_t w = first_diff; w < selected; ++w)
		col[w] = col[sids[w]];
}

template <typename T>
inline void
CompactFlatGatherInPlace(T *__restrict col,
						 const uint16_t *__restrict sids,
						 uint16_t selected) noexcept
{
	T tmp[kDefaultChunkCapacity];
	for (uint16_t i = 0; i < selected; ++i)
		tmp[i] = col[sids[i]];
	if (selected > 0)
		std::memcpy(col, tmp, static_cast<size_t>(selected) * sizeof(T));
}

}  // namespace

VectorBufferPool &
ColumnVector::EnsurePool()
{
	if (pool_ != nullptr)
		return *pool_;
	if (!fallback_pool_)
		fallback_pool_ = VectorBufferPoolPtr::Create(ChunkMemoryResource::Default());
	pool_ = fallback_pool_.get();
	return *pool_;
}

void
ColumnVector::PrepareForReuse() noexcept
{
	flags_ = kFlagDecMayHaveSpecial;
	dict_size_ = 0;
	string_bytes_ = 0;
	sel_buf_.Reset();

	if (encoding_ != VecEncodingKind::FLAT)
	{
		const_slot_ = VecConstantSlot{};
		encoding_ = VecEncodingKind::FLAT;
	}

	if (data_buf_ && !data_buf_.IsUnique())
		data_buf_.Reset();

	if (ptype_ != PhysicalType::INVALID &&
		(!data_buf_ ||
		 data_buf_->capacity_bytes < VectorBufferPool::RequiredPrimaryBytes(ptype_, capacity_)))
	{
		ptype_ = PhysicalType::INVALID;
		data_buf_.Reset();
	}

	if (validity_buf_)
	{
		if (validity_buf_.IsUnique())
			validity_buf_.as<EvalValidityMask>()->set_all_valid();
		else
			validity_buf_.Reset();
	}

	string_bufs_.PrepareForReuse(kMaxRetainedColumnStringBufferBytes);
}

void
ColumnVector::ReleaseAll() noexcept
{
	ptype_ = PhysicalType::INVALID;
	encoding_ = VecEncodingKind::FLAT;
	flags_ = kFlagDecMayHaveSpecial;
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	data_buf_.Reset();
	validity_buf_.Reset();
	sel_buf_.Reset();
	string_bufs_.Clear();
	string_bytes_ = 0;
}

void
ColumnVector::InitializeFlat(PhysicalType ptype, bool zero_data)
{
	const PhysicalType raw_bank = CanonicalBankType(ptype);
	const PhysicalType bank = (raw_bank == PhysicalType::INVALID) ? PhysicalType::INT8 : raw_bank;
	const uint32_t req_bytes = VectorBufferPool::RequiredPrimaryBytes(bank, capacity_);

	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	encoding_ = VecEncodingKind::FLAT;

	if (ptype_ != bank || !data_buf_ || !data_buf_.IsUnique() ||
		data_buf_->capacity_bytes < req_bytes)
	{
		data_buf_ = EnsurePool().AllocatePrimaryData(bank, capacity_, zero_data);
	}
	else if (zero_data)
	{
		std::memset(data_buf_.data(), 0, req_bytes);
	}

	if (ptype_ != PhysicalType::STRING && bank != PhysicalType::STRING)
	{
		string_bufs_.Clear();
		string_bytes_ = 0;
	}
	ptype_ = bank;
	ResetValidityAllValid();
}

void *
ColumnVector::EnsureWritableFlatBytes(PhysicalType ptype,
									  uint16_t preserve_rows,
									  bool zero_on_fresh)
{
	const PhysicalType raw_bank = CanonicalBankType(ptype);
	const PhysicalType bank = (raw_bank == PhysicalType::INVALID) ? PhysicalType::INT8 : raw_bank;
	const uint32_t req_bytes = VectorBufferPool::RequiredPrimaryBytes(bank, capacity_);

	if (ptype_ == bank && encoding_ == VecEncodingKind::FLAT &&
		data_buf_.IsUnique() && data_buf_->capacity_bytes >= req_bytes)
	{
		return data_buf_.data();
	}

	const uint16_t n = std::min<uint16_t>(preserve_rows, capacity_);
	if (n > 0 && ptype_ == bank)
	{
		if (encoding_ == VecEncodingKind::CONSTANT ||
			encoding_ == VecEncodingKind::DICTIONARY)
		{
			Flatten(n);
			if (data_buf_.IsUnique() && data_buf_->capacity_bytes >= req_bytes)
				return data_buf_.data();
		}
		else if (encoding_ == VecEncodingKind::FLAT && data_buf_)
		{
			/* Copy-on-Write fork of shared FLAT buffer preserving [0..n) rows. */
			BufferPtr fresh = EnsurePool().AllocatePrimaryData(bank, capacity_, false);
			const uint32_t elem_bytes = req_bytes / capacity_;
			std::memcpy(fresh.data(), data_buf_.data(), static_cast<size_t>(n) * elem_bytes);
			data_buf_ = std::move(fresh);
			return data_buf_.data();
		}
	}

	/* Fresh flat overwrite (no rows need preserving or bank type changed). */
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	if (encoding_ != VecEncodingKind::FLAT)
	{
		encoding_ = VecEncodingKind::FLAT;
		ResetValidityAllValid();
	}
	if (ptype_ != bank && bank != PhysicalType::STRING)
	{
		string_bufs_.Clear();
		string_bytes_ = 0;
	}
	ptype_ = bank;
	if (!data_buf_ || !data_buf_.IsUnique() || data_buf_->capacity_bytes < req_bytes)
	{
		data_buf_ = EnsurePool().AllocatePrimaryData(bank, capacity_, zero_on_fresh);
	}
	else if (zero_on_fresh)
	{
		std::memset(data_buf_.data(), 0, req_bytes);
	}
	return data_buf_.data();
}

EvalValidityMask &
ColumnVector::EnsureWritableValidity(uint16_t preserve_rows)
{
	if (!validity_buf_)
	{
		validity_buf_ = EnsurePool().AllocateValidity();
		return *validity_buf_.as<EvalValidityMask>();
	}
	if (validity_buf_.IsUnique())
		return *validity_buf_.as<EvalValidityMask>();

	BufferPtr fresh = EnsurePool().AllocateValidity();
	const auto *src_vm = validity_buf_.as<const EvalValidityMask>();
	fresh.as<EvalValidityMask>()->copy_from(*src_vm, std::min<uint16_t>(preserve_rows, capacity_));
	validity_buf_ = std::move(fresh);
	return *validity_buf_.as<EvalValidityMask>();
}

bool
ColumnVector::HasNulls(uint16_t row_count) const noexcept
{
	if (row_count == 0 || ptype_ == PhysicalType::INVALID)
		return false;
	if (encoding_ == VecEncodingKind::CONSTANT)
		return const_slot_.is_null;
	if (!validity_buf_)
		return false;
	const auto *vm = validity_buf_.as<const EvalValidityMask>();
	if (vm->all_valid)
		return false;
	if (encoding_ == VecEncodingKind::DICTIONARY && sel_buf_)
	{
		if (dict_size_ > 0 && !vm->has_any_null(dict_size_))
			return false;
		const uint16_t *__restrict indices = sel_buf_.as<const uint16_t>();
		const uint16_t limit = std::min<uint16_t>(row_count, capacity_);
		for (uint16_t r = 0; r < limit; ++r)
		{
			if (vm->row_is_null(indices[r]))
				return true;
		}
		return false;
	}
	return vm->has_any_null(row_count);
}

void
ColumnVector::SetNullConstant(PhysicalType ptype) noexcept
{
	const PhysicalType raw_bank = CanonicalBankType(ptype);
	const PhysicalType bank = (raw_bank == PhysicalType::INVALID) ? PhysicalType::INT8 : raw_bank;
	ptype_ = bank;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = bank;
	const_slot_.is_null = true;
	set_dec_may_have_special(false);
}

void
ColumnVector::SetUInt8Constant(uint8_t value, bool is_null) noexcept
{
	ptype_ = PhysicalType::INT8;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::INT8;
	const_slot_.is_null = is_null;
	const_slot_.val.u8 = is_null ? 0 : value;
}

void
ColumnVector::SetInt16Constant(int16_t value, bool is_null) noexcept
{
	ptype_ = PhysicalType::INT16;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::INT16;
	const_slot_.is_null = is_null;
	const_slot_.val.i16 = is_null ? 0 : value;
}

void
ColumnVector::SetInt32Constant(int32_t value, bool is_null) noexcept
{
	ptype_ = PhysicalType::INT32;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::INT32;
	const_slot_.is_null = is_null;
	const_slot_.val.i32 = is_null ? 0 : value;
}

void
ColumnVector::SetUInt32Constant(uint32_t value, bool is_null) noexcept
{
	ptype_ = PhysicalType::UINT32;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::UINT32;
	const_slot_.is_null = is_null;
	const_slot_.val.u32 = is_null ? 0 : value;
}

void
ColumnVector::SetInt64Constant(int64_t value, bool is_null) noexcept
{
	ptype_ = PhysicalType::INT64;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::INT64;
	const_slot_.is_null = is_null;
	const_slot_.val.i64 = is_null ? 0 : value;
	set_dec_may_have_special(!is_null && IsDecimalSpecial(value));
}

void
ColumnVector::SetInt128Constant(NumericWideInt value, bool is_null) noexcept
{
	ptype_ = PhysicalType::INT128;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::INT128;
	const_slot_.is_null = is_null;
	const_slot_.val.i128 = is_null ? WideIntFromInt64(0) : value;
	set_dec_may_have_special(!is_null && IsDecimalSpecial(value));
}

void
ColumnVector::SetFloat32Constant(float value, bool is_null) noexcept
{
	ptype_ = PhysicalType::FLOAT32;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::FLOAT32;
	const_slot_.is_null = is_null;
	const_slot_.val.f32 = is_null ? 0.0f : value;
}

void
ColumnVector::SetDoubleConstant(double value, bool is_null) noexcept
{
	ptype_ = PhysicalType::FLOAT64;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::FLOAT64;
	const_slot_.is_null = is_null;
	const_slot_.val.f64 = is_null ? 0.0 : value;
}

void
ColumnVector::SetStringConstant(const char *data, uint32_t len, bool is_null)
{
	ptype_ = PhysicalType::STRING;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::STRING;
	const_slot_.is_null = is_null;
	const_slot_.val.str = is_null ? YaapStringView::MakeEmpty() : StoreString(data, len);
}

void
ColumnVector::SetStringViewConstant(const YaapStringView &sv,
									const StringBufferList *owner_bufs,
									bool is_null)
{
	ptype_ = PhysicalType::STRING;
	encoding_ = VecEncodingKind::CONSTANT;
	sel_buf_.Reset();
	dict_size_ = 0;
	const_slot_ = VecConstantSlot{};
	const_slot_.kind = PhysicalType::STRING;
	const_slot_.is_null = is_null;
	if (!is_null)
	{
		const_slot_.val.str = sv;
		if (!sv.is_inline() && owner_bufs != nullptr)
			string_bufs_.AddSharedRefsFrom(*owner_bufs);
	}
}

void
ColumnVector::Reference(const ColumnVector &other)
{
	if (this == &other)
		return;
	ptype_ = other.ptype_;
	encoding_ = other.encoding_;
	flags_ = other.flags_;
	dict_size_ = other.dict_size_;
	capacity_ = other.capacity_;
	const_slot_ = other.const_slot_;
	data_buf_ = other.data_buf_;
	validity_buf_ = other.validity_buf_;
	sel_buf_ = other.sel_buf_;
	string_bufs_.Clear();
	string_bufs_.AddSharedRefsFrom(other.string_bufs_);
	string_bytes_ = other.string_bytes_;
	if (pool_ == nullptr)
		pool_ = other.pool_;
}

void
ColumnVector::Slice(const ColumnVector &source,
					const BufferPtr &sel_buffer,
					uint16_t sel_count,
					uint16_t dict_domain_size)
{
	assert(source.is_active());
	if (source.encoding_ == VecEncodingKind::CONSTANT)
	{
		Reference(source);
		return;
	}

	if (source.encoding_ == VecEncodingKind::DICTIONARY && source.sel_buf_)
	{
		/* Compose nested dictionary selection into a single flat index table. */
		const uint16_t *__restrict inner = source.sel_buf_.as<const uint16_t>();
		const uint16_t *__restrict outer = sel_buffer.as<const uint16_t>();
		const uint16_t n = std::min<uint16_t>(sel_count, capacity_);
		BufferPtr composed = EnsurePool().AllocateSelection(std::max<uint16_t>(1u, n));
		uint16_t *__restrict dst = composed.as<uint16_t>();
		for (uint16_t i = 0; i < n; ++i)
			dst[i] = inner[outer[i]];

		BufferPtr src_data = source.data_buf_;
		BufferPtr src_val = source.validity_buf_;
		StringBufferList src_strs = source.string_bufs_;
		const PhysicalType src_type = source.ptype_;
		const uint8_t src_flags = source.flags_;
		const uint16_t src_dsize = source.dict_size_;

		ptype_ = src_type;
		encoding_ = VecEncodingKind::DICTIONARY;
		flags_ = src_flags;
		dict_size_ = src_dsize;
		const_slot_ = VecConstantSlot{};
		data_buf_ = std::move(src_data);
		validity_buf_ = std::move(src_val);
		sel_buf_ = std::move(composed);
		string_bufs_ = std::move(src_strs);
		return;
	}

	/* FLAT source -> zero-copy DICTIONARY sharing source's primary & validity buffers. */
	BufferPtr src_data = source.data_buf_;
	BufferPtr src_val = source.validity_buf_;
	StringBufferList src_strs = source.string_bufs_;
	const PhysicalType src_type = source.ptype_;
	const uint8_t src_flags = source.flags_;

	ptype_ = src_type;
	encoding_ = VecEncodingKind::DICTIONARY;
	flags_ = src_flags;
	dict_size_ = dict_domain_size;
	const_slot_ = VecConstantSlot{};
	data_buf_ = std::move(src_data);
	validity_buf_ = std::move(src_val);
	sel_buf_ = sel_buffer;
	string_bufs_ = std::move(src_strs);
}

void
ColumnVector::Slice(const ColumnVector &source,
					const uint16_t *indices,
					uint16_t sel_count,
					uint16_t dict_domain_size)
{
	if (source.encoding_ == VecEncodingKind::CONSTANT)
	{
		Reference(source);
		return;
	}
	const uint16_t n = std::min<uint16_t>(sel_count, capacity_);
	BufferPtr sb = EnsurePool().AllocateSelection(std::max<uint16_t>(1u, n));
	if (n > 0 && indices != nullptr)
		std::memcpy(sb.as<uint16_t>(), indices, static_cast<size_t>(n) * sizeof(uint16_t));
	Slice(source, sb, n, dict_domain_size);
}

void
ColumnVector::Flatten(uint16_t logical_count)
{
	if (ptype_ == PhysicalType::INVALID || encoding_ == VecEncodingKind::FLAT)
		return;

	const uint16_t n = std::min<uint16_t>(logical_count, capacity_);
	const PhysicalType bank = ptype_;

	if (encoding_ == VecEncodingKind::CONSTANT)
	{
		const VecConstantSlot cs = const_slot_;
		const_slot_ = VecConstantSlot{};
		encoding_ = VecEncodingKind::FLAT;
		sel_buf_.Reset();
		dict_size_ = 0;

		BufferPtr fresh = EnsurePool().AllocatePrimaryData(bank, capacity_, cs.is_null);
		if (!cs.is_null && n > 0)
		{
			switch (bank)
			{
				case PhysicalType::INT8:    FillArrayConstant(fresh.as<uint8_t>(), cs.val.u8, n); break;
				case PhysicalType::INT16:   FillArrayConstant(fresh.as<int16_t>(), cs.val.i16, n); break;
				case PhysicalType::INT32:   FillArrayConstant(fresh.as<int32_t>(), cs.val.i32, n); break;
				case PhysicalType::UINT32:  FillArrayConstant(fresh.as<uint32_t>(), cs.val.u32, n); break;
				case PhysicalType::INT64:   FillArrayConstant(fresh.as<int64_t>(), cs.val.i64, n); break;
				case PhysicalType::INT128:  FillArrayConstant(fresh.as<NumericWideInt>(), cs.val.i128, n); break;
				case PhysicalType::FLOAT32: FillArrayConstant(fresh.as<float>(), cs.val.f32, n); break;
				case PhysicalType::FLOAT64: FillArrayConstant(fresh.as<double>(), cs.val.f64, n); break;
				case PhysicalType::STRING:  FillArrayConstant(fresh.as<YaapStringView>(), cs.val.str, n); break;
				default: break;
			}
		}
		data_buf_ = std::move(fresh);
		if (cs.is_null && n > 0)
			EnsureWritableValidity(0).set_all_null(n);
		else
			ResetValidityAllValid();
		return;
	}

	/* DICTIONARY -> FLAT */
	assert(encoding_ == VecEncodingKind::DICTIONARY);
	BufferPtr fresh = EnsurePool().AllocatePrimaryData(bank, capacity_, n == 0);
	const uint16_t *__restrict sel = sel_buf_ ? sel_buf_.as<const uint16_t>() : nullptr;

	if (n > 0 && data_buf_ && sel != nullptr)
	{
		switch (bank)
		{
			case PhysicalType::INT8:
				GatherDictionaryValues(data_buf_.as<const uint8_t>(), sel, fresh.as<uint8_t>(), n);
				break;
			case PhysicalType::INT16:
				GatherDictionaryValues(data_buf_.as<const int16_t>(), sel, fresh.as<int16_t>(), n);
				break;
			case PhysicalType::INT32:
				GatherDictionaryValues(data_buf_.as<const int32_t>(), sel, fresh.as<int32_t>(), n);
				break;
			case PhysicalType::UINT32:
				GatherDictionaryValues(data_buf_.as<const uint32_t>(), sel, fresh.as<uint32_t>(), n);
				break;
			case PhysicalType::INT64:
				GatherDictionaryValues(data_buf_.as<const int64_t>(), sel, fresh.as<int64_t>(), n);
				break;
			case PhysicalType::INT128:
				GatherDictionaryValues(data_buf_.as<const NumericWideInt>(), sel, fresh.as<NumericWideInt>(), n);
				break;
			case PhysicalType::FLOAT32:
				GatherDictionaryValues(data_buf_.as<const float>(), sel, fresh.as<float>(), n);
				break;
			case PhysicalType::FLOAT64:
				GatherDictionaryValues(data_buf_.as<const double>(), sel, fresh.as<double>(), n);
				break;
			case PhysicalType::STRING:
				GatherDictionaryValues(data_buf_.as<const YaapStringView>(), sel, fresh.as<YaapStringView>(), n);
				break;
			default:
				break;
		}
	}

	BufferPtr new_validity;
	if (n > 0 && validity_buf_ && sel != nullptr)
	{
		const auto *src_vm = validity_buf_.as<const EvalValidityMask>();
		if (!src_vm->all_valid)
		{
			BufferPtr vbuf = EnsurePool().AllocateValidity();
			auto *dst_vm = vbuf.as<EvalValidityMask>();
			bool any_null = false;
			for (uint16_t r = 0; r < n; ++r)
			{
				if (src_vm->row_is_null(sel[r]))
				{
					dst_vm->set_null(r);
					any_null = true;
				}
			}
			if (any_null)
				new_validity = std::move(vbuf);
		}
	}

	data_buf_ = std::move(fresh);
	validity_buf_ = std::move(new_validity);
	sel_buf_.Reset();
	dict_size_ = 0;
	encoding_ = VecEncodingKind::FLAT;
}

void
ColumnVector::DeepCopyFrom(const ColumnVector &other, uint16_t row_count)
{
	if (this == &other)
		return;
	if (!other.is_active())
	{
		ReleaseAll();
		return;
	}

	const uint16_t n = std::min<uint16_t>(row_count, capacity_);
	flags_ = other.flags_;

	if (other.encoding_ == VecEncodingKind::CONSTANT)
	{
		ptype_ = other.ptype_;
		encoding_ = VecEncodingKind::CONSTANT;
		sel_buf_.Reset();
		data_buf_.Reset();
		validity_buf_.Reset();
		dict_size_ = 0;
		const_slot_ = other.const_slot_;
		string_bufs_.Clear();
		if (ptype_ == PhysicalType::STRING && !const_slot_.is_null && !const_slot_.val.str.is_inline())
			const_slot_.val.str = StoreString(other.const_slot_.val.str.data(), other.const_slot_.val.str.len);
		return;
	}

	if (other.encoding_ == VecEncodingKind::DICTIONARY)
	{
		uint16_t dsize = std::min<uint16_t>(other.dict_size_, capacity_);
		if (dsize == 0 && n > 0 && other.sel_buf_)
		{
			const uint16_t *sel = other.sel_buf_.as<uint16_t>();
			uint16_t max_idx = 0;
			for (uint16_t r = 0; r < n; ++r)
			{
				if (sel[r] > max_idx)
					max_idx = sel[r];
			}
			dsize = std::min<uint16_t>(static_cast<uint16_t>(max_idx + 1u), capacity_);
		}
		InitializeFlat(other.ptype_, false);
		string_bufs_.Clear();
		string_bytes_ = 0;

		if (dsize > 0 && other.data_buf_)
		{
			const auto *src_vm = other.try_validity();
			const bool src_has_nulls = (src_vm != nullptr && src_vm->has_any_null(dsize));
			if (src_has_nulls)
			{
				EvalValidityMask &dst_vm = EnsureWritableValidity(0);
				dst_vm.copy_from(*src_vm, dsize);
			}
			else
			{
				ResetValidityAllValid();
			}

			if (ptype_ != PhysicalType::STRING)
			{
				const uint32_t elem_bytes = VectorBufferPool::RequiredPrimaryBytes(ptype_, capacity_) / capacity_;
				std::memcpy(data_buf_.data(), other.data_buf_.data(), static_cast<size_t>(dsize) * elem_bytes);
			}
			else
			{
				const auto *src_s = other.data_buf_.as<YaapStringView>();
				auto *dst_s = data_buf_.as<YaapStringView>();
				for (uint16_t d = 0; d < dsize; ++d)
				{
					if (src_has_nulls && src_vm->row_is_null(d))
					{
						dst_s[d] = YaapStringView::MakeEmpty();
					}
					else if (src_s[d].is_inline())
					{
						dst_s[d] = src_s[d];
					}
					else
					{
						dst_s[d] = StoreString(src_s[d].data(), src_s[d].len);
					}
				}
			}
		}
		else
		{
			ResetValidityAllValid();
		}

		sel_buf_ = pool_->AllocateSelection(capacity_);
		if (n > 0 && other.sel_buf_)
			std::memcpy(sel_buf_.as<uint16_t>(), other.sel_buf_.as<uint16_t>(), static_cast<size_t>(n) * sizeof(uint16_t));
		dict_size_ = dsize;
		encoding_ = VecEncodingKind::DICTIONARY;
		return;
	}

	/* Materialize into independent owned FLAT storage (deep-copying >12B strings too). */
	InitializeFlat(other.ptype_, false);
	string_bufs_.Clear();
	string_bytes_ = 0;

	if (n == 0)
		return;

	const bool has_nulls = other.HasNulls(n);
	if (has_nulls)
	{
		EvalValidityMask &dst_vm = EnsureWritableValidity(0);
		dst_vm.set_all_valid();
		for (uint16_t r = 0; r < n; ++r)
		{
			if (other.IsNull(r))
				dst_vm.set_null(r);
		}
	}
	else
	{
		ResetValidityAllValid();
	}

	if (other.encoding_ == VecEncodingKind::FLAT && other.ptype_ != PhysicalType::STRING)
	{
		const uint32_t elem_bytes = VectorBufferPool::RequiredPrimaryBytes(ptype_, capacity_) / capacity_;
		std::memcpy(data_buf_.data(), other.data_buf_.data(), static_cast<size_t>(n) * elem_bytes);
		return;
	}

	switch (ptype_)
	{
		case PhysicalType::INT8:
		{
			auto *dst = data_buf_.as<uint8_t>();
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = other.GetValue<uint8_t>(r);
			break;
		}
		case PhysicalType::INT16:
		{
			auto *dst = data_buf_.as<int16_t>();
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = other.GetValue<int16_t>(r);
			break;
		}
		case PhysicalType::INT32:
		{
			auto *dst = data_buf_.as<int32_t>();
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = other.GetValue<int32_t>(r);
			break;
		}
		case PhysicalType::UINT32:
		{
			auto *dst = data_buf_.as<uint32_t>();
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = other.GetValue<uint32_t>(r);
			break;
		}
		case PhysicalType::INT64:
		{
			auto *dst = data_buf_.as<int64_t>();
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = other.GetValue<int64_t>(r);
			break;
		}
		case PhysicalType::INT128:
		{
			auto *dst = data_buf_.as<NumericWideInt>();
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = other.GetValue<NumericWideInt>(r);
			break;
		}
		case PhysicalType::FLOAT32:
		{
			auto *dst = data_buf_.as<float>();
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = other.GetValue<float>(r);
			break;
		}
		case PhysicalType::FLOAT64:
		{
			auto *dst = data_buf_.as<double>();
			for (uint16_t r = 0; r < n; ++r)
				dst[r] = other.GetValue<double>(r);
			break;
		}
		case PhysicalType::STRING:
		{
			auto *dst = data_buf_.as<YaapStringView>();
			for (uint16_t r = 0; r < n; ++r)
			{
				if (has_nulls && other.IsNull(r))
				{
					dst[r] = YaapStringView::MakeEmpty();
					continue;
				}
				const YaapStringView &sv = other.GetStringRef(r);
				dst[r] = sv.is_inline() ? sv : StoreString(sv.data(), sv.len);
			}
			break;
		}
		default:
			break;
	}
}

void
ColumnVector::CompactSelection(const uint16_t *sids,
							   uint16_t selected,
							   uint16_t first_diff,
							   bool is_identity_prefix,
							   bool monotonic)
{
	if (!is_active() || encoding_ == VecEncodingKind::CONSTANT)
		return;

	if (encoding_ == VecEncodingKind::DICTIONARY)
	{
		if (is_identity_prefix || !sel_buf_)
			return;
		const uint32_t req_bytes = static_cast<uint32_t>(selected) * sizeof(uint16_t);
		if (sel_buf_.IsUnique() && sel_buf_->capacity_bytes >= req_bytes)
		{
			uint16_t *idx = sel_buf_.as<uint16_t>();
			if (monotonic)
				CompactFlatMonotonic(idx, sids, first_diff, selected);
			else
				CompactFlatGatherInPlace(idx, sids, selected);
		}
		else
		{
			const uint16_t *old_idx = sel_buf_.as<const uint16_t>();
			BufferPtr fresh_sel = EnsurePool().AllocateSelection(std::max<uint16_t>(1u, selected));
			GatherDictionaryValues(old_idx, sids, fresh_sel.as<uint16_t>(), selected);
			sel_buf_ = std::move(fresh_sel);
		}
		return;
	}

	/* FLAT encoding */
	if (is_identity_prefix)
	{
		if (validity_buf_)
		{
			if (validity_buf_.IsUnique())
			{
				auto *vm = validity_buf_.as<EvalValidityMask>();
				vm->recompute_all_valid(selected);
			}
			else if (!validity_buf_.as<const EvalValidityMask>()->has_any_null(selected))
			{
				validity_buf_.Reset();
			}
		}
		return;
	}

	if (!data_buf_)
		return;

	if (!data_buf_.IsUnique())
	{
		/* Shared FLAT buffer: CoW gather directly into a fresh buffer without
		 * touching the shared source buffer! */
		BufferPtr fresh = EnsurePool().AllocatePrimaryData(ptype_, capacity_, false);
		switch (ptype_)
		{
			case PhysicalType::INT8:
				GatherDictionaryValues(data_buf_.as<const uint8_t>(), sids, fresh.as<uint8_t>(), selected);
				break;
			case PhysicalType::INT16:
				GatherDictionaryValues(data_buf_.as<const int16_t>(), sids, fresh.as<int16_t>(), selected);
				break;
			case PhysicalType::INT32:
				GatherDictionaryValues(data_buf_.as<const int32_t>(), sids, fresh.as<int32_t>(), selected);
				break;
			case PhysicalType::UINT32:
				GatherDictionaryValues(data_buf_.as<const uint32_t>(), sids, fresh.as<uint32_t>(), selected);
				break;
			case PhysicalType::INT64:
				GatherDictionaryValues(data_buf_.as<const int64_t>(), sids, fresh.as<int64_t>(), selected);
				break;
			case PhysicalType::INT128:
				GatherDictionaryValues(data_buf_.as<const NumericWideInt>(), sids, fresh.as<NumericWideInt>(), selected);
				break;
			case PhysicalType::FLOAT32:
				GatherDictionaryValues(data_buf_.as<const float>(), sids, fresh.as<float>(), selected);
				break;
			case PhysicalType::FLOAT64:
				GatherDictionaryValues(data_buf_.as<const double>(), sids, fresh.as<double>(), selected);
				break;
			case PhysicalType::STRING:
				GatherDictionaryValues(data_buf_.as<const YaapStringView>(), sids, fresh.as<YaapStringView>(), selected);
				break;
			default:
				break;
		}
		data_buf_ = std::move(fresh);
	}
	else if (monotonic)
	{
		switch (ptype_)
		{
			case PhysicalType::INT8:    CompactFlatMonotonic(data_buf_.as<uint8_t>(), sids, first_diff, selected); break;
			case PhysicalType::INT16:   CompactFlatMonotonic(data_buf_.as<int16_t>(), sids, first_diff, selected); break;
			case PhysicalType::INT32:   CompactFlatMonotonic(data_buf_.as<int32_t>(), sids, first_diff, selected); break;
			case PhysicalType::UINT32:  CompactFlatMonotonic(data_buf_.as<uint32_t>(), sids, first_diff, selected); break;
			case PhysicalType::INT64:   CompactFlatMonotonic(data_buf_.as<int64_t>(), sids, first_diff, selected); break;
			case PhysicalType::INT128:  CompactFlatMonotonic(data_buf_.as<NumericWideInt>(), sids, first_diff, selected); break;
			case PhysicalType::FLOAT32: CompactFlatMonotonic(data_buf_.as<float>(), sids, first_diff, selected); break;
			case PhysicalType::FLOAT64: CompactFlatMonotonic(data_buf_.as<double>(), sids, first_diff, selected); break;
			case PhysicalType::STRING:  CompactFlatMonotonic(data_buf_.as<YaapStringView>(), sids, first_diff, selected); break;
			default: break;
		}
	}
	else
	{
		switch (ptype_)
		{
			case PhysicalType::INT8:    CompactFlatGatherInPlace(data_buf_.as<uint8_t>(), sids, selected); break;
			case PhysicalType::INT16:   CompactFlatGatherInPlace(data_buf_.as<int16_t>(), sids, selected); break;
			case PhysicalType::INT32:   CompactFlatGatherInPlace(data_buf_.as<int32_t>(), sids, selected); break;
			case PhysicalType::UINT32:  CompactFlatGatherInPlace(data_buf_.as<uint32_t>(), sids, selected); break;
			case PhysicalType::INT64:   CompactFlatGatherInPlace(data_buf_.as<int64_t>(), sids, selected); break;
			case PhysicalType::INT128:  CompactFlatGatherInPlace(data_buf_.as<NumericWideInt>(), sids, selected); break;
			case PhysicalType::FLOAT32: CompactFlatGatherInPlace(data_buf_.as<float>(), sids, selected); break;
			case PhysicalType::FLOAT64: CompactFlatGatherInPlace(data_buf_.as<double>(), sids, selected); break;
			case PhysicalType::STRING:  CompactFlatGatherInPlace(data_buf_.as<YaapStringView>(), sids, selected); break;
			default: break;
		}
	}

	if (validity_buf_)
	{
		const auto *src_vm = validity_buf_.as<const EvalValidityMask>();
		if (src_vm->all_valid)
		{
			if (!validity_buf_.IsUnique())
				validity_buf_.Reset();
		}
		else if (validity_buf_.IsUnique())
		{
			validity_buf_.as<EvalValidityMask>()->compact_selection(sids, selected);
		}
		else
		{
			BufferPtr fresh_v = EnsurePool().AllocateValidity();
			auto *dst_vm = fresh_v.as<EvalValidityMask>();
			dst_vm->copy_from(*src_vm, capacity_);
			dst_vm->compact_selection(sids, selected);
			if (dst_vm->all_valid)
				validity_buf_.Reset();
			else
				validity_buf_ = std::move(fresh_v);
		}
	}
}

UnifiedVectorView
ColumnVector::ToUnifiedView() const noexcept
{
	UnifiedVectorView u{};
	u.ptype = ptype_;
	u.encoding = encoding_;
	if (encoding_ == VecEncodingKind::CONSTANT)
	{
		u.is_constant = true;
		u.is_constant_null = const_slot_.is_null;
		u.data = &const_slot_.val;
		return u;
	}
	u.data = data_buf_ ? data_buf_.data() : nullptr;
	u.validity = try_validity();
	if (encoding_ == VecEncodingKind::DICTIONARY && sel_buf_)
	{
		u.sel = sel_buf_.as<const uint16_t>();
		u.dict_size = dict_size_;
	}
	return u;
}

YaapStringView
ColumnVector::StoreString(const char *data, uint32_t len)
{
	if (len == 0 || data == nullptr)
		return YaapStringView::MakeEmpty();
	if (len > kMaxDataChunkStringBytes)
		throw std::length_error(
			"pg_yaap string length exceeds maximum string payload limit while materializing ColumnVector");
	if (len <= YaapStringView::kInlineLength)
		return YaapStringView::MakeInline(data, len);
	char *stored = string_bufs_.AppendBytes(EnsurePool(), data, len);
	string_bytes_ += len;
	return YaapStringView::MakeExternal(stored, len);
}

char *
ColumnVector::ReserveStringHeap(uint32_t min_bytes, uint32_t &out_avail)
{
	if (min_bytes > kMaxDataChunkStringBytes)
		throw std::length_error(
			"pg_yaap string length exceeds maximum string payload limit while reserving StringBuffer");
	return string_bufs_.ReserveContiguous(EnsurePool(), min_bytes, out_avail);
}

void
ColumnVector::CommitStringHeap(uint32_t written_bytes) noexcept
{
	string_bufs_.CommitContiguous(written_bytes);
	string_bytes_ += written_bytes;
}

}  // namespace yaap::core
