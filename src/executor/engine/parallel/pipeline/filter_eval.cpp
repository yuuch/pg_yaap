#include "parallel/pipeline/filter_eval.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/like_match.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cstring>

namespace pg_yaap {
namespace pipeline {

namespace {

static inline const char *
ResolveFilterConstString(const FilterStep &step, const char *string_consts)
{
	if (step.const_len == 0)
		return "";
	if (step.const_offset == UINT32_MAX)
		return reinterpret_cast<const char *>(&step.const_value);
	if (string_consts == nullptr)
		return nullptr;
	return string_consts + step.const_offset;
}

static inline int64_t
Pow10ScaleFactor(uint8_t exp)
{
	int64_t factor = 1;
	for (uint8_t i = 0; i < exp; ++i)
		factor *= 10;
	return factor;
}

static inline uint64_t
TailWordMask(uint16_t n)
{
	const uint16_t rem = n & 63u;
	return rem == 0 ? ~uint64_t{0} : ((uint64_t{1} << rem) - 1u);
}

template <typename T>
static inline bool
CompareValuesOrdered(T l, T r, QualOp op) noexcept
{
	switch (op)
	{
		case QualOp::LE: return l <= r;
		case QualOp::LT: return l <  r;
		case QualOp::EQ: return l == r;
		case QualOp::GE: return l >= r;
		case QualOp::GT: return l >  r;
		case QualOp::NE: return l != r;
	}
	return false;
}

static inline bool
CompareValuesFloatPg(float l, float r, QualOp op) noexcept
{
	const int c = ::yaap::core::kernels::CompareFloatPg(l, r);
	switch (op)
	{
		case QualOp::LE: return c <= 0;
		case QualOp::LT: return c <  0;
		case QualOp::EQ: return c == 0;
		case QualOp::GE: return c >= 0;
		case QualOp::GT: return c >  0;
		case QualOp::NE: return c != 0;
	}
	return false;
}

static inline bool
CompareValuesDoublePg(double l, double r, QualOp op) noexcept
{
	const int c = ::yaap::core::kernels::CompareDoublePg(l, r);
	switch (op)
	{
		case QualOp::LE: return c <= 0;
		case QualOp::LT: return c <  0;
		case QualOp::EQ: return c == 0;
		case QualOp::GE: return c >= 0;
		case QualOp::GT: return c >  0;
		case QualOp::NE: return c != 0;
	}
	return false;
}

template <typename T>
static inline bool
CompareTypedValues(T l, T r, QualOp op) noexcept
{
	if constexpr (std::is_same_v<T, float>)
		return CompareValuesFloatPg(l, r, op);
	else if constexpr (std::is_same_v<T, double>)
		return CompareValuesDoublePg(l, r, op);
	else
		return CompareValuesOrdered<T>(l, r, op);
}

struct ResolvedInputBinding {
	uint8_t slot = 0;
	yaap::core::PhysicalType storage_phys = yaap::core::PhysicalType::INT64;
	yaap::core::PhysicalType source_phys = yaap::core::PhysicalType::INT64;
	uint8_t numeric_scale = 0;
	uint8_t flags = 0;

	constexpr bool is_decimal() const noexcept
	{
		return (storage_phys == yaap::core::PhysicalType::INT64 ||
				storage_phys == yaap::core::PhysicalType::INT128) &&
			(flags & kFilterInputFlagTargetDecimal) != 0;
	}
	constexpr bool source_is_decimal() const noexcept
	{
		return (source_phys == yaap::core::PhysicalType::INT64 ||
				source_phys == yaap::core::PhysicalType::INT128) &&
			(flags & kFilterInputFlagSourceDecimal) != 0;
	}
};

static inline ResolvedInputBinding
ResolveInputBinding(const FilterInputDesc *inputs,
                    uint16_t n_inputs,
                    FilterInputSlotMode slot_mode,
                    uint16_t input_idx)
{
	ResolvedInputBinding b{};
	if (inputs == nullptr || input_idx >= n_inputs)
	{
		b.slot = static_cast<uint8_t>(input_idx);
		return b;
	}
	const FilterInputDesc &in = inputs[input_idx];
	if (slot_mode == FilterInputSlotMode::SCRATCH_INPUT_INDEX)
		b.slot = in.dst_col;
	else
		b.slot = in.attno > 0 ? static_cast<uint8_t>(in.attno - 1) : in.dst_col;
	b.storage_phys = in.storage_phys;
	b.source_phys = in.source_phys;
	b.numeric_scale = in.numeric_scale;
	b.flags = in.flags;
	return b;
}

static inline NumericWideInt
ReadPromotedWide128Core(const PipelineChunk &chunk,
                        uint8_t slot,
                        yaap::core::PhysicalType source_phys,
                        bool target_is_decimal,
                        bool source_is_decimal,
                        uint8_t numeric_scale,
                        uint16_t row)
{
	const auto bank = yaap::core::CanonicalBankType(source_phys);
	if (bank == yaap::core::PhysicalType::INT128)
		return chunk.get_int128(slot, row);

	int64_t val = 0;
	switch (bank)
	{
		case yaap::core::PhysicalType::INT8:   val = static_cast<int64_t>(chunk.get_uint8(slot, row)); break;
		case yaap::core::PhysicalType::INT16:  val = static_cast<int64_t>(chunk.get_int16(slot, row)); break;
		case yaap::core::PhysicalType::INT32:  val = static_cast<int64_t>(chunk.get_int32(slot, row)); break;
		case yaap::core::PhysicalType::UINT32: val = static_cast<int64_t>(chunk.get_uint32(slot, row)); break;
		case yaap::core::PhysicalType::INT64:  val = chunk.get_int64(slot, row); break;
		default:
			elog(ERROR, "pg_yaap: unsupported source_phys=%u in ReadPromotedWide128",
			     static_cast<unsigned>(source_phys));
	}
	if (!source_is_decimal && target_is_decimal && numeric_scale > 0)
		return WideIntFromInt64(val) * WideIntFromInt64(Pow10ScaleFactor(numeric_scale));
	return WideIntFromInt64(val);
}

static inline NumericWideInt
ReadPromotedWide128(const PipelineChunk &chunk,
                    const ResolvedInputBinding &b,
                    uint16_t row)
{
	return ReadPromotedWide128Core(
		chunk, b.slot, b.source_phys, b.is_decimal(), b.source_is_decimal(), b.numeric_scale, row);
}

template <typename T>
static inline T
GetChunkTypedValue(const PipelineChunk &chunk, uint8_t slot, uint16_t row)
{
	if constexpr (std::is_same_v<T, uint8_t>)
		return chunk.get_uint8(slot, row);
	else if constexpr (std::is_same_v<T, int16_t>)
		return chunk.get_int16(slot, row);
	else if constexpr (std::is_same_v<T, int32_t>)
		return chunk.get_int32(slot, row);
	else if constexpr (std::is_same_v<T, uint32_t>)
		return chunk.get_uint32(slot, row);
	else if constexpr (std::is_same_v<T, int64_t>)
		return chunk.get_int64(slot, row);
	else if constexpr (std::is_same_v<T, float>)
		return chunk.get_float32(slot, row);
	else if constexpr (std::is_same_v<T, double>)
		return chunk.get_double(slot, row);
}

template <typename T>
static inline const T *
TryGetChunkTypedColumn(const PipelineChunk &chunk, uint8_t slot) noexcept
{
	if constexpr (std::is_same_v<T, uint8_t>)
		return chunk.uint8_columns.try_get(slot);
	else if constexpr (std::is_same_v<T, int16_t>)
		return chunk.int16_columns.try_get(slot);
	else if constexpr (std::is_same_v<T, int32_t>)
		return chunk.int32_columns.try_get(slot);
	else if constexpr (std::is_same_v<T, uint32_t>)
		return chunk.uint32_columns.try_get(slot);
	else if constexpr (std::is_same_v<T, int64_t>)
		return chunk.int64_columns.try_get(slot);
	else if constexpr (std::is_same_v<T, float>)
		return chunk.float32_columns.try_get(slot);
	else if constexpr (std::is_same_v<T, double>)
		return chunk.double_columns.try_get(slot);
}

static inline bool
InputIsDirectFlatInt64(const PipelineChunk &chunk, const ResolvedInputBinding &b)
{
	if (chunk.is_constant(b.slot) || chunk.has_dictionary(b.slot))
		return false;
	if (yaap::core::CanonicalBankType(b.source_phys) != yaap::core::PhysicalType::INT64)
		return false;
	if (!b.source_is_decimal() && b.is_decimal() && b.numeric_scale > 0)
		return false;
	return chunk.int64_columns.has_slot(b.slot);
}

template <typename T>
static inline bool
InputMatchesExpectedBank(const ResolvedInputBinding &b) noexcept
{
	const auto bank = yaap::core::CanonicalBankType(b.source_phys);
	if constexpr (std::is_same_v<T, uint8_t>)
		return bank == yaap::core::PhysicalType::INT8;
	else if constexpr (std::is_same_v<T, int16_t>)
		return bank == yaap::core::PhysicalType::INT16;
	else if constexpr (std::is_same_v<T, int32_t>)
		return bank == yaap::core::PhysicalType::INT32;
	else if constexpr (std::is_same_v<T, uint32_t>)
		return bank == yaap::core::PhysicalType::UINT32;
	else if constexpr (std::is_same_v<T, float>)
		return bank == yaap::core::PhysicalType::FLOAT32;
	else if constexpr (std::is_same_v<T, double>)
		return bank == yaap::core::PhysicalType::FLOAT64;
	return false;
}

template <typename T>
static inline bool
InputIsDirectFlat(const PipelineChunk &chunk, const ResolvedInputBinding &b)
{
	return !chunk.is_constant(b.slot) &&
		!chunk.has_dictionary(b.slot) &&
		InputMatchesExpectedBank<T>(b) &&
		TryGetChunkTypedColumn<T>(chunk, b.slot) != nullptr;
}

template <QualOp Op, typename T>
static inline uint64_t
EvalSimdCmpConstWord(const T *__restrict data, T rhs, uint16_t limit) noexcept
{
	if constexpr (Op == QualOp::EQ)
		return ::yaap::core::kernels::CompareConstToMask64<::yaap::core::kernels::EqOp, T>(data, rhs, limit);
	else if constexpr (Op == QualOp::NE)
		return ::yaap::core::kernels::CompareConstToMask64<::yaap::core::kernels::NeOp, T>(data, rhs, limit);
	else if constexpr (Op == QualOp::LT)
		return ::yaap::core::kernels::CompareConstToMask64<::yaap::core::kernels::LtOp, T>(data, rhs, limit);
	else if constexpr (Op == QualOp::LE)
		return ::yaap::core::kernels::CompareConstToMask64<::yaap::core::kernels::LeOp, T>(data, rhs, limit);
	else if constexpr (Op == QualOp::GT)
		return ::yaap::core::kernels::CompareConstToMask64<::yaap::core::kernels::GtOp, T>(data, rhs, limit);
	else
		return ::yaap::core::kernels::CompareConstToMask64<::yaap::core::kernels::GeOp, T>(data, rhs, limit);
}

template <QualOp Op, typename T>
static inline uint64_t
EvalSimdCmpVarWord(const T *__restrict lcol, const T *__restrict rcol, uint16_t limit) noexcept
{
	if constexpr (Op == QualOp::EQ)
		return ::yaap::core::kernels::CompareVarToMask64<::yaap::core::kernels::EqOp, T>(lcol, rcol, limit);
	else if constexpr (Op == QualOp::NE)
		return ::yaap::core::kernels::CompareVarToMask64<::yaap::core::kernels::NeOp, T>(lcol, rcol, limit);
	else if constexpr (Op == QualOp::LT)
		return ::yaap::core::kernels::CompareVarToMask64<::yaap::core::kernels::LtOp, T>(lcol, rcol, limit);
	else if constexpr (Op == QualOp::LE)
		return ::yaap::core::kernels::CompareVarToMask64<::yaap::core::kernels::LeOp, T>(lcol, rcol, limit);
	else if constexpr (Op == QualOp::GT)
		return ::yaap::core::kernels::CompareVarToMask64<::yaap::core::kernels::GtOp, T>(lcol, rcol, limit);
	else
		return ::yaap::core::kernels::CompareVarToMask64<::yaap::core::kernels::GeOp, T>(lcol, rcol, limit);
}

template <QualOp Op, typename T>
static void
EvalDenseFlatCmpConst(const T *__restrict data,
                      const ::yaap::core::EvalValidityMask *__restrict vm,
                      T rhs,
                      uint16_t logical_n,
                      FilterBoolVec &out)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	const bool all_valid = (vm == nullptr || vm->all_valid);
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		const uint64_t t_word = EvalSimdCmpConstWord<Op, T>(data + base, rhs, limit);
		const uint64_t tail = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
		const uint64_t v_word = all_valid ? tail : (vm->words[w] & tail);
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word & v_word;
	}
}

template <QualOp Op, typename T>
static void
EvalDenseFlatCmpVar(const T *__restrict lcol,
                    const T *__restrict rcol,
                    const ::yaap::core::EvalValidityMask *__restrict lvm,
                    const ::yaap::core::EvalValidityMask *__restrict rvm,
                    uint16_t logical_n,
                    FilterBoolVec &out)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	const bool l_all_valid = (lvm == nullptr || lvm->all_valid);
	const bool r_all_valid = (rvm == nullptr || rvm->all_valid);
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		const uint64_t t_word = EvalSimdCmpVarWord<Op, T>(lcol + base, rcol + base, limit);
		const uint64_t tail = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
		uint64_t v_word = tail;
		if (!l_all_valid)
			v_word &= lvm->words[w];
		if (!r_all_valid)
			v_word &= rvm->words[w];
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word & v_word;
	}
}

template <typename T>
static void
DispatchDenseFlatCmpVar(const T *lcol,
                        const T *rcol,
                        const ::yaap::core::EvalValidityMask *lvm,
                        const ::yaap::core::EvalValidityMask *rvm,
                        QualOp op,
                        uint16_t logical_n,
                        FilterBoolVec &out)
{
	switch (op)
	{
		case QualOp::LE: EvalDenseFlatCmpVar<QualOp::LE>(lcol, rcol, lvm, rvm, logical_n, out); break;
		case QualOp::LT: EvalDenseFlatCmpVar<QualOp::LT>(lcol, rcol, lvm, rvm, logical_n, out); break;
		case QualOp::EQ: EvalDenseFlatCmpVar<QualOp::EQ>(lcol, rcol, lvm, rvm, logical_n, out); break;
		case QualOp::GE: EvalDenseFlatCmpVar<QualOp::GE>(lcol, rcol, lvm, rvm, logical_n, out); break;
		case QualOp::GT: EvalDenseFlatCmpVar<QualOp::GT>(lcol, rcol, lvm, rvm, logical_n, out); break;
		case QualOp::NE: EvalDenseFlatCmpVar<QualOp::NE>(lcol, rcol, lvm, rvm, logical_n, out); break;
	}
}

template <typename T>
static void
DispatchDenseFlatCmpConst(const T *data,
                          const ::yaap::core::EvalValidityMask *vm,
                          T rhs,
                          QualOp op,
                          uint16_t logical_n,
                          FilterBoolVec &out)
{
	switch (op)
	{
		case QualOp::LE: EvalDenseFlatCmpConst<QualOp::LE>(data, vm, rhs, logical_n, out); break;
		case QualOp::LT: EvalDenseFlatCmpConst<QualOp::LT>(data, vm, rhs, logical_n, out); break;
		case QualOp::EQ: EvalDenseFlatCmpConst<QualOp::EQ>(data, vm, rhs, logical_n, out); break;
		case QualOp::GE: EvalDenseFlatCmpConst<QualOp::GE>(data, vm, rhs, logical_n, out); break;
		case QualOp::GT: EvalDenseFlatCmpConst<QualOp::GT>(data, vm, rhs, logical_n, out); break;
		case QualOp::NE: EvalDenseFlatCmpConst<QualOp::NE>(data, vm, rhs, logical_n, out); break;
	}
}

template <typename T>
static void
EvalDenseFlatFloatCmpConstPg(const T *__restrict data,
                             const ::yaap::core::EvalValidityMask *__restrict vm,
                             T rhs,
                             QualOp op,
                             uint16_t logical_n,
                             FilterBoolVec &out)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	const bool all_valid = (vm == nullptr || vm->all_valid);
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		uint64_t t_word = 0;
		for (uint16_t bit = 0; bit < limit; ++bit)
		{
			if (CompareTypedValues<T>(data[base + bit], rhs, op))
				t_word |= (uint64_t{1} << bit);
		}
		const uint64_t tail = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
		const uint64_t v_word = all_valid ? tail : (vm->words[w] & tail);
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word & v_word;
	}
}

template <typename T>
static void
EvalDenseFlatFloatCmpVarPg(const T *__restrict lcol,
                           const T *__restrict rcol,
                           const ::yaap::core::EvalValidityMask *__restrict lvm,
                           const ::yaap::core::EvalValidityMask *__restrict rvm,
                           QualOp op,
                           uint16_t logical_n,
                           FilterBoolVec &out)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	const bool l_all_valid = (lvm == nullptr || lvm->all_valid);
	const bool r_all_valid = (rvm == nullptr || rvm->all_valid);
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		uint64_t t_word = 0;
		for (uint16_t bit = 0; bit < limit; ++bit)
		{
			if (CompareTypedValues<T>(lcol[base + bit], rcol[base + bit], op))
				t_word |= (uint64_t{1} << bit);
		}
		const uint64_t tail = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
		uint64_t v_word = tail;
		if (!l_all_valid)
			v_word &= lvm->words[w];
		if (!r_all_valid)
			v_word &= rvm->words[w];
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word & v_word;
	}
}

template <typename T>
static void
EvalTypedCmpConstStep(const PipelineChunk &chunk,
                      const ResolvedInputBinding &lb,
                      T rhs,
                      QualOp op,
                      uint16_t logical_n,
                      bool dense,
                      uint16_t nwords,
                      FilterBoolVec &out)
{
	if (chunk.is_constant(lb.slot))
	{
		const bool valid = !chunk.is_null(lb.slot, 0);
		const bool pass = valid && CompareTypedValues<T>(GetChunkTypedValue<T>(chunk, lb.slot, 0), rhs, op);
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
			out.valid_words[w] = valid ? mask : 0;
			out.true_words[w] = pass ? mask : 0;
		}
		return;
	}
	if (dense && InputIsDirectFlat<T>(chunk, lb))
	{
		if constexpr (std::is_floating_point_v<T>)
			EvalDenseFlatFloatCmpConstPg<T>(
				TryGetChunkTypedColumn<T>(chunk, lb.slot),
				chunk.validity_masks.try_get(lb.slot),
				rhs, op, logical_n, out);
		else
			DispatchDenseFlatCmpConst<T>(
				TryGetChunkTypedColumn<T>(chunk, lb.slot),
				chunk.validity_masks.try_get(lb.slot),
				rhs, op, logical_n, out);
		return;
	}
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		uint64_t t_word = 0, v_word = 0;
		for (uint16_t bit = 0; bit < limit; ++bit)
		{
			const uint16_t row = chunk.physical_row(base + bit);
			if (chunk.is_null(lb.slot, row))
				continue;
			v_word |= (uint64_t{1} << bit);
			if (CompareTypedValues<T>(GetChunkTypedValue<T>(chunk, lb.slot, row), rhs, op))
				t_word |= (uint64_t{1} << bit);
		}
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word;
	}
}

template <typename T>
static void
EvalTypedCmpVarStep(const PipelineChunk &chunk,
                    const ResolvedInputBinding &lb,
                    const ResolvedInputBinding &rb,
                    QualOp op,
                    uint16_t logical_n,
                    bool dense,
                    uint16_t nwords,
                    FilterBoolVec &out)
{
	if (dense && InputIsDirectFlat<T>(chunk, lb) && InputIsDirectFlat<T>(chunk, rb))
	{
		if constexpr (std::is_floating_point_v<T>)
			EvalDenseFlatFloatCmpVarPg<T>(
				TryGetChunkTypedColumn<T>(chunk, lb.slot),
				TryGetChunkTypedColumn<T>(chunk, rb.slot),
				chunk.validity_masks.try_get(lb.slot),
				chunk.validity_masks.try_get(rb.slot),
				op, logical_n, out);
		else
			DispatchDenseFlatCmpVar<T>(
				TryGetChunkTypedColumn<T>(chunk, lb.slot),
				TryGetChunkTypedColumn<T>(chunk, rb.slot),
				chunk.validity_masks.try_get(lb.slot),
				chunk.validity_masks.try_get(rb.slot),
				op, logical_n, out);
		return;
	}
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
		uint64_t t_word = 0, v_word = 0;
		for (uint16_t bit = 0; bit < limit; ++bit)
		{
			const uint16_t row = chunk.physical_row(base + bit);
			if (chunk.is_null(lb.slot, row) || chunk.is_null(rb.slot, row))
				continue;
			v_word |= (uint64_t{1} << bit);
			if (CompareTypedValues<T>(GetChunkTypedValue<T>(chunk, lb.slot, row),
			                          GetChunkTypedValue<T>(chunk, rb.slot, row),
			                          op))
				t_word |= (uint64_t{1} << bit);
		}
		out.valid_words[w] = v_word;
		out.true_words[w] = t_word;
	}
}

static void
EvalFilterStepVector(const FilterStep &step,
                     const FilterInputDesc *inputs,
                     uint16_t n_inputs,
                     FilterInputSlotMode slot_mode,
                     const PipelineChunk &chunk,
                     const char *string_consts,
                     uint16_t logical_n,
                     FilterEvalWorkspace &ws)
{
	const uint16_t nwords = (logical_n + 63u) / 64u;
	FilterBoolVec &out = ws.regs[step.out_bool_reg];
	const bool dense = !chunk.has_selection;

	switch (step.op)
	{
		case FilterStepOp::BOOL_AND:
		{
			const FilterBoolVec &l = ws.regs[step.left_idx];
			const FilterBoolVec &r = ws.regs[step.right_idx];
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
				const uint64_t l_false = (~l.true_words[w]) & l.valid_words[w];
				const uint64_t r_false = (~r.true_words[w]) & r.valid_words[w];
				const uint64_t both_true = l.true_words[w] & r.true_words[w];
				out.true_words[w] = both_true & mask;
				out.valid_words[w] = (both_true | l_false | r_false) & mask;
			}
			return;
		}
		case FilterStepOp::BOOL_OR:
		{
			const FilterBoolVec &l = ws.regs[step.left_idx];
			const FilterBoolVec &r = ws.regs[step.right_idx];
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
				const uint64_t l_false = (~l.true_words[w]) & l.valid_words[w];
				const uint64_t r_false = (~r.true_words[w]) & r.valid_words[w];
				const uint64_t any_true = l.true_words[w] | r.true_words[w];
				out.true_words[w] = any_true & mask;
				out.valid_words[w] = (any_true | (l_false & r_false)) & mask;
			}
			return;
		}
		case FilterStepOp::BOOL_NOT:
		{
			const FilterBoolVec &c = ws.regs[step.left_idx];
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
				out.valid_words[w] = c.valid_words[w] & mask;
				out.true_words[w] = (~c.true_words[w]) & out.valid_words[w];
			}
			return;
		}
		case FilterStepOp::UINT8_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			EvalTypedCmpConstStep<uint8_t>(
				chunk, lb, static_cast<uint8_t>(step.const_value), step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::INT16_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			EvalTypedCmpConstStep<int16_t>(
				chunk, lb, static_cast<int16_t>(step.const_value), step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::INT32_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			EvalTypedCmpConstStep<int32_t>(
				chunk, lb, static_cast<int32_t>(step.const_value), step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::UINT32_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			EvalTypedCmpConstStep<uint32_t>(
				chunk, lb, static_cast<uint32_t>(step.const_value), step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::FLOAT32_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const uint32_t bits = static_cast<uint32_t>(step.const_value);
			float rhs = 0.0f;
			std::memcpy(&rhs, &bits, sizeof(rhs));
			EvalTypedCmpConstStep<float>(chunk, lb, rhs, step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::FLOAT64_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			double rhs = 0.0;
			std::memcpy(&rhs, &step.const_value, sizeof(rhs));
			EvalTypedCmpConstStep<double>(chunk, lb, rhs, step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::INT64_CMP_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const int64_t rhs64 = static_cast<int64_t>(step.const_value);
			if (chunk.is_constant(lb.slot))
			{
				const bool valid = !chunk.is_null(lb.slot, 0);
				const bool pass = valid && CompareValuesOrdered<NumericWideInt>(
					ReadPromotedWide128(chunk, lb, 0), WideIntFromInt64(rhs64), step.cmp_op);
				for (uint16_t w = 0; w < nwords; ++w)
				{
					const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
					out.valid_words[w] = valid ? mask : 0;
					out.true_words[w] = pass ? mask : 0;
				}
				return;
			}
			if (dense && InputIsDirectFlatInt64(chunk, lb))
			{
				DispatchDenseFlatCmpConst<int64_t>(
					chunk.int64_columns[lb.slot],
					chunk.validity_masks.try_get(lb.slot),
					rhs64, step.cmp_op, logical_n, out);
				return;
			}
			const NumericWideInt rhs = WideIntFromInt64(rhs64);
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					if (CompareValuesOrdered<NumericWideInt>(ReadPromotedWide128(chunk, lb, row), rhs, step.cmp_op))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::UINT8_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			EvalTypedCmpVarStep<uint8_t>(chunk, lb, rb, step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::INT16_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			EvalTypedCmpVarStep<int16_t>(chunk, lb, rb, step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::INT32_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			EvalTypedCmpVarStep<int32_t>(chunk, lb, rb, step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::UINT32_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			EvalTypedCmpVarStep<uint32_t>(chunk, lb, rb, step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::FLOAT32_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			EvalTypedCmpVarStep<float>(chunk, lb, rb, step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::FLOAT64_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			EvalTypedCmpVarStep<double>(chunk, lb, rb, step.cmp_op, logical_n, dense, nwords, out);
			return;
		}
		case FilterStepOp::INT64_CMP_VAR:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const ResolvedInputBinding rb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.right_idx);
			const bool numeric_pair = (lb.is_decimal() && rb.is_decimal());
			const uint8_t target_scale = numeric_pair
				? std::max(lb.numeric_scale, rb.numeric_scale) : 0;
			const NumericWideInt l_mul = (numeric_pair && lb.numeric_scale < target_scale)
				? WideIntFromInt64(Pow10ScaleFactor(target_scale - lb.numeric_scale))
				: WideIntFromInt64(1);
			const NumericWideInt r_mul = (numeric_pair && rb.numeric_scale < target_scale)
				? WideIntFromInt64(Pow10ScaleFactor(target_scale - rb.numeric_scale))
				: WideIntFromInt64(1);

			if (dense && l_mul == WideIntFromInt64(1) && r_mul == WideIntFromInt64(1) &&
				InputIsDirectFlatInt64(chunk, lb) && InputIsDirectFlatInt64(chunk, rb))
			{
				DispatchDenseFlatCmpVar<int64_t>(
					chunk.int64_columns[lb.slot],
					chunk.int64_columns[rb.slot],
					chunk.validity_masks.try_get(lb.slot),
					chunk.validity_masks.try_get(rb.slot),
					step.cmp_op,
					logical_n,
					out);
				return;
			}

			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row) || chunk.is_null(rb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					const NumericWideInt l = ReadPromotedWide128(chunk, lb, row) * l_mul;
					const NumericWideInt r = ReadPromotedWide128(chunk, rb, row) * r_mul;
					if (CompareValuesOrdered<NumericWideInt>(l, r, step.cmp_op))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::STRING_EQ_CONST:
		case FilterStepOp::STRING_NE_CONST:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const char *rhs = ResolveFilterConstString(step, string_consts);
			uint64_t rhs_prefix = 0;
			if (rhs != nullptr && step.const_len > 0)
				std::memcpy(&rhs_prefix, rhs, std::min<uint32_t>(8u, step.const_len));

			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					const VecStringRef ref = chunk.get_string_ref(lb.slot, row);
					bool eq = false;
					if (rhs != nullptr && ref.len == step.const_len)
					{
						if (step.const_len == 0)
							eq = true;
						else if (step.const_len <= 8u)
							eq = (ref.prefix == rhs_prefix);
						else if (ref.prefix == rhs_prefix)
						{
							const char *lhs = chunk.get_string_ptr(lb.slot, row);
							eq = lhs != nullptr && std::memcmp(lhs + 8, rhs + 8, step.const_len - 8u) == 0;
						}
					}
					const bool pass = (step.op == FilterStepOp::STRING_EQ_CONST) ? eq : !eq;
					if (pass)
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::STRING_PREFIX_LIKE:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const char *rhs = ResolveFilterConstString(step, string_consts);
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					const VecStringRef ref = chunk.get_string_ref(lb.slot, row);
					bool pass = rhs != nullptr && ref.len >= step.const_len;
					if (pass && step.const_len != 0)
					{
						if (step.const_len <= sizeof(ref.prefix))
							pass = std::memcmp(&ref.prefix, rhs, step.const_len) == 0;
						else
						{
							const char *lhs = chunk.get_string_ptr(lb.slot, row);
							pass = lhs != nullptr && std::memcmp(lhs, rhs, step.const_len) == 0;
						}
					}
					if (pass)
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::STRING_CONTAINS_LIKE:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const char *rhs = ResolveFilterConstString(step, string_consts);
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					const VecStringRef ref = chunk.get_string_ref(lb.slot, row);
					const char *lhs = chunk.get_string_ptr(lb.slot, row);
					if (rhs != nullptr && lhs != nullptr &&
					    ::yaap::core::kernels::FindSubstringFast(lhs, ref.len, rhs, step.const_len) != nullptr)
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::STRING_SQL_LIKE:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const char *rhs = ResolveFilterConstString(step, string_consts);
			::yaap::core::kernels::CompiledSqlLikePattern compiled;
			if (rhs != nullptr)
				compiled.Init(rhs, step.const_len, false);
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0, v_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row))
						continue;
					v_word |= (uint64_t{1} << bit);
					const VecStringRef ref = chunk.get_string_ref(lb.slot, row);
					const char *lhs = chunk.get_string_ptr(lb.slot, row);
					if (rhs != nullptr && lhs != nullptr && compiled.Match(lhs, ref.len))
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = v_word;
				out.true_words[w] = t_word;
			}
			return;
		}
		case FilterStepOp::IS_NULL:
		case FilterStepOp::IS_NOT_NULL:
		{
			const ResolvedInputBinding lb = ResolveInputBinding(inputs, n_inputs, slot_mode, step.left_idx);
			const bool want_null = (step.op == FilterStepOp::IS_NULL);
			if (dense && !chunk.is_constant(lb.slot) && !chunk.has_any_dictionary())
			{
				const ::yaap::core::EvalValidityMask *vm = chunk.validity_masks.try_get(lb.slot);
				if (vm == nullptr || vm->all_valid)
				{
					for (uint16_t w = 0; w < nwords; ++w)
					{
						const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
						out.valid_words[w] = mask;
						out.true_words[w] = want_null ? 0 : mask;
					}
					return;
				}
				for (uint16_t w = 0; w < nwords; ++w)
				{
					const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
					const uint64_t v_bits = vm->words[w] & mask;
					out.valid_words[w] = mask;
					out.true_words[w] = (want_null ? (~v_bits) : v_bits) & mask;
				}
				return;
			}
			for (uint16_t w = 0; w < nwords; ++w)
			{
				const uint64_t mask = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};
				const uint16_t base = static_cast<uint16_t>(w * 64u);
				const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(logical_n - base));
				uint64_t t_word = 0;
				for (uint16_t bit = 0; bit < limit; ++bit)
				{
					const uint16_t row = chunk.physical_row(base + bit);
					if (chunk.is_null(lb.slot, row) == want_null)
						t_word |= (uint64_t{1} << bit);
				}
				out.valid_words[w] = mask;
				out.true_words[w] = t_word;
			}
			return;
		}
	}

	elog(ERROR, "pg_yaap: unsupported filter step op %u", static_cast<unsigned>(step.op));
}

}  /* namespace */

uint16_t
RequiredFilterBoolRegCount(const FilterExprDesc *exprs, uint16_t n_exprs)
{
	uint16_t max_reg = 0;
	for (uint16_t i = 0; i < n_exprs; ++i)
		max_reg = std::max<uint16_t>(max_reg, static_cast<uint16_t>(exprs[i].output_bool_reg + 1));
	return max_reg;
}

bool
MatchSqlPercentLike(const char *lhs, uint32_t lhs_len,
                    const char *pattern, uint32_t pattern_len)
{
	if (lhs == nullptr || pattern == nullptr)
		return false;
	return ::yaap::core::kernels::MatchSqlLikePattern(lhs, lhs_len, pattern, pattern_len, false);
}

uint16_t
EvalFilterProgramVectorized(const FilterInputDesc *inputs,
                            uint16_t n_inputs,
                            FilterInputSlotMode slot_mode,
                            const FilterExprDesc *exprs,
                            uint16_t n_exprs,
                            const FilterStep *steps,
                            uint16_t n_steps,
                            const char *string_consts,
                            const PipelineChunk &chunk,
                            FilterEvalWorkspace &ws,
                            uint16_t *out_sel)
{
	const uint16_t logical_n = chunk.logical_count();
	if (logical_n == 0)
		return 0;
	if (n_exprs == 0 || exprs == nullptr)
	{
		for (uint16_t i = 0; i < logical_n; ++i)
			out_sel[i] = chunk.physical_row(i);
		return logical_n;
	}

	const uint16_t nwords = (logical_n + 63u) / 64u;
	uint64_t surviving[FilterBoolVec::kWords];
	for (uint16_t w = 0; w < nwords; ++w)
		surviving[w] = (w + 1 == nwords) ? TailWordMask(logical_n) : ~uint64_t{0};

	for (uint16_t expr_idx = 0; expr_idx < n_exprs; ++expr_idx)
	{
		const FilterExprDesc &expr = exprs[expr_idx];
		const uint16_t expr_end = static_cast<uint16_t>(expr.first_step_idx + expr.n_steps);
		if (expr_end > n_steps || expr.output_bool_reg >= FILTER_MAX_BOOL_REGS)
			elog(ERROR, "pg_yaap: filter expression step/register range overflow");

		for (uint16_t step_idx = expr.first_step_idx; step_idx < expr_end; ++step_idx)
		{
			const FilterStep &step = steps[step_idx];
			if (step.out_bool_reg >= FILTER_MAX_BOOL_REGS)
				elog(ERROR, "pg_yaap: filter step bool register overflow");
			EvalFilterStepVector(step, inputs, n_inputs, slot_mode,
				chunk, string_consts, logical_n, ws);
		}

		uint64_t any_alive = 0;
		const FilterBoolVec &res = ws.regs[expr.output_bool_reg];
		for (uint16_t w = 0; w < nwords; ++w)
		{
			surviving[w] &= res.true_words[w];
			any_alive |= surviving[w];
		}
		/* Conjunctive early-exit: if 0 rows survive, skip remaining clauses! */
		if (any_alive == 0)
			return 0;
	}

	uint16_t selected = 0;
	if (!chunk.has_selection)
	{
		for (uint16_t w = 0; w < nwords; ++w)
		{
			uint64_t bits = surviving[w];
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			while (bits != 0)
			{
				const uint16_t tz = static_cast<uint16_t>(__builtin_ctzll(bits));
				out_sel[selected++] = static_cast<uint16_t>(base + tz);
				bits &= (bits - 1u);
			}
		}
	}
	else
	{
		const uint16_t *in_sel = chunk.sel.row_ids;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			uint64_t bits = surviving[w];
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			while (bits != 0)
			{
				const uint16_t tz = static_cast<uint16_t>(__builtin_ctzll(bits));
				out_sel[selected++] = in_sel[base + tz];
				bits &= (bits - 1u);
			}
		}
	}
	return selected;
}

bool
EvalJoinFilterProgramAtRow0(const HashJoinFilterInputDesc *inputs,
                            uint16_t n_inputs,
                            const FilterExprDesc *exprs,
                            uint16_t n_exprs,
                            const FilterStep *steps,
                            uint16_t n_steps,
                            const char *string_consts,
                            const PipelineChunk &filter_chunk)
{
	if (n_inputs == 0 || n_exprs == 0 || n_steps == 0)
		return true;

	/* Fast 1-row Kleene 3-valued evaluation using two 64-bit masks over reg IDs! */
	static_assert(FILTER_MAX_BOOL_REGS <= 64, "FILTER_MAX_BOOL_REGS fits in uint64_t");
	uint64_t true_regs = 0;
	uint64_t valid_regs = 0;

	for (uint16_t expr_idx = 0; expr_idx < n_exprs; ++expr_idx)
	{
		const FilterExprDesc &expr = exprs[expr_idx];
		const uint16_t end_step = static_cast<uint16_t>(expr.first_step_idx + expr.n_steps);
		if (end_step > n_steps || expr.output_bool_reg >= FILTER_MAX_BOOL_REGS)
			elog(ERROR, "pg_yaap: hash join filter expr step range out of bounds");

		for (uint16_t step_idx = expr.first_step_idx; step_idx < end_step; ++step_idx)
		{
			const FilterStep &step = steps[step_idx];
			const uint64_t out_bit = (uint64_t{1} << step.out_bool_reg);
			bool valid = false;
			bool pass = false;

			switch (step.op)
			{
				case FilterStepOp::BOOL_AND:
				{
					const bool lv = ((valid_regs >> step.left_idx) & 1u) != 0;
					const bool rv = ((valid_regs >> step.right_idx) & 1u) != 0;
					const bool lt = ((true_regs >> step.left_idx) & 1u) != 0;
					const bool rt = ((true_regs >> step.right_idx) & 1u) != 0;
					pass = lt && rt;
					valid = pass || (lv && !lt) || (rv && !rt);
					break;
				}
				case FilterStepOp::BOOL_OR:
				{
					const bool lv = ((valid_regs >> step.left_idx) & 1u) != 0;
					const bool rv = ((valid_regs >> step.right_idx) & 1u) != 0;
					const bool lt = ((true_regs >> step.left_idx) & 1u) != 0;
					const bool rt = ((true_regs >> step.right_idx) & 1u) != 0;
					pass = lt || rt;
					valid = pass || (lv && !lt && rv && !rt);
					break;
				}
				case FilterStepOp::BOOL_NOT:
				{
					valid = ((valid_regs >> step.left_idx) & 1u) != 0;
					pass = valid && (((true_regs >> step.left_idx) & 1u) == 0);
					break;
				}
				case FilterStepOp::UINT8_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
						pass = CompareTypedValues<uint8_t>(
							filter_chunk.get_uint8(static_cast<uint8_t>(step.left_idx), 0),
							static_cast<uint8_t>(step.const_value), step.cmp_op);
					break;
				case FilterStepOp::INT16_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
						pass = CompareTypedValues<int16_t>(
							filter_chunk.get_int16(static_cast<uint8_t>(step.left_idx), 0),
							static_cast<int16_t>(step.const_value), step.cmp_op);
					break;
				case FilterStepOp::INT32_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
						pass = CompareTypedValues<int32_t>(
							filter_chunk.get_int32(static_cast<uint8_t>(step.left_idx), 0),
							static_cast<int32_t>(step.const_value), step.cmp_op);
					break;
				case FilterStepOp::UINT32_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
						pass = CompareTypedValues<uint32_t>(
							filter_chunk.get_uint32(static_cast<uint8_t>(step.left_idx), 0),
							static_cast<uint32_t>(step.const_value), step.cmp_op);
					break;
				case FilterStepOp::FLOAT32_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const uint32_t bits = static_cast<uint32_t>(step.const_value);
						float rhs = 0.0f;
						std::memcpy(&rhs, &bits, sizeof(rhs));
						pass = CompareTypedValues<float>(
							filter_chunk.get_float32(static_cast<uint8_t>(step.left_idx), 0),
							rhs, step.cmp_op);
					}
					break;
				case FilterStepOp::FLOAT64_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						double rhs = 0.0;
						std::memcpy(&rhs, &step.const_value, sizeof(rhs));
						pass = CompareTypedValues<double>(
							filter_chunk.get_double(static_cast<uint8_t>(step.left_idx), 0),
							rhs, step.cmp_op);
					}
					break;
				case FilterStepOp::INT64_CMP_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const uint8_t lslot = static_cast<uint8_t>(step.left_idx);
						const NumericWideInt lhs = (inputs != nullptr && step.left_idx < n_inputs)
							? ReadPromotedWide128Core(
								filter_chunk, lslot, inputs[step.left_idx].storage_phys,
								inputs[step.left_idx].is_decimal(), inputs[step.left_idx].is_decimal(),
								inputs[step.left_idx].numeric_scale, 0)
							: WideIntFromInt64(filter_chunk.get_int64(lslot, 0));
						pass = CompareValuesOrdered<NumericWideInt>(
							lhs, WideIntFromInt64(static_cast<int64_t>(step.const_value)), step.cmp_op);
					}
					break;
				case FilterStepOp::UINT8_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
						pass = CompareTypedValues<uint8_t>(
							filter_chunk.get_uint8(static_cast<uint8_t>(step.left_idx), 0),
							filter_chunk.get_uint8(static_cast<uint8_t>(step.right_idx), 0),
							step.cmp_op);
					break;
				case FilterStepOp::INT16_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
						pass = CompareTypedValues<int16_t>(
							filter_chunk.get_int16(static_cast<uint8_t>(step.left_idx), 0),
							filter_chunk.get_int16(static_cast<uint8_t>(step.right_idx), 0),
							step.cmp_op);
					break;
				case FilterStepOp::INT32_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
						pass = CompareTypedValues<int32_t>(
							filter_chunk.get_int32(static_cast<uint8_t>(step.left_idx), 0),
							filter_chunk.get_int32(static_cast<uint8_t>(step.right_idx), 0),
							step.cmp_op);
					break;
				case FilterStepOp::UINT32_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
						pass = CompareTypedValues<uint32_t>(
							filter_chunk.get_uint32(static_cast<uint8_t>(step.left_idx), 0),
							filter_chunk.get_uint32(static_cast<uint8_t>(step.right_idx), 0),
							step.cmp_op);
					break;
				case FilterStepOp::FLOAT32_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
						pass = CompareTypedValues<float>(
							filter_chunk.get_float32(static_cast<uint8_t>(step.left_idx), 0),
							filter_chunk.get_float32(static_cast<uint8_t>(step.right_idx), 0),
							step.cmp_op);
					break;
				case FilterStepOp::FLOAT64_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
						pass = CompareTypedValues<double>(
							filter_chunk.get_double(static_cast<uint8_t>(step.left_idx), 0),
							filter_chunk.get_double(static_cast<uint8_t>(step.right_idx), 0),
							step.cmp_op);
					break;
				case FilterStepOp::INT64_CMP_VAR:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0) &&
						!filter_chunk.is_null(static_cast<uint8_t>(step.right_idx), 0);
					if (valid)
					{
						const uint8_t lslot = static_cast<uint8_t>(step.left_idx);
						const uint8_t rslot = static_cast<uint8_t>(step.right_idx);
						NumericWideInt l = (inputs != nullptr && step.left_idx < n_inputs)
							? ReadPromotedWide128Core(
								filter_chunk, lslot, inputs[step.left_idx].storage_phys,
								inputs[step.left_idx].is_decimal(), inputs[step.left_idx].is_decimal(),
								inputs[step.left_idx].numeric_scale, 0)
							: WideIntFromInt64(filter_chunk.get_int64(lslot, 0));
						NumericWideInt r = (inputs != nullptr && step.right_idx < n_inputs)
							? ReadPromotedWide128Core(
								filter_chunk, rslot, inputs[step.right_idx].storage_phys,
								inputs[step.right_idx].is_decimal(), inputs[step.right_idx].is_decimal(),
								inputs[step.right_idx].numeric_scale, 0)
							: WideIntFromInt64(filter_chunk.get_int64(rslot, 0));
						if (inputs != nullptr && step.left_idx < n_inputs && step.right_idx < n_inputs &&
							inputs[step.left_idx].is_decimal() &&
							inputs[step.right_idx].is_decimal())
						{
							const uint8_t target_scale = std::max(
								inputs[step.left_idx].numeric_scale,
								inputs[step.right_idx].numeric_scale);
							if (inputs[step.left_idx].numeric_scale < target_scale)
								l *= WideIntFromInt64(Pow10ScaleFactor(target_scale - inputs[step.left_idx].numeric_scale));
							if (inputs[step.right_idx].numeric_scale < target_scale)
								r *= WideIntFromInt64(Pow10ScaleFactor(target_scale - inputs[step.right_idx].numeric_scale));
						}
						pass = CompareValuesOrdered<NumericWideInt>(l, r, step.cmp_op);
					}
					break;
				case FilterStepOp::STRING_EQ_CONST:
				case FilterStepOp::STRING_NE_CONST:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const VecStringRef ref = filter_chunk.get_string_ref(static_cast<uint8_t>(step.left_idx), 0);
						const char *lhs = filter_chunk.get_string_ptr(static_cast<uint8_t>(step.left_idx), 0);
						const char *rhs = ResolveFilterConstString(step, string_consts);
						const bool eq = (lhs != nullptr || ref.len == 0) && rhs != nullptr &&
							ref.len == step.const_len &&
							(step.const_len == 0 || std::memcmp(lhs, rhs, step.const_len) == 0);
						pass = (step.op == FilterStepOp::STRING_EQ_CONST) ? eq : !eq;
					}
					break;
				case FilterStepOp::STRING_PREFIX_LIKE:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const VecStringRef ref = filter_chunk.get_string_ref(static_cast<uint8_t>(step.left_idx), 0);
						const char *rhs = ResolveFilterConstString(step, string_consts);
						pass = rhs != nullptr && ref.len >= step.const_len;
						if (pass && step.const_len != 0)
						{
							if (step.const_len <= sizeof(ref.prefix))
								pass = std::memcmp(&ref.prefix, rhs, step.const_len) == 0;
							else
							{
								const char *lhs = filter_chunk.get_string_ptr(static_cast<uint8_t>(step.left_idx), 0);
								pass = lhs != nullptr && std::memcmp(lhs, rhs, step.const_len) == 0;
							}
						}
					}
					break;
				case FilterStepOp::STRING_CONTAINS_LIKE:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const VecStringRef ref = filter_chunk.get_string_ref(static_cast<uint8_t>(step.left_idx), 0);
						const char *rhs = ResolveFilterConstString(step, string_consts);
						const char *lhs = filter_chunk.get_string_ptr(static_cast<uint8_t>(step.left_idx), 0);
						pass = (rhs != nullptr && lhs != nullptr &&
						        ::yaap::core::kernels::FindSubstringFast(lhs, ref.len, rhs, step.const_len) != nullptr);
					}
					break;
				case FilterStepOp::STRING_SQL_LIKE:
					valid = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					if (valid)
					{
						const VecStringRef ref = filter_chunk.get_string_ref(static_cast<uint8_t>(step.left_idx), 0);
						const char *rhs = ResolveFilterConstString(step, string_consts);
						const char *lhs = filter_chunk.get_string_ptr(static_cast<uint8_t>(step.left_idx), 0);
						pass = MatchSqlPercentLike(lhs, ref.len, rhs, step.const_len);
					}
					break;
				case FilterStepOp::IS_NULL:
					valid = true;
					pass = filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					break;
				case FilterStepOp::IS_NOT_NULL:
					valid = true;
					pass = !filter_chunk.is_null(static_cast<uint8_t>(step.left_idx), 0);
					break;
			}

			if (valid)
				valid_regs |= out_bit;
			else
				valid_regs &= ~out_bit;
			if (pass)
				true_regs |= out_bit;
			else
				true_regs &= ~out_bit;
		}

		if (((true_regs >> expr.output_bool_reg) & 1u) == 0)
			return false;
	}
	return true;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
