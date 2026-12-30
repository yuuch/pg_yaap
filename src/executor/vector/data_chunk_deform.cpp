#include "vector/data_chunk_deform.hpp"
#include "postgres/types/pg_numeric_layout.h"

extern "C" {
#include "postgres.h"
#include "access/htup_details.h"
#include "access/tupdesc_details.h"
#include "postgres/compat/pg_tupdesc_compat.h"
#include "fmgr.h"
#include "utils/builtins.h"
#include "utils/elog.h"
#include "utils/fmgrprotos.h"
#include "utils/numeric.h"
#include "postgres/compat/pg_compat.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"
#include "common/exec_runtime_config.hpp"
#include "eval/eval_batch.hpp"

namespace pg_yaap
{

DataChunkDeformer::DataChunkDeformer(MemoryContext mcxt, TupleDesc desc, const DeformProgram *program)
	: desc_(desc),
	  program_(mcxt),
	  target_cacheoff_(PgMemoryContextAllocator<int32_t>(mcxt)),
	  target_num_prec_(PgMemoryContextAllocator<int32_t>(mcxt)),
	  target_num_scale_(PgMemoryContextAllocator<int32_t>(mcxt))
{
	if (program != nullptr)
		program_.targets.assign(program->targets.begin(), program->targets.end());
	program_.ntargets = program != nullptr ? program->ntargets : 0;
	program_.last_att_index = program != nullptr ? program->last_att_index : -1;
	if (desc_ == nullptr || program_.ntargets <= 0 ||
		program_.last_att_index < 0 || program_.last_att_index >= desc_->natts)
		return;

	const size_t n_targets = static_cast<size_t>(program_.ntargets);
	target_cacheoff_.assign(n_targets, 0);
	target_num_prec_.assign(n_targets, 0);
	target_num_scale_.assign(n_targets, 0);

	/*
	 * Numeric targets decode straight into the column's declared scale.  The
	 * attribute's own typmod is -1 for domain columns, so peel it here once
	 * (see PgEffectiveAttTypmod) instead of consulting the raw atttypmod per
	 * row, which decoded domain-over-NUMERIC(p,s) at the default scale.
	 */
	for (int i = 0; i < program_.ntargets; ++i)
	{
		const DeformTarget &t = program_.targets[i];
		if (t.decode_kind != yaap::postgres::PgDeformKind::kNumeric &&
			t.decode_kind != yaap::postgres::PgDeformKind::kNumeric128)
			continue;
		Form_pg_attribute att = TupleDescAttr(desc_, t.att_index);
		const int32_t typmod = (t.typmod_override >= static_cast<int32_t>(VARHDRSZ))
			? t.typmod_override
			: yaap::postgres::PgEffectiveAttTypmod(att->atttypid, att->atttypmod);
		target_num_prec_[i] = yaap::postgres::PgGetNumericPrecisionFromTypmod(typmod);
		target_num_scale_[i] = yaap::postgres::PgGetNumericScaleFromTypmod(typmod);
	}

	uint32 off = 0;
	int next_t = 0;
	bool fixed = true;
	for (int a = 0; a <= program_.last_att_index; ++a)
	{
		PgYaapTupleAttr *att = pg_yaap_tupdesc_attr(desc_, a);
		if (att->attlen <= 0)
		{
			fixed = false;
			break;
		}
		off = pg_yaap_att_align_nominal(off, att);
		while (next_t < program_.ntargets && program_.targets[next_t].att_index == a)
		{
			target_cacheoff_[next_t] = static_cast<int32_t>(off);
			++next_t;
		}
		off += att->attlen;
	}
	all_targets_fixed_off_ = fixed && (next_t == program_.ntargets);
}

namespace {

inline void
MarkDeformDecimalSpecial(DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk,
                         uint16_t chunk_slot) noexcept
{
	if (owner_chunk != nullptr && chunk_slot < kDataChunkMaxSlots)
		owner_chunk->set_dec_may_have_special(chunk_slot);
	yaap::core::decimal_special::Note();
}

static inline bool
TryDecodeNumericWideWithRoundFallback(const Datum unpacked_datum,
									   const struct varlena *detoasted,
									   const struct varlena *raw_vl,
									   int target_scale,
									   NumericWideInt &out_wide)
{
	if (yaap::postgres::TryFastNumericToScaledWideInt(unpacked_datum, target_scale, &out_wide))
		return true;

	return yaap::postgres::InvokePgKernelCall([&]() -> bool {
		Datum rounded = DirectFunctionCall2(numeric_round, unpacked_datum, Int32GetDatum(target_scale));
		struct varlena *r_raw = reinterpret_cast<struct varlena *>(DatumGetPointer(rounded));
		struct varlena *r_packed = VARATT_IS_EXTENDED(r_raw) ? PG_DETOAST_DATUM_PACKED(rounded) : r_raw;
		const bool ok = yaap::postgres::TryFastNumericToScaledWideInt(
			PointerGetDatum(r_packed), target_scale, &out_wide);
		if (r_packed != nullptr && r_packed != r_raw)
			pfree(r_packed);
		if (r_raw != nullptr && r_raw != detoasted && r_raw != raw_vl)
			pfree(r_raw);
		return ok;
	});
}

/* The special value of a NUMERIC datum as the code of its DECIMAL bank. */
inline int64_t
DeformSpecial64(const struct varlena *num,
                DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk,
                uint16_t chunk_slot) noexcept
{
	using yaap::core::kDecimal64Infinity;
	using yaap::core::kDecimal64NegInfinity;
	using yaap::core::kDecimal64NaN;
	MarkDeformDecimalSpecial(owner_chunk, chunk_slot);
	const int sign = yaap::postgres::PgNumericInfinitySign(num);
	return (sign > 0) ? kDecimal64Infinity : (sign < 0) ? kDecimal64NegInfinity : kDecimal64NaN;
}

inline NumericWideInt
DeformSpecialWide(const struct varlena *num,
                  DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk,
                  uint16_t chunk_slot) noexcept
{
	MarkDeformDecimalSpecial(owner_chunk, chunk_slot);
	const int sign = yaap::postgres::PgNumericInfinitySign(num);
	return (sign > 0) ? yaap::core::kDecimalInfinity
					  : (sign < 0) ? yaap::core::kDecimalNegInfinity : yaap::core::kDecimalNaN;
}

}  // namespace

void
ResetDeformDecimalSpecial(DataChunk<DEFAULT_CHUNK_SIZE> &chunk,
                          const DeformProgram &first,
                          const DeformProgram &second)
{
	for (const DeformProgram *program : {&first, &second})
	{
		for (int i = 0; i < program->ntargets; ++i)
		{
			const DeformTarget &t = program->targets[i];
			if (t.chunk_slot < kDataChunkMaxSlots &&
				(t.decode_kind == yaap::postgres::PgDeformKind::kNumeric ||
				 t.decode_kind == yaap::postgres::PgDeformKind::kNumeric128))
				chunk.clear_dec_special_bit(t.chunk_slot);
		}
	}
}

void
DecodeNumeric64ToSlot(const char *attptr,
                      int target_prec,
                      int target_scale,
                      int64_t *dst_i64,
                      DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk,
                      uint16_t chunk_slot)
{
	const struct varlena *raw_vl = reinterpret_cast<const struct varlena *>(attptr);
	struct varlena *detoasted = (VARATT_IS_EXTERNAL(raw_vl) || VARATT_IS_COMPRESSED(raw_vl))
		? yaap::postgres::InvokePgKernelCall([&]() {
			  return pg_detoast_datum_packed(const_cast<struct varlena *>(raw_vl));
		  })
		: const_cast<struct varlena *>(raw_vl);
	yaap::postgres::ScopedPallocPtr<struct varlena> guard(
		detoasted, const_cast<struct varlena *>(raw_vl));

	const Datum unpacked_datum = PointerGetDatum(detoasted);
	/* The fast decoders reject NaN / Infinity: only then is it looked at. */
	if (yaap::postgres::TryFastNumericToScaledInt64(unpacked_datum, target_scale, dst_i64))
		return;

	if (yaap::postgres::PgNumericIsSpecial(detoasted))
	{
		*dst_i64 = DeformSpecial64(detoasted, owner_chunk, chunk_slot);
		return;
	}

	NumericWideInt wide_val = 0;
	if (!TryDecodeNumericWideWithRoundFallback(unpacked_datum, detoasted, raw_vl, target_scale, wide_val))
	{
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::NUMERIC_OUT_OF_RANGE,
			"pg_yaap: numeric value out of 128-bit decimal range or loses precision (scale=" +
				std::to_string(target_scale) + ")",
			ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE);
	}

	if (!WideIntFitsInt64(wide_val) ||
		!yaap::core::Decimal64IsFinite(static_cast<int64_t>(WideIntLow64(wide_val))))
	{
		const int eff_prec = target_prec > 0 ? target_prec : yaap::core::kDefaultNumericPrecision;
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::NUMERIC_OUT_OF_RANGE,
			"pg_yaap: numeric value out of range for DECIMAL(" +
				std::to_string(eff_prec) + "," + std::to_string(target_scale) + ")",
			ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE);
	}
	*dst_i64 = static_cast<int64_t>(WideIntLow64(wide_val));
}

void
DecodeNumeric128ToSlot(const char *attptr,
                       int target_scale,
                       NumericWideInt *dst_i128,
                       DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk,
                       uint16_t chunk_slot)
{
	const struct varlena *raw_vl = reinterpret_cast<const struct varlena *>(attptr);
	struct varlena *detoasted = (VARATT_IS_EXTERNAL(raw_vl) || VARATT_IS_COMPRESSED(raw_vl))
		? yaap::postgres::InvokePgKernelCall([&]() {
			  return pg_detoast_datum_packed(const_cast<struct varlena *>(raw_vl));
		  })
		: const_cast<struct varlena *>(raw_vl);
	yaap::postgres::ScopedPallocPtr<struct varlena> guard(
		detoasted, const_cast<struct varlena *>(raw_vl));

	const Datum unpacked_datum = PointerGetDatum(detoasted);
	/* The fast decoders reject NaN / Infinity: only then is it looked at. */
	int64_t scaled = 0;
	if (yaap::postgres::TryFastNumericToScaledInt64(unpacked_datum, target_scale, &scaled))
	{
		*dst_i128 = WideIntFromInt64(scaled);
		return;
	}

	if (yaap::postgres::PgNumericIsSpecial(detoasted))
	{
		*dst_i128 = DeformSpecialWide(detoasted, owner_chunk, chunk_slot);
		return;
	}

	NumericWideInt wide_val = 0;
	if (!TryDecodeNumericWideWithRoundFallback(unpacked_datum, detoasted, raw_vl, target_scale, wide_val))
	{
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::NUMERIC_OUT_OF_RANGE,
			"pg_yaap: numeric value out of 128-bit decimal range or loses precision (scale=" +
				std::to_string(target_scale) + ")",
			ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE);
	}
	*dst_i128 = wide_val;
}

static inline void
DecodeDeformTarget(TupleDesc desc,
                   const DeformTarget &t,
                   int attnum,
                   const char *attptr,
                   uint32 row_idx,
                   int32_t num_prec,
                   int32_t num_scale,
                   const DeformBindings &bindings)
{
	using yaap::postgres::PgDeformKind;
	switch (t.decode_kind)
	{
		case PgDeformKind::kInt16:
			((int16_t *) bindings.columns_data[t.dst_col])[row_idx] =
				*reinterpret_cast<const int16_t *>(attptr);
			break;

		case PgDeformKind::kBool1:
			((uint8_t *) bindings.columns_data[t.dst_col])[row_idx] =
				(*reinterpret_cast<const uint8_t *>(attptr) != 0) ? 1 : 0;
			break;

		case PgDeformKind::kChar1:
			((uint8_t *) bindings.columns_data[t.dst_col])[row_idx] =
				*reinterpret_cast<const uint8_t *>(attptr);
			break;

		case PgDeformKind::kInt32:
		case PgDeformKind::kDate32:
			((int32_t *) bindings.columns_data[t.dst_col])[row_idx] =
				*reinterpret_cast<const int32_t *>(attptr);
			break;

		case PgDeformKind::kUInt32:
			((uint32_t *) bindings.columns_data[t.dst_col])[row_idx] =
				*reinterpret_cast<const uint32_t *>(attptr);
			break;

		case PgDeformKind::kInt64:
			((int64_t *) bindings.columns_data[t.dst_col])[row_idx] =
				*reinterpret_cast<const int64_t *>(attptr);
			break;

		case PgDeformKind::kFloat4:
			((float *) bindings.columns_data[t.dst_col])[row_idx] =
				*reinterpret_cast<const float *>(attptr);
			break;

		case PgDeformKind::kFloat8:
			((double *) bindings.columns_data[t.dst_col])[row_idx] =
				*reinterpret_cast<const double *>(attptr);
			break;

		case PgDeformKind::kBpchar1:
		{
			const struct varlena *raw_vl = reinterpret_cast<const struct varlena *>(attptr);
			struct varlena *detoasted = (VARATT_IS_EXTERNAL(raw_vl) || VARATT_IS_COMPRESSED(raw_vl))
				? yaap::postgres::InvokePgKernelCall([&]() {
					  return pg_detoast_datum_packed(const_cast<struct varlena *>(raw_vl));
				  })
				: const_cast<struct varlena *>(raw_vl);
			yaap::postgres::ScopedPallocPtr<struct varlena> guard(
				detoasted, const_cast<struct varlena *>(raw_vl));
			const int len = VARSIZE_ANY_EXHDR(detoasted);
			((uint8_t *) bindings.columns_data[t.dst_col])[row_idx] =
				(len > 0) ? static_cast<uint8_t>(*VARDATA_ANY(detoasted)) : static_cast<uint8_t>(' ');
			break;
		}

		case PgDeformKind::kNumeric:
		{
			DecodeNumeric64ToSlot(
				attptr,
				num_prec,
				num_scale,
				&((int64_t *) bindings.columns_data[t.dst_col])[row_idx],
				bindings.owner_chunk,
				t.chunk_slot);
			break;
		}

		case PgDeformKind::kNumeric128:
		{
			DecodeNumeric128ToSlot(
				attptr,
				num_scale,
				&((NumericWideInt *) bindings.columns_data[t.dst_col])[row_idx],
				bindings.owner_chunk,
				t.chunk_slot);
			break;
		}

		case PgDeformKind::kStringRef:
		case PgDeformKind::kVarlenaRaw:
		{
			const struct varlena *vl = (const struct varlena *) attptr;
			struct varlena *detoasted = (VARATT_IS_EXTERNAL(vl) || VARATT_IS_COMPRESSED(vl))
				? yaap::postgres::InvokePgKernelCall([&]() {
					  return pg_detoast_datum_packed(const_cast<struct varlena *>(vl));
				  })
				: const_cast<struct varlena *>(vl);
			yaap::postgres::ScopedPallocPtr<struct varlena> guard(
				detoasted, const_cast<struct varlena *>(vl));
			const char *bytes = VARDATA_ANY(detoasted);
			uint32_t len = (uint32_t) VARSIZE_ANY_EXHDR(detoasted);
			VecStringRef ref = (t.chunk_slot < kDataChunkMaxSlots)
				? bindings.owner_chunk->store_column_string_bytes(t.chunk_slot, bytes, len)
				: bindings.owner_chunk->store_string_bytes(bytes, len);
			((VecStringRef *) bindings.columns_data[t.dst_col])[row_idx] = ref;
			break;
		}

		case PgDeformKind::kFixedBytes:
		{
			uint32_t len = t.fixed_byte_len;
			if (len == 0)
			{
				PgYaapTupleAttr *att = pg_yaap_tupdesc_attr(desc, attnum);
				len = (att->attlen > 0) ? static_cast<uint32_t>(att->attlen) : 0;
			}
			VecStringRef ref = (t.chunk_slot < kDataChunkMaxSlots)
				? bindings.owner_chunk->store_column_string_bytes(t.chunk_slot, attptr, len)
				: bindings.owner_chunk->store_string_bytes(attptr, len);
			((VecStringRef *) bindings.columns_data[t.dst_col])[row_idx] = ref;
			break;
		}

		case PgDeformKind::kName:
		{
			uint32_t len = static_cast<uint32_t>(strnlen(attptr, NAMEDATALEN));
			VecStringRef ref = (t.chunk_slot < kDataChunkMaxSlots)
				? bindings.owner_chunk->store_column_string_bytes(t.chunk_slot, attptr, len)
				: bindings.owner_chunk->store_string_bytes(attptr, len);
			((VecStringRef *) bindings.columns_data[t.dst_col])[row_idx] = ref;
			break;
		}
	}
}

/*
 * Native offset-walking deformer. Mirrors slot_deform_heap_tuple_internal
 * (src/backend/executor/execTuples.c) but writes directly into columnar
 * destination slots instead of a TupleTableSlot, skipping every attribute
 * that is not a deform target. Targets are pre-sorted by att_index in
 * DeformProgram::finalize(), so a single forward walk over [0, last_att_index]
 * decodes every needed column without re-walking the tuple per column
 * (which is what `nocachegetattr` does, and what dominates Q1's profile).
 */
void
DataChunkDeformer::deform_tuple_header(HeapTupleHeader tuphdr,
									   uint32 row_idx,
									   const DeformBindings &bindings)
{
	if (!jit_path_logged_ && pg_yaap::GetExecRuntimeConfig().trace_hooks)
	{
		jit_path_logged_ = true;
		elog(DEBUG2,
			 "pg_yaap: deformer dispatch targets=%d last_att=%d path=%s",
			 program_.ntargets,
			 program_.last_att_index,
			 jit_func_ != nullptr ? "jit" : "interpreter");
	}

	if (jit_func_ != nullptr)
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			jit_func_(tuphdr,
					  const_cast<void **>(bindings.columns_data),
					  const_cast<void **>(reinterpret_cast<void * const *>(bindings.columns_validity)),
					  row_idx, bindings.owner_chunk);
		});
		return;
	}

	if (program_.ntargets == 0)
		return;

	const bool		hasnulls = (tuphdr->t_infomask & HEAP_HASNULL) != 0;
	const int		natts = desc_->natts;
	const int		walk_to = program_.last_att_index;
	const int		tup_natts = HeapTupleHeaderGetNatts(tuphdr);
	const int		limit_att = (tup_natts < natts) ? tup_natts : natts;
	char		   *tp = (char *) tuphdr + tuphdr->t_hoff;

	if (all_targets_fixed_off_ && !hasnulls && walk_to < limit_att)
	{
		for (int i = 0; i < program_.ntargets; ++i)
		{
			const DeformTarget &t = program_.targets[i];
			DecodeDeformTarget(desc_, t, t.att_index, tp + target_cacheoff_[i], row_idx,
							   target_num_prec_[i], target_num_scale_[i], bindings);
		}
		return;
	}

	const uint8	   *bp = tuphdr->t_bits;
	uint32			off = 0;
	int				next_target = 0;

	for (int attnum = 0; attnum <= walk_to && attnum < limit_att; attnum++)
	{
		PgYaapTupleAttr *att = pg_yaap_tupdesc_attr(desc_, attnum);
		bool		isnull = hasnulls && att_isnull(attnum, bp);

		if (isnull)
		{
			while (next_target < program_.ntargets &&
				   program_.targets[next_target].att_index == attnum)
			{
				const DeformTarget &t = program_.targets[next_target];
				bindings.columns_validity[t.dst_col]->set_null(static_cast<uint16_t>(row_idx));
				next_target++;
			}
			continue;
		}

		if (att->attlen == -1)
			off = pg_yaap_att_align_pointer(off, att, -1, tp + off);
		else if (att->attlen != 0)
			off = pg_yaap_att_align_nominal(off, att);

		const char *attptr = tp + off;

		while (next_target < program_.ntargets &&
			   program_.targets[next_target].att_index == attnum)
		{
			const DeformTarget &t = program_.targets[next_target];
			DecodeDeformTarget(desc_, t, attnum, attptr, row_idx,
							   target_num_prec_[next_target], target_num_scale_[next_target],
							   bindings);
			next_target++;
		}

		if (att->attlen > 0)
			off += att->attlen;
		else if (att->attlen == -1)
			off += VARSIZE_ANY(tp + off);
		else
			off += strlen(tp + off) + 1;
	}

	while (next_target < program_.ntargets)
	{
		const DeformTarget &t = program_.targets[next_target];
		PgYaapTupleAttr *att = pg_yaap_tupdesc_attr(desc_, t.att_index);
		bool isnull = true;
		Datum missing = (Datum) 0;
		if (att->atthasmissing)
		{
			if (desc_->constr != nullptr && desc_->constr->missing != nullptr)
			{
				const AttrMissing &am = desc_->constr->missing[t.att_index];
				if (am.am_present)
				{
					missing = am.am_value;
					isnull = false;
				}
			}
			else
			{
				/* getmissingattr() returns a TopMemoryContext-cached datum; never pfree it. */
				missing = yaap::postgres::InvokePgKernelCall([&]() {
					return getmissingattr(desc_, t.att_index + 1, &isnull);
				});
			}
		}
		if (isnull)
		{
			bindings.columns_validity[t.dst_col]->set_null(static_cast<uint16_t>(row_idx));
		}
		else
		{
			alignas(8) char byval_buf[sizeof(Datum)] = {0};
			const char *attptr;
			if (att->attbyval)
			{
				store_att_byval(byval_buf, missing, att->attlen);
				attptr = byval_buf;
			}
			else
			{
				attptr = reinterpret_cast<const char *>(DatumGetPointer(missing));
			}
			DecodeDeformTarget(desc_, t, t.att_index, attptr, row_idx,
							   target_num_prec_[next_target], target_num_scale_[next_target],
							   bindings);
		}
		next_target++;
	}
}

void
DataChunkDeformer::deform_tuple_headers_batch(const HeapTupleHeader *tuphdrs,
											  uint32 n,
											  uint32 base_row_idx,
											  const DeformBindings &bindings)
{
	if (n == 0 || program_.ntargets == 0)
		return;

	if (!jit_path_logged_ && pg_yaap::GetExecRuntimeConfig().trace_hooks)
	{
		jit_path_logged_ = true;
		elog(DEBUG2,
			 "pg_yaap: deformer batch dispatch targets=%d last_att=%d path=%s",
			 program_.ntargets,
			 program_.last_att_index,
			 jit_batch_func_ != nullptr ? "jit-batch"
			                            : (jit_func_ != nullptr ? "jit-row" : "interpreter"));
	}

	if (jit_batch_func_ != nullptr)
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			jit_batch_func_(tuphdrs,
							n,
							const_cast<void **>(bindings.columns_data),
							const_cast<void **>(reinterpret_cast<void * const *>(bindings.columns_validity)),
							base_row_idx,
							bindings.owner_chunk);
		});
		return;
	}

	if (jit_func_ != nullptr)
	{
		void **data_ptrs = const_cast<void **>(bindings.columns_data);
		void **validity_ptrs = const_cast<void **>(reinterpret_cast<void * const *>(bindings.columns_validity));
		yaap::postgres::InvokePgKernelCall([&]() {
			for (uint32 i = 0; i < n; ++i)
				jit_func_(tuphdrs[i], data_ptrs, validity_ptrs, base_row_idx + i, bindings.owner_chunk);
		});
		return;
	}

	for (uint32 i = 0; i < n; ++i)
		deform_tuple_header(tuphdrs[i], base_row_idx + i, bindings);
}

void
DataChunkDeformer::deform_tuple_headers_indexed(const HeapTupleHeader *tuphdrs,
												const uint16_t *out_rows,
												uint32 n,
												const DeformBindings &bindings)
{
	if (program_.ntargets == 0 || tuphdrs == nullptr || out_rows == nullptr ||
		n == 0 || desc_ == nullptr)
		return;

	if (jit_func_ != nullptr)
	{
		void **data_ptrs = const_cast<void **>(bindings.columns_data);
		void **validity_ptrs = const_cast<void **>(reinterpret_cast<void * const *>(bindings.columns_validity));
		yaap::postgres::InvokePgKernelCall([&]() {
			for (uint32 i = 0; i < n; ++i)
				jit_func_(tuphdrs[i], data_ptrs, validity_ptrs, out_rows[i], bindings.owner_chunk);
		});
		return;
	}

	for (uint32 i = 0; i < n; ++i)
		deform_tuple_header(tuphdrs[i], out_rows[i], bindings);
}

void
DataChunkDeformer::deform_index_tuple(const IndexTupleData *itup,
									  uint32 row_idx,
									  const DeformBindings &bindings)
{
	if (program_.ntargets == 0 || itup == nullptr || desc_ == nullptr)
		return;

	const bool hasnulls = IndexTupleHasNulls(itup);
	const int natts = desc_->natts;
	const int walk_to = program_.last_att_index;
	const char *tp = reinterpret_cast<const char *>(itup) + IndexInfoFindDataOffset(itup->t_info);

	if (all_targets_fixed_off_ && !hasnulls && walk_to < natts)
	{
		for (int i = 0; i < program_.ntargets; ++i)
		{
			const DeformTarget &t = program_.targets[i];
			DecodeDeformTarget(desc_, t, t.att_index, tp + target_cacheoff_[i], row_idx,
							   target_num_prec_[i], target_num_scale_[i], bindings);
		}
		return;
	}

	const uint8 *bp = hasnulls
		? reinterpret_cast<const uint8 *>(reinterpret_cast<const char *>(itup) + sizeof(IndexTupleData))
		: nullptr;
	uint32 off = 0;
	int next_target = 0;

	for (int attnum = 0; attnum <= walk_to && attnum < natts; ++attnum)
	{
		PgYaapTupleAttr *att = pg_yaap_tupdesc_attr(desc_, attnum);
		const bool isnull = hasnulls && att_isnull(attnum, bp);

		if (isnull)
		{
			while (next_target < program_.ntargets &&
				   program_.targets[next_target].att_index == attnum)
			{
				const DeformTarget &t = program_.targets[next_target];
				bindings.columns_validity[t.dst_col]->set_null(static_cast<uint16_t>(row_idx));
				++next_target;
			}
			continue;
		}

		if (att->attlen == -1)
			off = pg_yaap_att_align_pointer(off, att, -1, tp + off);
		else if (att->attlen != 0)
			off = pg_yaap_att_align_nominal(off, att);

		const char *attptr = tp + off;

		while (next_target < program_.ntargets &&
			   program_.targets[next_target].att_index == attnum)
		{
			const DeformTarget &t = program_.targets[next_target];
			DecodeDeformTarget(desc_, t, attnum, attptr, row_idx,
							   target_num_prec_[next_target], target_num_scale_[next_target],
							   bindings);
			++next_target;
		}

		if (att->attlen > 0)
			off += att->attlen;
		else if (att->attlen == -1)
			off += VARSIZE_ANY(tp + off);
		else
			off += strlen(tp + off) + 1;
	}
}

void
DataChunkDeformer::deform_index_tuples_batch(const IndexTupleData *const *itups,
											 uint32 n,
											 uint32 base_row_idx,
											 const DeformBindings &bindings)
{
	if (n == 0 || program_.ntargets == 0 || itups == nullptr)
		return;
	for (uint32 i = 0; i < n; ++i)
		deform_index_tuple(itups[i], base_row_idx + i, bindings);
}

}
