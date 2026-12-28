#pragma once

#include "postgres/types/pg_edge_codec.hpp"
#include "postgres/types/pg_numeric_layout.h"
#include "vector/pg_data_chunk.hpp"

extern "C" {
#include "access/htup.h"
#include "access/itup.h"
#include "access/tupdesc.h"
}

#include <cstdint>

namespace pg_yaap
{

struct DeformTarget {
	int att_index;
	uint16_t dst_col;
	yaap::postgres::PgDeformKind decode_kind;
	uint16_t fixed_byte_len = 0;
	uint16_t chunk_slot = UINT16_MAX;
	int32_t typmod_override = -1;
};

struct DeformProgram {
	explicit DeformProgram(MemoryContext mcxt)
		: targets(PgMemoryContextAllocator<DeformTarget>(mcxt))
	{
	}

	int ntargets = 0;
	int last_att_index = -1;
	PgVector<DeformTarget> targets;

	void reset()
	{
		ntargets = 0;
		last_att_index = -1;
		targets.clear();
	}

	void reserve(size_t n) { targets.reserve(n); }

	void add_target(int att, int dst, yaap::postgres::PgDeformKind k,
					uint16_t fixed_len = 0, uint16_t chunk_slot = UINT16_MAX,
					int32_t typmod_override = -1)
	{
		targets.push_back({att, static_cast<uint16_t>(dst), k, fixed_len, chunk_slot, typmod_override});
		ntargets = static_cast<int>(targets.size());
	}

	void finalize()
	{
		for (int i = 1; i < ntargets; i++)
		{
			DeformTarget key = targets[i];
			int j = i - 1;
			while (j >= 0 && targets[j].att_index > key.att_index)
			{
				targets[j + 1] = targets[j];
				j--;
			}
			targets[j + 1] = key;
		}
		last_att_index = (ntargets > 0) ? targets[ntargets - 1].att_index : -1;
	}
};

struct DeformBindings {
	void **columns_data = nullptr;
	ValidityMask<DEFAULT_CHUNK_SIZE> **columns_validity = nullptr;
	int ncolumns = 0;
	DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk = nullptr;
};

typedef void (*JitDeformFunc)(HeapTupleHeader tuphdr,
							  void **col_data_ptrs,
							  void **col_validity_ptrs,
							  uint32 row_idx,
							  DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk);

typedef void (*JitDeformBatchFunc)(const HeapTupleHeader *tuphdrs,
								   uint32 n,
								   void **col_data_ptrs,
								   void **col_validity_ptrs,
								   uint32 base_row_idx,
								   DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk);

void DecodeNumeric64ToSlot(const char *attptr,
						   int target_prec,
						   int target_scale,
						   int64_t *dst_i64,
						   DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk = nullptr,
						   uint16_t chunk_slot = UINT16_MAX);

void DecodeNumeric128ToSlot(const char *attptr,
							int target_scale,
							NumericWideInt *dst_i128,
							DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk = nullptr,
							uint16_t chunk_slot = UINT16_MAX);

/*
 * Special NUMERIC values in a deformed batch.
 *
 * The two decoders above store -Infinity / Infinity / NaN as the codes of
 * their DECIMAL bank and directly mark the target chunk_slot on owner_chunk
 * (as well as yaap::core::decimal_special::Note()), eliminating any
 * thread-local handoff flag. The scan operator clears the deformer's numeric
 * slot bits on each fresh output chunk via ResetDeformDecimalSpecial.
 */
void ResetDeformDecimalSpecial(DataChunk<DEFAULT_CHUNK_SIZE> &chunk,
							   const DeformProgram &first,
							   const DeformProgram &second);

class DataChunkDeformer : public PgMemoryContextObject {
public:
	explicit DataChunkDeformer(MemoryContext mcxt, TupleDesc desc, const DeformProgram *program);
	void set_jit_func(JitDeformFunc f) { jit_func_ = f; }
	void set_jit_batch_func(JitDeformBatchFunc f) { jit_batch_func_ = f; }
	void deform_tuple_header(HeapTupleHeader tuphdr, uint32 row_idx, const DeformBindings &bindings);
	void deform_tuple_headers_batch(const HeapTupleHeader *tuphdrs, uint32 n, uint32 base_row_idx, const DeformBindings &bindings);
	void deform_tuple_headers_indexed(const HeapTupleHeader *tuphdrs, const uint16_t *out_rows, uint32 n, const DeformBindings &bindings);
	void deform_index_tuple(const IndexTupleData *itup, uint32 row_idx, const DeformBindings &bindings);
	void deform_index_tuples_batch(const IndexTupleData *const *itups, uint32 n, uint32 base_row_idx, const DeformBindings &bindings);
private:
	TupleDesc desc_;
	DeformProgram program_;
	PgVector<int32_t> target_cacheoff_;
	/* Declared precision/scale of each numeric target, resolved once from the
	 * attribute's effective (domain-peeled) typmod in the constructor. */
	PgVector<int32_t> target_num_prec_;
	PgVector<int32_t> target_num_scale_;
	bool all_targets_fixed_off_ = false;
	JitDeformFunc jit_func_ = nullptr;
	JitDeformBatchFunc jit_batch_func_ = nullptr;
	bool jit_path_logged_ = false;
};

} // namespace pg_yaap
