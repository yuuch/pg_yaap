#pragma once

#include "vector/data_chunk.hpp"

extern "C" {
#include "access/tupdesc.h"
}

namespace pg_yaap
{

void DecodeNumeric64ToSlot(const char *attptr,
                           int target_prec,
                           int target_scale,
                           int64_t *dst_i64);

void DecodeNumeric128ToSlot(const char *attptr,
                            int target_scale,
                            NumericWideInt *dst_i128);

/*
 * Special NUMERIC values in a deformed batch.
 *
 * The two decoders above store -Infinity / Infinity / NaN as the codes of
 * their DECIMAL bank and leave a note with the thread.  The scan operator
 * states, for each new output chunk, that the deformer's numeric vectors hold
 * no special value (ResetDeformDecimalSpecial) and takes the note right after
 * every deform call (NoteDeformDecimalSpecial): a taken note marks the numeric
 * vectors of the deformer that ran and the query.
 */
void ResetDeformDecimalSpecial(DataChunk<DEFAULT_CHUNK_SIZE> &chunk,
                               const DeformProgram &first,
                               const DeformProgram &second);
void NoteDeformDecimalSpecial(DataChunk<DEFAULT_CHUNK_SIZE> &chunk, const DeformProgram &program);

class DataChunkDeformer {
public:
	DataChunkDeformer(TupleDesc desc, const DeformProgram *program);
	void set_jit_func(JitDeformFunc f) { jit_func_ = f; }
	void set_jit_batch_func(JitDeformBatchFunc f) { jit_batch_func_ = f; }
	void deform_tuple_header(HeapTupleHeader tuphdr, uint32 row_idx, const DeformBindings &bindings);
	void deform_tuple_headers_batch(const HeapTupleHeader *tuphdrs, uint32 n, uint32 base_row_idx, const DeformBindings &bindings);
private:
	TupleDesc desc_;
	DeformProgram program_;
	int32_t target_cacheoff_[kMaxDeformTargets]{};
	/* Declared precision/scale of each numeric target, resolved once from the
	 * attribute's effective (domain-peeled) typmod in the constructor. */
	int32_t target_num_prec_[kMaxDeformTargets]{};
	int32_t target_num_scale_[kMaxDeformTargets]{};
	bool all_targets_fixed_off_ = false;
	JitDeformFunc jit_func_ = nullptr;
	JitDeformBatchFunc jit_batch_func_ = nullptr;
	bool jit_path_logged_ = false;
};

} // namespace pg_yaap
