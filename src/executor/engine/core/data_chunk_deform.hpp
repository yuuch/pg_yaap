#pragma once

#include "core/data_chunk.hpp"

namespace pg_yaap
{

void DecodeNumericToChunkSlot(const char *attptr,
                              int target_prec,
                              int target_scale,
                              int64_t *dst_i64,
                              uint32_t row_idx,
                              uint8_t chunk_slot,
                              DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk);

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
	bool all_targets_fixed_off_ = false;
	JitDeformFunc jit_func_ = nullptr;
	JitDeformBatchFunc jit_batch_func_ = nullptr;
	bool jit_path_logged_ = false;
};

} // namespace pg_yaap
