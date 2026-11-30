#pragma once

#include "core/data_chunk.hpp"

namespace pg_yaap
{

class DataChunkDeformer {
public:
	DataChunkDeformer(TupleDesc desc, const DeformProgram *program) : desc_(desc), program_(*program) {}
	void set_jit_func(JitDeformFunc f) { jit_func_ = f; }
	void deform_tuple_header(HeapTupleHeader tuphdr, uint32 row_idx, const DeformBindings &bindings);
private:
	TupleDesc desc_;
	DeformProgram program_;
	JitDeformFunc jit_func_ = nullptr;
	bool jit_path_logged_ = false;
};

} // namespace pg_yaap
