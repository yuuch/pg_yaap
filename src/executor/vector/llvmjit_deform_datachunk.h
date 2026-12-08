#ifndef PG_YAAP_LLVMJIT_DEFORM_DATACHUNK_H
#define PG_YAAP_LLVMJIT_DEFORM_DATACHUNK_H

extern "C" {
#include "postgres.h"
#include "access/tupdesc.h"
}

#include "common/memory.hpp"
#include "vector/pg_data_chunk.hpp"
#include "vector/data_chunk_deform.hpp"
#include "vector/yaap_jit_provider.h"

namespace pg_yaap {

bool pg_yaap_try_compile_jit_deform_to_datachunk(TupleDesc desc,
											 const DeformProgram *program,
											 JitDeformFunc *out_func,
											 void **out_context,
											 const char **failure_reason,
											 JitDeformBatchFunc *out_batch_func = nullptr,
											 uint64_t *out_compile_ns = nullptr,
											 bool *out_cache_hit = nullptr);

void pg_yaap_release_llvm_jit_context(void *context);

} /* namespace pg_yaap */

extern "C" {
void pg_yaap_proc_exit_release_jit_contexts(int code, Datum arg);
bool pg_yaap_jit_deform_is_available(const char **failure_reason,
									 const char **backend_name);
void pg_yaap_jit_invalidate_cache(void);
}

#endif
