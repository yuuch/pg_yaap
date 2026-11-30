#ifndef PG_YAAP_LLVMJIT_DEFORM_DATACHUNK_H
#define PG_YAAP_LLVMJIT_DEFORM_DATACHUNK_H

#include "yaap_engine.hpp"

extern "C" {
#include "jit/jit.h"
}

namespace pg_yaap {

#ifdef USE_LLVM
bool pg_yaap_try_compile_jit_deform_to_datachunk(TupleDesc desc,
											 const DeformProgram *program,
											 JitDeformFunc *out_func,
											 JitContext **out_context,
											 const char **failure_reason,
											 JitDeformBatchFunc *out_batch_func = nullptr);

void pg_yaap_register_llvm_jit_context(JitContext *context);
void pg_yaap_release_llvm_jit_context(JitContext *context);
#else
inline void pg_yaap_register_llvm_jit_context(JitContext *) {}
inline void pg_yaap_release_llvm_jit_context(JitContext *) {}
#endif

} /* namespace pg_yaap */

#endif
