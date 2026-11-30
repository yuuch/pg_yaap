#pragma once

#include <cstdint>

#include "core/data_chunk.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "parallel/pipeline/types.hpp"

namespace pg_yaap {
namespace pipeline {

/* 64-bit Kleene 3-valued boolean register vector over a 2048-row DataChunk:
 *   valid_words bit = 1 -> known TRUE/FALSE; 0 -> SQL NULL (UNKNOWN)
 *   true_words  bit = 1 -> known TRUE (always a subset of valid_words) */
struct alignas(kVectorSimdAlignment) FilterBoolVec {
	static constexpr uint16_t kWords = (PIPELINE_DEFAULT_CHUNK_SIZE + 63u) / 64u;
	uint64_t true_words[kWords];
	uint64_t valid_words[kWords];
};

struct FilterEvalWorkspace {
	FilterBoolVec regs[FILTER_MAX_BOOL_REGS];
};

enum class FilterInputSlotMode : uint8_t {
	/* `chunk` is the raw operator input chunk: slot = attno > 0 ? attno - 1 : dst_col */
	DIRECT_OPERATOR_CHUNK = 0,
	/* `chunk` is a scratch deform chunk: slot = input_idx (0..n_inputs-1) */
	SCRATCH_INPUT_INDEX = 1,
};

uint16_t RequiredFilterBoolRegCount(const FilterExprDesc *exprs, uint16_t n_exprs);

bool MatchSqlPercentLike(const char *lhs, uint32_t lhs_len,
                         const char *pattern, uint32_t pattern_len);

/* Evaluates a conjunctive filter program in column-vectorized bitmask passes
 * over `chunk` (respecting any incoming `chunk.sel` SelectionVector and
 * Constant Vectors) and writes surviving physical row IDs to `out_sel`. */
uint16_t EvalFilterProgramVectorized(const FilterInputDesc *inputs,
                                     uint16_t n_inputs,
                                     FilterInputSlotMode slot_mode,
                                     const FilterExprDesc *exprs,
                                     uint16_t n_exprs,
                                     const FilterStep *steps,
                                     uint16_t n_steps,
                                     const char *string_consts,
                                     const PipelineChunk &chunk,
                                     FilterEvalWorkspace &ws,
                                     uint16_t *out_sel);

/* Single-row evaluation entry point for HashJoin residual pair checks (shares
 * the exact same comparison, scaling, and Kleene 3-valued logic semantics). */
bool EvalJoinFilterProgramAtRow0(const HashJoinFilterInputDesc *inputs,
                                 uint16_t n_inputs,
                                 const FilterExprDesc *exprs,
                                 uint16_t n_exprs,
                                 const FilterStep *steps,
                                 uint16_t n_steps,
                                 const char *string_consts,
                                 const PipelineChunk &filter_chunk);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
