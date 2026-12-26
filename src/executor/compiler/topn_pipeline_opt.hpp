#pragma once

/*
 * compiler/topn_pipeline_opt.hpp
 *
 * Pipeline-channel dynamic TopN bound pushdown attached during PhysicalTopN
 * lowering onto producer SEQ_SCAN and HASH_AGGREGATE stages.
 */

#include <cstdint>
#include <vector>

#include "compiler/pipeline_compiler_internal.hpp"

namespace pg_yaap::compiler_detail {

void TryAttachSamePipelineTopNFilter(const yaap::PhysicalTopN &topn,
                                     const CompiledStream &child,
                                     const std::vector<SortKeyDesc> &sort_keys,
                                     const TupleDataLayoutSpec &payload_layout,
                                     uint32_t producer_pid,
                                     LoweringContext &lctx);

void TryAttachHashAggTopNPrefixPruning(const yaap::PhysicalTopN &topn,
                                       const CompiledStream &child,
                                       const std::vector<SortKeyDesc> &sort_keys,
                                       uint32_t keep_rows,
                                       uint32_t producer_pid,
                                       LoweringContext &lctx);

}  // namespace pg_yaap::compiler_detail
