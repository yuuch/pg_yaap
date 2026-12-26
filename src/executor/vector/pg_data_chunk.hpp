#pragma once

/*
 * executor/vector/pg_data_chunk.hpp
 *
 * PostgreSQL edge tuple-deform and allocator umbrella over vector/pipeline_chunk.hpp.
 * Restricted strictly to edge deform/scan/sink modules; non-edge executor
 * modules must include "vector/pipeline_chunk.hpp" instead.
 */

#include "vector/pipeline_chunk.hpp"
#include "postgres/compat/pg_chunk_allocator.hpp"
#include "postgres/types/pg_edge_codec.hpp"

namespace pg_yaap {

using ::yaap::postgres::PgChunkAllocatorOps;
using ::yaap::postgres::RegisterPgChunkAllocator;

} // namespace pg_yaap

#include "vector/data_chunk_deform.hpp"
