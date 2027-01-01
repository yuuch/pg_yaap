#pragma once

#include "common/exec_host_runtime.hpp"

/*
 * operators/sort_window/window_peer_index.hpp
 *
 * ORDER BY peer-group index over a sorted window partition run (used by
 * PERCENT_RANK, CUME_DIST, GROUPS frame mode, and EXCLUDE GROUP / TIES).
 */

#include <cstddef>
#include <cstdint>

#include "operators/sort_window/exec_window.hpp"

namespace pg_yaap::pipeline::window_detail {

struct WindowPeerGroup {
	size_t start;
	size_t end;
};

struct WindowRunPeerInfo {
	explicit WindowRunPeerInfo(YaapMemoryContext mcxt)
		: groups(PgMemoryContextAllocator<WindowPeerGroup>(mcxt)),
		  row_to_group(PgMemoryContextAllocator<uint32_t>(mcxt))
	{
	}

	PgVector<WindowPeerGroup> groups;
	PgVector<uint32_t>        row_to_group;
};

void BuildRunPeerInfo(const TupleDataLayout *layout,
                      const SortKeyDesc *order_keys,
                      uint16_t n_order_keys,
                      const PgVector<WindowRowPtr> &rows,
                      size_t run_start,
                      size_t run_end,
                      WindowRunPeerInfo &out);

}  // namespace pg_yaap::pipeline::window_detail
