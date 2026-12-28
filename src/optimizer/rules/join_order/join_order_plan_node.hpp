#pragma once

#include "optimizer/rules/join_order/join_order_query_graph.hpp"
#include "optimizer/rules/join_order/join_order_relation_set.hpp"

#include <cstddef>
#include <cstdint>

namespace yaap {

class JoinOrderDPJoinNode {
public:
	explicit JoinOrderDPJoinNode(JoinOrderRelationSet &set);
	JoinOrderDPJoinNode(JoinOrderRelationSet &set,
						const JoinOrderNeighborInfo *info,
						JoinOrderRelationSet &left_set,
						JoinOrderRelationSet &right_set,
						double cost,
						std::vector<const JoinOrderNeighborInfo *> connections = {});

	JoinOrderRelationSet &set;
	const JoinOrderNeighborInfo *info;
	std::vector<const JoinOrderNeighborInfo *> connections;
	bool is_leaf;
	JoinOrderRelationSet &left_set;
	JoinOrderRelationSet &right_set;
	double cost = 0;
	size_t cardinality = 0;
};

}  // namespace yaap
