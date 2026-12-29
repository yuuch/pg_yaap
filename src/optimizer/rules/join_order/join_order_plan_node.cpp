#include "optimizer/rules/join_order/join_order_plan_node.hpp"

namespace yaap {

JoinOrderDPJoinNode::JoinOrderDPJoinNode(JoinOrderRelationSet &set)
	: set(set),
	  info(nullptr),
	  is_leaf(true),
	  left_set(set),
	  right_set(set)
{
}

JoinOrderDPJoinNode::JoinOrderDPJoinNode(JoinOrderRelationSet &set,
										 const JoinOrderNeighborInfo *info,
										 JoinOrderRelationSet &left_set,
										 JoinOrderRelationSet &right_set,
										 double cost,
										 std::vector<const JoinOrderNeighborInfo *> connections_in)
	: set(set),
	  info(info),
	  connections(std::move(connections_in)),
	  is_leaf(false),
	  left_set(left_set),
	  right_set(right_set),
	  cost(cost)
{
	if (connections.empty() && info != nullptr) {
		connections.push_back(info);
	}
}

}  // namespace yaap
