#pragma once

#include "expression/expression.hpp"

#include <cstddef>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

class LogicalOperator;

using BindingKey = std::pair<size_t, size_t>;

struct ColumnBindingKey {
	size_t table_index = 0;
	size_t column_index = 0;

	bool operator<(const ColumnBindingKey &other) const noexcept
	{
		if (table_index != other.table_index)
			return table_index < other.table_index;
		return column_index < other.column_index;
	}

	bool operator==(const ColumnBindingKey &other) const noexcept
	{
		return table_index == other.table_index && column_index == other.column_index;
	}

	bool operator!=(const ColumnBindingKey &other) const noexcept
	{
		return !(*this == other);
	}
};

inline BindingKey
ToBindingKey(const ColumnBinding &binding) noexcept
{
	return {binding.table_index.index, binding.column_index.index};
}

inline ColumnBindingKey
MakeColumnBindingKey(ColumnBinding binding) noexcept
{
	return ColumnBindingKey{binding.table_index.index, binding.column_index.index};
}

ColumnBindingKey FindEquivRep(const std::map<ColumnBindingKey, ColumnBindingKey> &parent,
							  ColumnBindingKey key);
bool UnionEquiv(std::map<ColumnBindingKey, ColumnBindingKey> &parent,
				ColumnBindingKey a,
				ColumnBindingKey b);

void CollectExpressionBindings(const Expression *expression, std::set<BindingKey> &out);
void CollectExpressionColumnRefs(const Expression *expression, std::vector<ColumnBinding> &out);
void CollectUniqueExpressionColumnRefs(const Expression *expression, std::vector<ColumnBinding> &out);
void CollectReferencedTables(const Expression *expression, std::set<size_t> &table_indexes);
void CountLetBindingReferences(const Expression *expression,
							   size_t let_table_index,
							   std::vector<size_t> &counts) noexcept;

void CollectSubtreeBindings(const LogicalOperator *op, std::set<BindingKey> &out);
void CollectUniqueSubtreeColumnRefs(
	const LogicalOperator *op,
	const std::set<size_t> &allowed_tables,
	std::vector<ColumnBinding> &out);
void CollectReferencedBindingsOutside(const LogicalOperator *op,
									  const std::set<const LogicalOperator *> &skip_nodes,
									  std::set<BindingKey> &out);

bool SubtreeReferencesAnyTable(const LogicalOperator *op, const std::set<size_t> &tables);
bool SubtreeReferencesBinding(const LogicalOperator *op, const ColumnBinding &target);

bool IsSubset(const std::set<size_t> &candidate, const std::set<size_t> &container);

const LogicalOperator *UnwrapPositionalOutputProducer(const LogicalOperator *op) noexcept;
void CollectOperatorAncestorTables(const LogicalOperator &op, std::set<size_t> &ancestor_tables);
std::set<size_t> CollectRootPositionalAncestorTables(const LogicalOperator *root);
void CollectDefinedTablesInSubtree(const LogicalOperator *op, std::set<size_t> &table_indexes);

}  // namespace yaap
