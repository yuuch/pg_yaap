#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <set>
#include <string>
#include <vector>

namespace yaap {

struct LogicalOutputColumn {
	ColumnBinding binding;
	std::string name;
	core::LogicalType type = core::LogicalType::Invalid();
};

/*
 * Collects all TableIndexes defined anywhere inside `op`'s subtree
 * (except non-output CTE producer branches).
 */
void CollectOutputTables(const LogicalOperator *op, std::set<size_t> &table_indexes);

/*
 * Collects only the TableIndexes actually exposed to parent operators above `op`
 * (stopping at Projection / Aggregate / SetOp boundaries and excluding SEMI/ANTI/MARK
 * right children).
 */
void CollectExposedOutputTables(const LogicalOperator *op, std::set<size_t> &out);

/*
 * Extracts the ordered list of output columns (binding, name, LogicalType)
 * produced by a single-stream or leaf logical operator.
 * When `respect_projected_columns` is true, LogicalGet / LogicalValues honor
 * their `projected_columns` list and missing names are left empty (used by
 * CaptureLogicalRootSchema).
 */
bool TryCollectLogicalOutputs(const LogicalOperator *op,
							  std::vector<LogicalOutputColumn> &out,
							  bool respect_projected_columns = false);

/*
 * Extracts the positional branch output columns of a UNION / SetOperation branch
 * (respecting `projected_columns` on LogicalGet / LogicalValues).
 */
bool TryExtractBranchOutputs(const LogicalOperator *branch,
							 size_t expected_cols,
							 std::vector<ColumnBinding> &out_bindings,
							 std::vector<std::string> &out_names,
							 std::vector<core::LogicalType> *out_types = nullptr);

/*
 * Finds the maximum TableIndex allocated anywhere in `op`'s logical plan tree.
 */
size_t FindMaxTableIndex(const LogicalOperator *op) noexcept;

/*
 * Resolves a ColumnBinding through a single pass-through LogicalProjection
 * (unwrapping transparent casts).
 */
bool ResolveThroughProjection(const LogicalProjection *proj,
							  const ColumnBinding &binding,
							  ColumnBinding &resolved) noexcept;

}  // namespace yaap
