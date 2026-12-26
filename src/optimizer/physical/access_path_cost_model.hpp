#pragma once

#include "optimizer/access_path.hpp"
#include "optimizer/stats_provider.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace yaap {

enum class AccessCompareStrategy : uint8_t {
	INVALID       = 0,
	LESS          = 1,
	LESS_EQUAL    = 2,
	EQUAL         = 3,
	GREATER_EQUAL = 4,
	GREATER       = 5,
};

struct AccessColumnCatalogMeta {
	bool   not_null = false;
	bool   dropped_or_virtual = false;
	double correlation = 0.0;
	bool   has_stats = false;
	double null_fraction = 0.0;
	size_t distinct_count = 0;
};

struct CandidateIndexAttrMeta {
	uint16_t table_col_idx = 0;
	bool     can_return = false;
};

struct CandidateIndexKeyMeta {
	uint16_t table_col_idx = 0;
	uint32_t collation_tag = 0;
	bool     descending = false;
	bool     nulls_first = false;
};

struct CandidateIndexMeta {
	uint32_t                            index_id = 0;
	std::string                         index_name;
	std::vector<uint32_t>               partition_index_ids;
	bool                                is_unique = false;
	bool                                can_order = false;
	bool                                can_backward = false;
	bool                                can_parallel = false;
	bool                                has_tuple_scan = false;
	bool                                has_bitmap_scan = false;
	bool                                supports_array_search = false;
	bool                                supports_null_search = false;
	uint32_t                            index_pages = 1;
	std::vector<CandidateIndexKeyMeta>  keys;
	std::vector<CandidateIndexAttrMeta> all_attrs;
};

struct RelationAccessCatalogSnapshot {
	double                           total_heap_pages = 0.0;
	double                           total_heap_tuples = 0.0;
	double                           all_visible_fraction = 0.0;
	uint32_t                         default_collation_tag = 0;
	std::vector<AccessColumnCatalogMeta> columns;
	std::vector<CandidateIndexMeta>  candidates;
};

struct AccessAtomPredicate {
	enum class Kind : uint8_t {
		NONE = 0,
		SCALAR_CMP,
		IN_LIST,
		IS_NULL,
		IS_NOT_NULL,
	};

	Kind                            kind = Kind::NONE;
	uint16_t                        table_col_idx = 0;
	std::string                     op_name;
	AccessCompareStrategy           strategy = AccessCompareStrategy::INVALID;
	uint32_t                        pred_collation_tag = 0;
	uint32_t                        rhs_type_tag = 0;
	int32_t                         rhs_typmod = -1;
	std::vector<const Expression *> args;
};

/*
 * Host-neutral callback interface used by SelectOptimalTableAccessPath to
 * query operator-family key bindings and histogram/MCV selectivity without
 * coupling the optimizer cost model to host catalog structures.
 */
class AccessCatalogAdapter {
public:
	virtual ~AccessCatalogAdapter() = default;

	virtual uint32_t ResolveScalarOperandTypeTag(const Expression *expr) const noexcept;

	virtual uint32_t ResolveComparisonCollationTag(
		const BoundFunctionExpression &fn,
		const BoundColumnRefExpression &col_ref,
		const Expression &val_expr) const noexcept;

	virtual bool TryBindIndexKey(
		size_t cand_idx,
		size_t key_pos,
		const AccessAtomPredicate &atom,
		IndexScanKeyBound &out_bound) const = 0;

	virtual double EstimateSingleConstSelectivity(
		uint16_t col_idx,
		const BoundConstantExpression *constant,
		const std::string &op_name) const;

	virtual double EstimateCombinedConstSelectivity(
		uint16_t col_idx,
		const std::vector<ColumnFilterConstraint> &constraints) const;
};

/*
 * Pure-C++ physical access-path cost model & Bitmap AND/OR synthesizer.
 * Evaluates unordered Index-Only Scan, Index Scan, single-leaf Bitmap Heap Scan,
 * order-preserving Index Scan / Index-Only Scan (with LIMIT scaling), and
 * multi-index BITMAP_AND + disjunctive BITMAP_OR trees against SeqScan + Sort.
 */
bool SelectOptimalTableAccessPath(
	const TableAccessPathRequest &req,
	const RelationAccessCatalogSnapshot &snapshot,
	const AccessCatalogAdapter &adapter,
	TableAccessPath &out_path);

}  // namespace yaap
