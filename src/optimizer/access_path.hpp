#pragma once

#include "expression/expression.hpp"
#include "optimizer/logical_operator.hpp"
#include "types/external_type.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace yaap {

enum class TableAccessMethod : uint8_t {
	SEQ_SCAN        = 0,
	BITMAP_HEAP_SCAN = 1,
	INDEX_SCAN      = 2,
	INDEX_ONLY_SCAN = 3,
};

enum class IndexScanDirection : uint8_t {
	FORWARD  = 0,
	BACKWARD = 1,
};

enum class IndexKeyBoundKind : uint8_t {
	SCALAR_CMP  = 0, /* col <op> scalar_arg */
	IN_LIST     = 1, /* col = ANY(ARRAY[arg_0, arg_1, ...]) */
	IS_NULL     = 2, /* col IS NULL */
	IS_NOT_NULL = 3, /* col IS NOT NULL */
};

struct IndexScanKeyBound {
	IndexKeyBoundKind kind = IndexKeyBoundKind::SCALAR_CMP;
	uint16_t          index_attno = 0;   /* 1-based attribute number in index */
	uint16_t          table_col_idx = 0; /* 0-based table column index */
	int16_t           strategy_num = 0;  /* host index access-method strategy number */
	uint32_t          subtype_tag = 0;   /* host strategy subtype OID (0 if default) */
	uint32_t          collation_tag = 0; /* host collation OID */
	uint32_t          op_func_id = 0;    /* host operator procedure OID */
	uint32_t          rhs_type_tag = 0;  /* host scalar RHS type OID (or element type OID for IN_LIST) */
	int32_t           rhs_typmod = -1;
	int16_t           rhs_typlen = 0;    /* host scalar/element typlen resolved at catalog boundary */
	bool              rhs_typbyval = false;
	char              rhs_typalign = 'i';
	uint32_t          array_type_tag = 0; /* host 1D array type OID when kind == IN_LIST */
	/* Non-owning pointers into PhysicalTableScan::expression_storage (Const / Param / SqlValue). */
	std::vector<const Expression *> args;
};

enum class BitmapNodeKind : uint8_t {
	INDEX_LEAF = 0,
	BITMAP_AND = 1,
	BITMAP_OR  = 2,
};

struct BitmapAccessNode {
	BitmapNodeKind                 kind = BitmapNodeKind::INDEX_LEAF;
	uint32_t                       index_id = 0;
	std::string                    index_name;
	/* Aligned 1:1 with PhysicalTableScan::partitions when is_partitioned == true. */
	std::vector<uint32_t>          partition_index_ids;
	std::vector<IndexScanKeyBound> keys;
	/* Child node indices in TableAccessPath::bitmap_nodes for BITMAP_AND / BITMAP_OR. */
	std::vector<uint32_t>          children;
};

struct IndexOrderRequirement {
	struct OrderKey {
		ProjectionIndex table_col{0};
		bool            ascending = true;
		bool            nulls_first = false;
		uint32_t        collation_tag = 0;
	};

	std::vector<OrderKey> keys;
	bool                  has_limit = false;
	/* 0 when limit is a runtime parameter ($n) or unbounded ORDER BY. */
	uint64_t              limit_rows = 0;
};

struct TableAccessPathRequest {
	uint32_t                               relid = 0;
	TableIndex                             table_index{0};
	bool                                   is_partitioned = false;
	const std::vector<PartitionLeafSpec>  *partitions = nullptr;
	const std::vector<ColumnTypeInfo>     *column_types = nullptr;
	const std::vector<ProjectionIndex>    *projected_columns = nullptr;
	const std::vector<Expression *>       *filters = nullptr;
	size_t                                 estimated_output_rows = 0;
	const IndexOrderRequirement           *order_req = nullptr;
	const core::TypeRegistry              *type_registry = nullptr;
};

struct TableAccessPath {
	TableAccessMethod              method = TableAccessMethod::SEQ_SCAN;
	IndexScanDirection             direction = IndexScanDirection::FORWARD;
	bool                           preserves_order = false;

	/* Populated for INDEX_SCAN and INDEX_ONLY_SCAN. */
	uint32_t                       index_id = 0;
	std::string                    index_name;
	std::vector<uint32_t>          partition_index_ids;
	std::vector<IndexScanKeyBound> index_keys;
	/* For INDEX_ONLY_SCAN: 0-based table_col_idx -> 1-based index attribute number. */
	std::vector<std::pair<uint16_t, uint16_t>> index_only_col_map;

	/* Populated for BITMAP_HEAP_SCAN. */
	std::vector<BitmapAccessNode>  bitmap_nodes;
	uint32_t                       bitmap_root = 0;

	/* Conjuncts from PhysicalTableScan::filters NOT exact-enforced by index keys.
	 * For BITMAP_HEAP_SCAN: exact pages evaluate residual_filters, while lossy /
	 * recheck pages evaluate all PhysicalTableScan::filters.
	 * For INDEX_SCAN / INDEX_ONLY_SCAN: evaluates residual_filters (or all filters
	 * when the index scan requests a runtime recheck). */
	std::vector<Expression *>      residual_filters;

	uint64_t                       estimated_index_rows = 0;
	uint32_t                       estimated_heap_pages = 0;

	bool IsIndexOrBitmap() const noexcept
	{
		return method != TableAccessMethod::SEQ_SCAN;
	}
};

}  // namespace yaap
