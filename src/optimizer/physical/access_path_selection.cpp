#include "optimizer/physical/access_path_selection.hpp"

#include "optimizer/physical/physical_plan_utils.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace yaap {

namespace {

inline bool
BindingEquals(const ColumnBinding &left, const ColumnBinding &right) noexcept
{
	return PhysicalBindingEquals(left, right);
}

void
FlattenTableScanConjuncts(PhysicalTableScan &scan)
{
	if (scan.filters.empty()) {
		return;
	}
	std::vector<Expression *> flat;
	flat.reserve(scan.filters.size());
	auto flatten = [&](auto &self, Expression *expr) -> void {
		if (expr == nullptr) {
			return;
		}
		if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
			auto *conj = static_cast<BoundConjunctionExpression *>(expr);
			if (conj->conjunction_kind == ConjunctionKind::AND) {
				for (auto &ch : conj->children) {
					self(self, ch.get());
				}
				return;
			}
		}
		flat.push_back(expr);
	};
	for (Expression *f : scan.filters) {
		flatten(flatten, f);
	}
	scan.filters = std::move(flat);
}

bool
TryExtractScanOrderRequirement(
	const PhysicalOrderBy &ord,
	const PhysicalLimit *parent_limit,
	PhysicalTableScan *&out_scan,
	IndexOrderRequirement &out_req,
	bool &out_has_intervening_filter)
{
	out_scan = nullptr;
	out_req = IndexOrderRequirement{};
	out_has_intervening_filter = false;
	if (ord.orders.empty() || ord.children.size() != 1 || ord.children[0] == nullptr) {
		return false;
	}

	std::vector<const PhysicalOperator *> chain;
	PhysicalOperator *cur = ord.children[0].get();
	while (cur != nullptr &&
		   (cur->type == PhysicalOperatorType::PROJECTION ||
			cur->type == PhysicalOperatorType::FILTER) &&
		   cur->children.size() == 1 &&
		   cur->children[0] != nullptr) {
		if (cur->type == PhysicalOperatorType::FILTER) {
			out_has_intervening_filter = true;
		}
		chain.push_back(cur);
		cur = cur->children[0].get();
	}
	if (cur == nullptr || cur->type != PhysicalOperatorType::TABLE_SCAN) {
		return false;
	}
	auto *scan = static_cast<PhysicalTableScan *>(cur);
	if (scan->tablesample.method != TableSampleMethod::NONE) {
		return false;
	}
	if (scan->is_partitioned && scan->partitions.size() != 1) {
		return false;
	}

	out_req.keys.reserve(ord.orders.size());
	for (size_t i = 0; i < ord.orders.size(); ++i) {
		const Expression *expr = ord.orders[i];
		if (expr == nullptr || expr->type != ExpressionType::BOUND_COLUMN_REF) {
			return false;
		}
		const auto *col_ref = static_cast<const BoundColumnRefExpression *>(expr);
		ColumnBinding binding = col_ref->binding;
		uint32_t coll_tag = col_ref->return_type.collation_tag;

		for (const PhysicalOperator *step : chain) {
			if (step->type != PhysicalOperatorType::PROJECTION) {
				continue;
			}
			const auto *proj = static_cast<const PhysicalProjection *>(step);
			if (binding.table_index != proj->table_index) {
				continue;
			}
			bool mapped = false;
			for (size_t k = 0; k < proj->outputs.size() && k < proj->select_list.size(); ++k) {
				if (BindingEquals(proj->outputs[k].binding, binding)) {
					const Expression *sel = proj->select_list[k];
					if (sel == nullptr || sel->type != ExpressionType::BOUND_COLUMN_REF) {
						return false;
					}
					const auto *inner_ref = static_cast<const BoundColumnRefExpression *>(sel);
					binding = inner_ref->binding;
					if (coll_tag == 0) {
						coll_tag = inner_ref->return_type.collation_tag;
					}
					mapped = true;
					break;
				}
			}
			if (!mapped) {
				return false;
			}
		}

		if (binding.table_index != scan->table_index ||
			binding.column_index.index >= scan->column_types.size()) {
			return false;
		}
		if (coll_tag == 0) {
			coll_tag = scan->column_types[binding.column_index.index].logical_type.collation_tag;
		}
		const bool asc = (i < ord.ascending.size()) ? ord.ascending[i] : true;
		const bool nf = (i < ord.nulls_first.size()) ? ord.nulls_first[i] : !asc;
		out_req.keys.push_back(IndexOrderRequirement::OrderKey{
			binding.column_index,
			asc,
			nf,
			coll_tag});
	}

	if (parent_limit != nullptr && !parent_limit->with_ties &&
		!core::IsNullLimitConstantExpr(parent_limit->limit_count)) {
		out_req.has_limit = true;
		uint64_t cnt = 0;
		uint64_t off = 0;
		if (core::TryParseLimitConstantUInt64(parent_limit->limit_count, cnt)) {
			(void) core::TryParseLimitConstantUInt64(parent_limit->limit_offset, off);
			out_req.limit_rows = (off <= UINT64_MAX - cnt) ? (cnt + off) : UINT64_MAX;
		} else {
			out_req.limit_rows = 0;
		}
	}

	out_scan = scan;
	return true;
}

void
SelectAccessPathForScan(
	PhysicalTableScan &scan,
	const AccessPathProvider &access_path_provider,
	const core::TypeRegistry *type_registry,
	const IndexOrderRequirement *order_req,
	size_t effective_output_rows)
{
	if (scan.relid == 0 || scan.tablesample.method != TableSampleMethod::NONE) {
		return;
	}
	if (scan.is_partitioned && scan.partitions.empty()) {
		return;
	}
	FlattenTableScanConjuncts(scan);

	TableAccessPathRequest req{};
	req.relid = scan.relid;
	req.table_index = scan.table_index;
	req.is_partitioned = scan.is_partitioned;
	req.partitions = &scan.partitions;
	req.column_types = &scan.column_types;
	req.projected_columns = &scan.projected_columns;
	req.filters = &scan.filters;
	req.estimated_output_rows = effective_output_rows;
	req.order_req = order_req;
	req.type_registry = type_registry;

	TableAccessPath chosen;
	if (access_path_provider.SelectTableAccessPath(req, chosen) && chosen.IsIndexOrBitmap()) {
		scan.access_path = std::move(chosen);
	}
}

void
SelectAccessPathsNode(
	std::unique_ptr<PhysicalOperator> &node,
	const AccessPathProvider &access_path_provider,
	const core::TypeRegistry *type_registry,
	const PhysicalLimit *parent_limit,
	bool &elided_order_by,
	bool forbid_order_elision = false)
{
	if (node == nullptr) {
		return;
	}

	if (node->type == PhysicalOperatorType::LIMIT) {
		auto &lim = static_cast<PhysicalLimit &>(*node);
		if (lim.children.size() == 1 && lim.children[0] != nullptr) {
			SelectAccessPathsNode(
				lim.children[0],
				access_path_provider,
				type_registry,
				lim.with_ties ? nullptr : &lim,
				elided_order_by,
				lim.with_ties);
		}
		return;
	}

	if (node->type == PhysicalOperatorType::ORDER_BY) {
		auto &ord = static_cast<PhysicalOrderBy &>(*node);
		if (!forbid_order_elision) {
			PhysicalTableScan *target_scan = nullptr;
			IndexOrderRequirement order_req{};
			bool has_intervening_filter = false;
			if (TryExtractScanOrderRequirement(ord, parent_limit, target_scan, order_req, has_intervening_filter) &&
				target_scan != nullptr) {
				const size_t eff_rows = has_intervening_filter
					? std::min(target_scan->estimated_cardinality, ord.estimated_cardinality)
					: target_scan->estimated_cardinality;
				SelectAccessPathForScan(*target_scan, access_path_provider, type_registry, &order_req, eff_rows);
				if (target_scan->access_path.preserves_order &&
					(target_scan->access_path.method == TableAccessMethod::INDEX_SCAN ||
					 target_scan->access_path.method == TableAccessMethod::INDEX_ONLY_SCAN)) {
					node = std::move(ord.children[0]);
					elided_order_by = true;
				}
				return;
			}
		}
		for (auto &ch : ord.children) {
			SelectAccessPathsNode(ch, access_path_provider, type_registry, nullptr, elided_order_by, false);
		}
		return;
	}

	if (node->type == PhysicalOperatorType::TABLE_SCAN) {
		auto &scan = static_cast<PhysicalTableScan &>(*node);
		if (!scan.access_path.IsIndexOrBitmap()) {
			SelectAccessPathForScan(
				scan, access_path_provider, type_registry, nullptr, scan.estimated_cardinality);
		}
		return;
	}

	for (auto &ch : node->children) {
		SelectAccessPathsNode(ch, access_path_provider, type_registry, nullptr, elided_order_by, false);
	}
}

}  // namespace

bool
SelectPhysicalAccessPaths(
	PhysicalPlan &plan,
	const AccessPathProvider &access_path_provider)
{
	bool elided_order_by = false;
	SelectAccessPathsNode(plan.root, access_path_provider, &plan.type_registry, nullptr, elided_order_by);
	return elided_order_by;
}

}  // namespace yaap
