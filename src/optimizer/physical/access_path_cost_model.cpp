#include "optimizer/physical/access_path_cost_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

uint32_t
AccessCatalogAdapter::ResolveScalarOperandTypeTag(const Expression *expr) const noexcept
{
	if (expr == nullptr) {
		return 0;
	}
	if (expr->type == ExpressionType::BOUND_PARAM) {
		const uint32_t tag = static_cast<const BoundParamExpression *>(expr)->type_tag;
		if (tag != 0) {
			return tag;
		}
	}
	if (expr->type == ExpressionType::BOUND_SQL_VALUE) {
		const uint32_t tag = static_cast<const BoundSqlValueExpression *>(expr)->type_tag;
		if (tag != 0) {
			return tag;
		}
	}
	if (!expr->return_type.IsValid()) {
		return 0;
	}
	return (static_cast<uint32_t>(expr->return_type.id) << 16) |
	       (static_cast<uint32_t>(expr->return_type.ext_handle) & 0xFFFFu);
}

uint32_t
AccessCatalogAdapter::ResolveComparisonCollationTag(
	const BoundFunctionExpression &fn,
	const BoundColumnRefExpression &col_ref,
	const Expression &val_expr) const noexcept
{
	(void) fn;
	if (col_ref.return_type.collation_tag != 0) {
		return col_ref.return_type.collation_tag;
	}
	if (val_expr.return_type.collation_tag != 0) {
		return val_expr.return_type.collation_tag;
	}
	return 0;
}

double
AccessCatalogAdapter::EstimateSingleConstSelectivity(
	uint16_t col_idx,
	const BoundConstantExpression *constant,
	const std::string &op_name) const
{
	(void) col_idx;
	(void) constant;
	(void) op_name;
	return -1.0;
}

double
AccessCatalogAdapter::EstimateCombinedConstSelectivity(
	uint16_t col_idx,
	const std::vector<ColumnFilterConstraint> &constraints) const
{
	(void) col_idx;
	(void) constraints;
	return -1.0;
}

namespace {

bool
IsIndexScalarOperand(const Expression *expr) noexcept
{
	if (expr == nullptr) {
		return false;
	}
	if (expr->type == ExpressionType::BOUND_CONSTANT) {
		return !static_cast<const BoundConstantExpression *>(expr)->IsNull();
	}
	if (expr->type == ExpressionType::BOUND_PARAM) {
		return static_cast<const BoundParamExpression *>(expr)->IsExtern();
	}
	return expr->type == ExpressionType::BOUND_SQL_VALUE;
}

int32_t
ResolveScalarOperandTypmod(const Expression *expr) noexcept
{
	if (expr == nullptr) {
		return -1;
	}
	if (expr->type == ExpressionType::BOUND_PARAM) {
		return static_cast<const BoundParamExpression *>(expr)->typmod;
	}
	if (expr->type == ExpressionType::BOUND_SQL_VALUE) {
		return static_cast<const BoundSqlValueExpression *>(expr)->typmod;
	}
	return -1;
}

/* Only unwrap lossless widening integer casts or identical-type reinterpret casts
 * on the indexed column side; never unwrap fixed-char-to-text or narrowing casts. */
const BoundColumnRefExpression *
ExtractIndexableColumnRef(const Expression *expr, TableIndex table_index) noexcept
{
	while (expr != nullptr) {
		if (expr->type == ExpressionType::BOUND_COLUMN_REF) {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			return (col->binding.table_index == table_index) ? col : nullptr;
		}
		if (expr->type == ExpressionType::BOUND_CAST) {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			if (cast->child == nullptr || cast->try_cast) {
				return nullptr;
			}
			const auto &src = cast->child->return_type;
			const auto &dst = cast->return_type;
			const auto kid = cast->bound_fn.native_kernel_id;
			if (kid == core::NativeKernelId::kCastReinterpret && src.id == dst.id) {
				expr = cast->child.get();
				continue;
			}
			if (kid == core::NativeKernelId::kCastIntToInt &&
				src.IsSignedIntegral() && dst.IsSignedIntegral() &&
				core::PhysicalTypeByteWidth(dst.physical_type) >=
					core::PhysicalTypeByteWidth(src.physical_type)) {
				expr = cast->child.get();
				continue;
			}
			return nullptr;
		}
		if (expr->type == ExpressionType::BOUND_FUNCTION) {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (core::IsBoundCastLikeFunction(fn)) {
				const auto &src = fn->children[0]->return_type;
				const auto &dst = fn->return_type;
				if (src.IsSignedIntegral() && dst.IsSignedIntegral() &&
					core::PhysicalTypeByteWidth(dst.physical_type) >=
						core::PhysicalTypeByteWidth(src.physical_type)) {
					expr = fn->children[0].get();
					continue;
				}
			}
			return nullptr;
		}
		return nullptr;
	}
	return nullptr;
}

std::string
FlipComparisonOp(const std::string &op)
{
	if (op == "=")  return "=";
	if (op == "<")  return ">";
	if (op == "<=") return ">=";
	if (op == ">")  return "<";
	if (op == ">=") return "<=";
	return {};
}

AccessCompareStrategy
OrderedStrategyForOpName(const std::string &op) noexcept
{
	if (op == "<")  return AccessCompareStrategy::LESS;
	if (op == "<=") return AccessCompareStrategy::LESS_EQUAL;
	if (op == "=")  return AccessCompareStrategy::EQUAL;
	if (op == ">=") return AccessCompareStrategy::GREATER_EQUAL;
	if (op == ">")  return AccessCompareStrategy::GREATER;
	return AccessCompareStrategy::INVALID;
}

/* Recognizes strict ordered comparisons against a literal NULL constant (`col = NULL`,
 * `NULL < col`, etc.), which always evaluate to SQL UNKNOWN and can be safely pruned
 * from positive WHERE / OR branches (`col IN (10, 20, NULL)` -> `col IN (10, 20)`). */
bool
IsAlwaysUnknownColCmpNull(
	const Expression *expr,
	TableIndex table_index,
	size_t num_cols) noexcept
{
	if (expr == nullptr || expr->type != ExpressionType::BOUND_FUNCTION) {
		return false;
	}
	const auto &fn = static_cast<const BoundFunctionExpression &>(*expr);
	if (fn.children.size() != 2 || fn.children[0] == nullptr || fn.children[1] == nullptr) {
		return false;
	}
	if (OrderedStrategyForOpName(fn.function_name) == AccessCompareStrategy::INVALID) {
		return false;
	}

	const auto is_null_const = [](const Expression *e) noexcept {
		return e != nullptr &&
			   e->type == ExpressionType::BOUND_CONSTANT &&
			   static_cast<const BoundConstantExpression *>(e)->IsNull();
	};

	const BoundColumnRefExpression *lhs_col =
		ExtractIndexableColumnRef(fn.children[0].get(), table_index);
	if (lhs_col != nullptr && lhs_col->binding.column_index.index < num_cols &&
		is_null_const(fn.children[1].get())) {
		return true;
	}

	const BoundColumnRefExpression *rhs_col =
		ExtractIndexableColumnRef(fn.children[1].get(), table_index);
	if (rhs_col != nullptr && rhs_col->binding.column_index.index < num_cols &&
		is_null_const(fn.children[0].get())) {
		return true;
	}

	return false;
}

AccessAtomPredicate
ParseFilterAtom(
	const Expression *expr,
	TableIndex table_index,
	size_t num_cols,
	const AccessCatalogAdapter &adapter)
{
	AccessAtomPredicate out{};
	if (expr == nullptr) {
		return out;
	}

	if (expr->type == ExpressionType::BOUND_FUNCTION) {
		const auto &fn = static_cast<const BoundFunctionExpression &>(*expr);
		if ((fn.function_name == "is_null" || fn.function_name == "is_not_null") &&
			fn.children.size() == 1 && fn.children[0] != nullptr) {
			/* IS NULL / IS NOT NULL requires direct column reference (no cast). */
			if (fn.children[0]->type == ExpressionType::BOUND_COLUMN_REF) {
				const auto *col = static_cast<const BoundColumnRefExpression *>(fn.children[0].get());
				if (col->binding.table_index == table_index && col->binding.column_index.index < num_cols) {
					out.kind = (fn.function_name == "is_null")
						? AccessAtomPredicate::Kind::IS_NULL
						: AccessAtomPredicate::Kind::IS_NOT_NULL;
					out.table_col_idx = static_cast<uint16_t>(col->binding.column_index.index);
					return out;
				}
			}
			return out;
		}

		if (fn.children.size() == 2 && fn.children[0] != nullptr && fn.children[1] != nullptr) {
			const AccessCompareStrategy raw_strat = OrderedStrategyForOpName(fn.function_name);
			if (raw_strat == AccessCompareStrategy::INVALID) {
				return out;
			}

			const BoundColumnRefExpression *col =
				ExtractIndexableColumnRef(fn.children[0].get(), table_index);
			const Expression *val = fn.children[1].get();
			std::string eff_op = fn.function_name;
			if (col == nullptr || !IsIndexScalarOperand(val)) {
				col = ExtractIndexableColumnRef(fn.children[1].get(), table_index);
				val = fn.children[0].get();
				eff_op = FlipComparisonOp(fn.function_name);
			}
			if (col == nullptr || !IsIndexScalarOperand(val) ||
				col->binding.column_index.index >= num_cols) {
				return out;
			}

			const uint32_t rhs_tag = adapter.ResolveScalarOperandTypeTag(val);
			if (rhs_tag == 0) {
				return out;
			}

			out.kind = AccessAtomPredicate::Kind::SCALAR_CMP;
			out.table_col_idx = static_cast<uint16_t>(col->binding.column_index.index);
			out.op_name = std::move(eff_op);
			out.strategy = OrderedStrategyForOpName(out.op_name);
			out.pred_collation_tag = adapter.ResolveComparisonCollationTag(fn, *col, *val);
			out.rhs_type_tag = rhs_tag;
			out.rhs_typmod = ResolveScalarOperandTypmod(val);
			out.args.push_back(val);
			return out;
		}
		return out;
	}

	/* Recognize `col IN (v1, v2, ...)` / `col = v1 OR col = v2 ...` expanded OR conjunctions,
	 * pruning always-UNKNOWN `col = NULL` branches in positive filter contexts. */
	if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
		const auto &conj = static_cast<const BoundConjunctionExpression &>(*expr);
		if (conj.conjunction_kind == ConjunctionKind::OR &&
			conj.children.size() >= 2 && conj.children.size() <= 4096) {
			bool have_common = false;
			uint16_t common_col = 0;
			uint32_t common_rhs_tag = 0;
			int32_t common_typmod = -1;
			uint32_t common_coll = 0;
			std::vector<const Expression *> elems;
			elems.reserve(conj.children.size());

			for (size_t i = 0; i < conj.children.size(); ++i) {
				if (IsAlwaysUnknownColCmpNull(conj.children[i].get(), table_index, num_cols)) {
					continue;
				}
				AccessAtomPredicate sub = ParseFilterAtom(
					conj.children[i].get(), table_index, num_cols, adapter);
				if (sub.kind != AccessAtomPredicate::Kind::SCALAR_CMP ||
					sub.strategy != AccessCompareStrategy::EQUAL ||
					sub.args.size() != 1) {
					return out;
				}
				if (!have_common) {
					common_col = sub.table_col_idx;
					common_rhs_tag = sub.rhs_type_tag;
					common_typmod = sub.rhs_typmod;
					common_coll = sub.pred_collation_tag;
					have_common = true;
				} else {
					if (sub.table_col_idx != common_col ||
						sub.rhs_type_tag != common_rhs_tag ||
						sub.pred_collation_tag != common_coll) {
						return out;
					}
				}
				elems.push_back(sub.args[0]);
			}

			if (elems.empty()) {
				return out;
			}

			out.kind = (elems.size() == 1)
				? AccessAtomPredicate::Kind::SCALAR_CMP
				: AccessAtomPredicate::Kind::IN_LIST;
			out.table_col_idx = common_col;
			out.op_name = "=";
			out.strategy = AccessCompareStrategy::EQUAL;
			out.pred_collation_tag = common_coll;
			out.rhs_type_tag = common_rhs_tag;
			out.rhs_typmod = common_typmod;
			out.args = std::move(elems);
			return out;
		}
	}

	return out;
}

double
EstimateAtomListSelectivity(
	const AccessCatalogAdapter &adapter,
	const RelationAccessCatalogSnapshot &snapshot,
	uint16_t col_idx,
	const std::vector<const AccessAtomPredicate *> &atoms,
	double heap_tuples)
{
	if (atoms.empty()) {
		return 1.0;
	}

	const AccessColumnCatalogMeta *col_meta =
		(col_idx < snapshot.columns.size()) ? &snapshot.columns[col_idx] : nullptr;
	const bool has_stats = (col_meta != nullptr && col_meta->has_stats);
	const double null_frac = has_stats ? std::clamp(col_meta->null_fraction, 0.0, 1.0) : 0.0;
	const size_t distinct = (has_stats && col_meta->distinct_count > 0)
		? col_meta->distinct_count
		: static_cast<size_t>(std::max(1.0, std::min(heap_tuples, 1000.0)));

	for (const AccessAtomPredicate *a : atoms) {
		if (a->kind == AccessAtomPredicate::Kind::IS_NULL) {
			return std::max(1e-6, null_frac > 0.0 ? null_frac : (1.0 / std::max(10.0, heap_tuples)));
		}
		if (a->kind == AccessAtomPredicate::Kind::IN_LIST) {
			double sum_sel = 0.0;
			for (const Expression *elem : a->args) {
				double one = -1.0;
				if (has_stats && elem != nullptr &&
					elem->type == ExpressionType::BOUND_CONSTANT) {
					one = adapter.EstimateSingleConstSelectivity(
						col_idx,
						static_cast<const BoundConstantExpression *>(elem),
						"=");
				}
				if (one < 0.0) {
					one = (1.0 - null_frac) / static_cast<double>(std::max<size_t>(1, distinct));
				}
				sum_sel += one;
			}
			return std::clamp(sum_sel, 1e-6, 1.0 - null_frac);
		}
	}

	/* Collect constant comparisons for combined selectivity estimation. */
	std::vector<ColumnFilterConstraint> const_constraints;
	bool has_param_eq = false;
	bool has_param_lower = false;
	bool has_param_upper = false;
	bool only_not_null = true;

	for (const AccessAtomPredicate *a : atoms) {
		if (a->kind == AccessAtomPredicate::Kind::IS_NOT_NULL) {
			continue;
		}
		only_not_null = false;
		if (a->kind == AccessAtomPredicate::Kind::SCALAR_CMP && a->args.size() == 1) {
			if (a->args[0]->type == ExpressionType::BOUND_CONSTANT) {
				ColumnFilterConstraint c{};
				c.constant = const_cast<BoundConstantExpression *>(
					static_cast<const BoundConstantExpression *>(a->args[0]));
				c.op_name = a->op_name;
				const_constraints.push_back(c);
			} else {
				if (a->strategy == AccessCompareStrategy::EQUAL) {
					has_param_eq = true;
				} else if (a->strategy == AccessCompareStrategy::GREATER ||
						   a->strategy == AccessCompareStrategy::GREATER_EQUAL) {
					has_param_lower = true;
				} else if (a->strategy == AccessCompareStrategy::LESS ||
						   a->strategy == AccessCompareStrategy::LESS_EQUAL) {
					has_param_upper = true;
				}
			}
		}
	}

	if (only_not_null) {
		return std::clamp(1.0 - null_frac, 1e-6, 1.0);
	}

	double sel = 1.0;
	if (!const_constraints.empty()) {
		double csel = -1.0;
		if (has_stats) {
			csel = (const_constraints.size() == 1)
				? adapter.EstimateSingleConstSelectivity(
					  col_idx, const_constraints[0].constant, const_constraints[0].op_name)
				: adapter.EstimateCombinedConstSelectivity(col_idx, const_constraints);
		}
		if (csel < 0.0) {
			bool eq = false, lo = false, hi = false;
			for (const auto &cc : const_constraints) {
				if (cc.op_name == "=") eq = true;
				else if (cc.op_name == ">" || cc.op_name == ">=") lo = true;
				else if (cc.op_name == "<" || cc.op_name == "<=") hi = true;
			}
			if (eq) {
				csel = (1.0 - null_frac) / static_cast<double>(std::max<size_t>(1, distinct));
			} else if (lo && hi) {
				csel = 0.01;
			} else {
				csel = 0.25;
			}
		}
		sel = std::min(sel, std::clamp(csel, 1e-7, 1.0));
	}

	if (has_param_eq) {
		const double peq = (1.0 - null_frac) / static_cast<double>(std::max<size_t>(1, distinct));
		sel = std::min(sel, std::clamp(peq, 1e-7, 1.0));
	} else if (has_param_lower && has_param_upper) {
		sel = std::min(sel, 0.005 * std::max(0.01, 1.0 - null_frac));
	} else if (has_param_lower || has_param_upper) {
		sel = std::min(sel, 0.3333 * std::max(0.01, 1.0 - null_frac));
	}

	return std::clamp(sel, 0.0, 1.0);
}

struct MatchedIndexPlan {
	size_t                         cand_idx = 0;
	std::vector<IndexScanKeyBound> keys;
	std::set<size_t>               covered_conjuncts;
	std::vector<bool>              key_has_single_eq;
	double                         tuple_selectivity = 1.0;
	double                         index_range_selectivity = 1.0;
	double                         lead_correlation = 0.0;
};

bool
MatchConjunctsToIndex(
	const AccessCatalogAdapter &adapter,
	const RelationAccessCatalogSnapshot &snapshot,
	double heap_tuples,
	const CandidateIndexMeta &cand,
	size_t cand_idx,
	const std::vector<AccessAtomPredicate> &atoms,
	bool allow_empty_keys,
	MatchedIndexPlan &out_match)
{
	out_match = MatchedIndexPlan{};
	out_match.cand_idx = cand_idx;
	out_match.key_has_single_eq.assign(cand.keys.size(), false);
	if (!cand.keys.empty() && cand.keys[0].table_col_idx < snapshot.columns.size()) {
		out_match.lead_correlation = snapshot.columns[cand.keys[0].table_col_idx].correlation;
	}

	bool prefix_continues = true;
	bool prefix_all_single_eq = true;
	size_t single_eq_count = 0;
	double tuple_sel = 1.0;
	double range_sel = 1.0;

	for (size_t k = 0; k < cand.keys.size(); ++k) {
		const uint16_t target_col = cand.keys[k].table_col_idx;
		std::vector<size_t> eq_indices;
		std::vector<size_t> in_indices;
		std::vector<size_t> range_indices;
		std::vector<size_t> null_indices;
		std::vector<size_t> not_null_indices;

		for (size_t f = 0; f < atoms.size(); ++f) {
			if (atoms[f].kind == AccessAtomPredicate::Kind::NONE ||
				atoms[f].table_col_idx != target_col) {
				continue;
			}
			IndexScanKeyBound probe{};
			if (!adapter.TryBindIndexKey(cand_idx, k, atoms[f], probe)) {
				continue;
			}

			switch (atoms[f].kind) {
				case AccessAtomPredicate::Kind::SCALAR_CMP:
					if (atoms[f].strategy == AccessCompareStrategy::EQUAL) {
						eq_indices.push_back(f);
					} else {
						range_indices.push_back(f);
					}
					break;
				case AccessAtomPredicate::Kind::IN_LIST:
					in_indices.push_back(f);
					break;
				case AccessAtomPredicate::Kind::IS_NULL:
					null_indices.push_back(f);
					break;
				case AccessAtomPredicate::Kind::IS_NOT_NULL:
					not_null_indices.push_back(f);
					break;
				case AccessAtomPredicate::Kind::NONE:
					break;
			}
		}

		const bool any_for_k = !eq_indices.empty() || !in_indices.empty() ||
							   !range_indices.empty() || !null_indices.empty() ||
							   !not_null_indices.empty();
		if (!any_for_k) {
			if (k == 0 && !allow_empty_keys) {
				return false;
			}
			/* Gap in prefix: stop B-tree key attachment so we never scan a full
			 * leading key space just to filter trailing columns inside the index AM. */
			break;
		}

		std::vector<size_t> chosen_for_k;
		bool k_is_eq_or_in = false;
		if (!eq_indices.empty()) {
			chosen_for_k = eq_indices;
			chosen_for_k.insert(chosen_for_k.end(), range_indices.begin(), range_indices.end());
			out_match.key_has_single_eq[k] = true;
			k_is_eq_or_in = true;
			if (prefix_all_single_eq) {
				++single_eq_count;
			}
		} else if (!in_indices.empty()) {
			chosen_for_k.push_back(in_indices.front());
			chosen_for_k.insert(chosen_for_k.end(), range_indices.begin(), range_indices.end());
			k_is_eq_or_in = true;
			prefix_all_single_eq = false;
		} else if (!null_indices.empty()) {
			chosen_for_k.push_back(null_indices.front());
			out_match.key_has_single_eq[k] = true;
			k_is_eq_or_in = true;
			prefix_all_single_eq = false;
		} else if (!range_indices.empty()) {
			chosen_for_k = range_indices;
			prefix_all_single_eq = false;
		} else {
			/* Only attach IS NOT NULL when accompanied by a selective prefix
			 * or when null_fraction is high enough to be selective. */
			if (k == 0 && !allow_empty_keys) {
				const double nf = (target_col < snapshot.columns.size() && snapshot.columns[target_col].has_stats)
					? snapshot.columns[target_col].null_fraction
					: 0.0;
				if (nf < 0.7) {
					return false;
				}
			}
			chosen_for_k.push_back(not_null_indices.front());
			prefix_all_single_eq = false;
		}

		std::vector<const AccessAtomPredicate *> chosen_atoms;
		chosen_atoms.reserve(chosen_for_k.size());
		for (size_t f : chosen_for_k) {
			IndexScanKeyBound bound{};
			if (adapter.TryBindIndexKey(cand_idx, k, atoms[f], bound)) {
				out_match.keys.push_back(std::move(bound));
				out_match.covered_conjuncts.insert(f);
				chosen_atoms.push_back(&atoms[f]);
			}
		}

		const double col_sel = EstimateAtomListSelectivity(
			adapter, snapshot, target_col, chosen_atoms, heap_tuples);
		const double damped = (k == 0) ? col_sel : std::pow(std::clamp(col_sel, 1e-7, 1.0), 0.8);
		tuple_sel *= damped;
		if (prefix_continues) {
			range_sel *= damped;
		} else {
			range_sel *= std::max(0.25, damped);
		}

		if (!k_is_eq_or_in) {
			prefix_continues = false;
		}
	}

	if (out_match.keys.empty() && !allow_empty_keys) {
		return false;
	}

	if (cand.is_unique && single_eq_count == cand.keys.size() && heap_tuples > 0.0) {
		tuple_sel = std::min(tuple_sel, 1.0 / heap_tuples);
		range_sel = std::min(range_sel, 1.0 / heap_tuples);
	}

	out_match.tuple_selectivity = std::clamp(tuple_sel, 0.0, 1.0);
	out_match.index_range_selectivity = std::clamp(range_sel, 0.0, 1.0);
	return true;
}

double
EstimateHeapPagesTouched(double heap_pages, double est_rows, double correlation) noexcept
{
	if (heap_pages <= 0.0 || est_rows <= 0.0) {
		return 0.0;
	}
	const double random_pages = heap_pages * (1.0 - std::exp(-est_rows / heap_pages));
	const double clustered_pages = std::clamp(
		std::max(1.0, (est_rows / std::max(est_rows, heap_pages)) * heap_pages),
		1.0,
		random_pages);
	const double c2 = std::clamp(correlation * correlation, 0.0, 1.0);
	return std::clamp(c2 * clustered_pages + (1.0 - c2) * random_pages, 1.0, heap_pages);
}

double
EstimateClusteredPagesWithSel(
	double heap_pages,
	double heap_tuples,
	double est_rows,
	double correlation) noexcept
{
	if (heap_pages <= 0.0 || est_rows <= 0.0) {
		return 0.0;
	}
	const double random_pages = heap_pages * (1.0 - std::exp(-est_rows / heap_pages));
	const double sel = (heap_tuples > 0.0) ? std::clamp(est_rows / heap_tuples, 0.0, 1.0) : 1.0;
	const double clustered_pages = std::clamp(std::max(1.0, sel * heap_pages), 1.0, random_pages);
	const double c2 = std::clamp(correlation * correlation, 0.0, 1.0);
	return std::clamp(c2 * clustered_pages + (1.0 - c2) * random_pages, 1.0, heap_pages);
}

void
CollectReferencedTableCols(
	const Expression *expr,
	TableIndex table_index,
	std::set<uint16_t> &out_cols)
{
	if (expr == nullptr) {
		return;
	}
	switch (expr->type) {
		case ExpressionType::BOUND_COLUMN_REF:
		{
			const auto &c = static_cast<const BoundColumnRefExpression &>(*expr);
			if (c.binding.table_index == table_index) {
				out_cols.insert(static_cast<uint16_t>(c.binding.column_index.index));
			}
			return;
		}
		case ExpressionType::BOUND_FUNCTION:
			for (const auto &ch : static_cast<const BoundFunctionExpression &>(*expr).children) {
				CollectReferencedTableCols(ch.get(), table_index, out_cols);
			}
			return;
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression &>(*expr).children) {
				CollectReferencedTableCols(ch.get(), table_index, out_cols);
			}
			return;
		case ExpressionType::BOUND_CAST:
			CollectReferencedTableCols(
				static_cast<const BoundCastExpression &>(*expr).child.get(),
				table_index,
				out_cols);
			return;
		case ExpressionType::BOUND_CASE:
		{
			const auto &cs = static_cast<const BoundCaseExpression &>(*expr);
			for (const auto &chk : cs.case_checks) {
				CollectReferencedTableCols(chk.when_expr.get(), table_index, out_cols);
				CollectReferencedTableCols(chk.then_expr.get(), table_index, out_cols);
			}
			CollectReferencedTableCols(cs.else_expr.get(), table_index, out_cols);
			return;
		}
		default:
			return;
	}
}

bool
CheckIndexOnlyCoverage(
	const CandidateIndexMeta &cand,
	const std::set<uint16_t> &required_table_cols,
	std::vector<std::pair<uint16_t, uint16_t>> &out_col_map)
{
	out_col_map.clear();
	out_col_map.reserve(required_table_cols.size());
	for (uint16_t tcol : required_table_cols) {
		uint16_t matched_idx_attno = 0;
		for (size_t a = 0; a < cand.all_attrs.size(); ++a) {
			if (cand.all_attrs[a].table_col_idx == tcol && cand.all_attrs[a].can_return) {
				matched_idx_attno = static_cast<uint16_t>(a + 1);
				break;
			}
		}
		if (matched_idx_attno == 0) {
			return false;
		}
		out_col_map.emplace_back(tcol, matched_idx_attno);
	}
	return true;
}

bool
ColumnHasNonNullGuarantee(
	uint16_t table_col_idx,
	const std::vector<AccessColumnCatalogMeta> &col_metas,
	const std::vector<AccessAtomPredicate> &atoms) noexcept
{
	if (table_col_idx < col_metas.size() && col_metas[table_col_idx].not_null) {
		return true;
	}
	for (const auto &a : atoms) {
		if (a.table_col_idx != table_col_idx) {
			continue;
		}
		if (a.kind == AccessAtomPredicate::Kind::SCALAR_CMP ||
			a.kind == AccessAtomPredicate::Kind::IN_LIST ||
			a.kind == AccessAtomPredicate::Kind::IS_NOT_NULL) {
			return true;
		}
	}
	return false;
}

bool
CheckIndexSatisfiesOrder(
	const CandidateIndexMeta &cand,
	const MatchedIndexPlan &match,
	const IndexOrderRequirement &order_req,
	const RelationAccessCatalogSnapshot &snapshot,
	const std::vector<AccessAtomPredicate> &atoms,
	IndexScanDirection &out_direction)
{
	if (!cand.can_order || !cand.has_tuple_scan || order_req.keys.empty()) {
		return false;
	}

	const IndexScanDirection dirs[2] = {
		IndexScanDirection::FORWARD,
		IndexScanDirection::BACKWARD,
	};

	for (IndexScanDirection dir : dirs) {
		if (dir == IndexScanDirection::BACKWARD && !cand.can_backward) {
			continue;
		}

		size_t k = 0;
		size_t m = 0;
		bool ok = true;
		std::set<uint16_t> satisfied_cols;

		while (m < order_req.keys.size()) {
			const auto &ord_key = order_req.keys[m];
			const uint16_t want_col = static_cast<uint16_t>(ord_key.table_col.index);

			if (satisfied_cols.count(want_col) != 0) {
				++m;
				continue;
			}
			bool fixed_by_single_eq = false;
			for (size_t pk = 0; pk < cand.keys.size(); ++pk) {
				if (cand.keys[pk].table_col_idx == want_col &&
					pk < match.key_has_single_eq.size() &&
					match.key_has_single_eq[pk]) {
					fixed_by_single_eq = true;
					break;
				}
			}
			if (fixed_by_single_eq) {
				satisfied_cols.insert(want_col);
				++m;
				continue;
			}

			/* Skip index prefix keys constrained to a single equality value. */
			while (k < cand.keys.size() &&
				   k < match.key_has_single_eq.size() &&
				   match.key_has_single_eq[k] &&
				   cand.keys[k].table_col_idx != want_col) {
				satisfied_cols.insert(cand.keys[k].table_col_idx);
				++k;
			}

			if (k >= cand.keys.size()) {
				ok = false;
				break;
			}

			const CandidateIndexKeyMeta &ik = cand.keys[k];
			if (ik.table_col_idx != want_col) {
				ok = false;
				break;
			}

			if (ik.collation_tag != 0 || ord_key.collation_tag != 0) {
				const uint32_t eff_ord_coll = (ord_key.collation_tag != 0)
					? ord_key.collation_tag
					: snapshot.default_collation_tag;
				const uint32_t eff_idx_coll = (ik.collation_tag != 0)
					? ik.collation_tag
					: snapshot.default_collation_tag;
				if (eff_ord_coll != eff_idx_coll) {
					ok = false;
					break;
				}
			}

			const bool prod_asc = (dir == IndexScanDirection::FORWARD) ? !ik.descending : ik.descending;
			const bool prod_nf = (dir == IndexScanDirection::FORWARD) ? ik.nulls_first : !ik.nulls_first;

			if (prod_asc != ord_key.ascending) {
				ok = false;
				break;
			}
			if (prod_nf != ord_key.nulls_first &&
				!ColumnHasNonNullGuarantee(want_col, snapshot.columns, atoms)) {
				ok = false;
				break;
			}

			satisfied_cols.insert(want_col);
			++k;
			++m;
		}

		if (ok && m == order_req.keys.size()) {
			out_direction = dir;
			return true;
		}
	}

	return false;
}

struct BuiltDisjunctiveBitmap {
	uint32_t root_node_idx = 0;
	bool     exact_cover = false;
	double   selectivity = 1.0;
};

/* Recursively try to turn a general OR expression (e.g. `a = 1 OR b = 2` or
 * `(a = 1 AND b = 2) OR (a = 3 AND b = 4)`) into a BITMAP_OR subtree. */
bool
TrySynthesizeDisjunctiveBitmap(
	const AccessCatalogAdapter &adapter,
	const RelationAccessCatalogSnapshot &snapshot,
	TableIndex table_index,
	size_t num_cols,
	double heap_tuples,
	const Expression *expr,
	uint32_t depth,
	std::vector<BitmapAccessNode> &nodes,
	BuiltDisjunctiveBitmap &out_res)
{
	if (expr == nullptr || depth > 4 || nodes.size() > 64) {
		return false;
	}

	const auto &candidates = snapshot.candidates;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
		const auto &conj = static_cast<const BoundConjunctionExpression &>(*expr);
		if (conj.conjunction_kind == ConjunctionKind::OR &&
			conj.children.size() >= 2 && conj.children.size() <= 32) {
			/* First check if this OR is a same-column IN_LIST (or single SCALAR_CMP after
			 * pruning `col = NULL` dead branches) on a single index. */
			AccessAtomPredicate in_atom = ParseFilterAtom(expr, table_index, num_cols, adapter);
			if (in_atom.kind == AccessAtomPredicate::Kind::IN_LIST ||
				in_atom.kind == AccessAtomPredicate::Kind::SCALAR_CMP) {
				std::vector<AccessAtomPredicate> one_vec{std::move(in_atom)};
				double best_sel = 2.0;
				MatchedIndexPlan best_match{};
				bool found = false;
				for (size_t c = 0; c < candidates.size(); ++c) {
					if (!candidates[c].has_bitmap_scan) {
						continue;
					}
					MatchedIndexPlan m{};
					if (MatchConjunctsToIndex(adapter, snapshot, heap_tuples,
											  candidates[c], c, one_vec, false, m) &&
						!m.keys.empty()) {
						if (!found || m.tuple_selectivity < best_sel) {
							found = true;
							best_sel = m.tuple_selectivity;
							best_match = std::move(m);
						}
					}
				}
				if (found) {
					const auto &cand = candidates[best_match.cand_idx];
					BitmapAccessNode leaf{};
					leaf.kind = BitmapNodeKind::INDEX_LEAF;
					leaf.index_id = cand.index_id;
					leaf.index_name = cand.index_name;
					leaf.partition_index_ids = cand.partition_index_ids;
					leaf.keys = std::move(best_match.keys);
					out_res.root_node_idx = static_cast<uint32_t>(nodes.size());
					out_res.exact_cover = true;
					out_res.selectivity = best_sel;
					nodes.push_back(std::move(leaf));
					return true;
				}
			}

			/* General multi-branch BITMAP_OR (pruning always-UNKNOWN `col = NULL` branches). */
			const size_t rollback_size = nodes.size();
			std::vector<uint32_t> child_indices;
			child_indices.reserve(conj.children.size());
			bool all_exact = true;
			double union_not_sel = 1.0;

			for (const auto &branch : conj.children) {
				if (IsAlwaysUnknownColCmpNull(branch.get(), table_index, num_cols)) {
					continue;
				}
				BuiltDisjunctiveBitmap sub{};
				if (!TrySynthesizeDisjunctiveBitmap(adapter, snapshot, table_index, num_cols,
													heap_tuples, branch.get(), depth + 1, nodes, sub)) {
					nodes.resize(rollback_size);
					return false;
				}
				child_indices.push_back(sub.root_node_idx);
				if (!sub.exact_cover) {
					all_exact = false;
				}
				union_not_sel *= std::clamp(1.0 - sub.selectivity, 0.0, 1.0);
			}

			if (child_indices.empty()) {
				nodes.resize(rollback_size);
				return false;
			}
			if (child_indices.size() == 1) {
				out_res.root_node_idx = child_indices[0];
				out_res.exact_cover = all_exact;
				out_res.selectivity = std::clamp(1.0 - union_not_sel, 1e-6, 1.0);
				return true;
			}

			BitmapAccessNode or_node{};
			or_node.kind = BitmapNodeKind::BITMAP_OR;
			or_node.children = std::move(child_indices);
			out_res.root_node_idx = static_cast<uint32_t>(nodes.size());
			out_res.exact_cover = all_exact;
			out_res.selectivity = std::clamp(1.0 - union_not_sel, 1e-6, 1.0);
			nodes.push_back(std::move(or_node));
			return true;
		}
	}

	/* Conjunctive leaf branch (AND or single atomic predicate). */
	std::vector<const Expression *> branch_conjuncts;
	auto collect_and = [&](auto &self, const Expression *e) -> void {
		if (e == nullptr) {
			return;
		}
		if (e->type == ExpressionType::BOUND_CONJUNCTION) {
			const auto &c = static_cast<const BoundConjunctionExpression &>(*e);
			if (c.conjunction_kind == ConjunctionKind::AND) {
				for (const auto &ch : c.children) {
					self(self, ch.get());
				}
				return;
			}
		}
		branch_conjuncts.push_back(e);
	};
	collect_and(collect_and, expr);
	if (branch_conjuncts.empty()) {
		return false;
	}

	std::vector<AccessAtomPredicate> branch_atoms;
	branch_atoms.reserve(branch_conjuncts.size());
	for (const Expression *bc : branch_conjuncts) {
		branch_atoms.push_back(ParseFilterAtom(bc, table_index, num_cols, adapter));
	}

	bool found = false;
	double best_sel = 2.0;
	MatchedIndexPlan best_match{};
	for (size_t c = 0; c < candidates.size(); ++c) {
		if (!candidates[c].has_bitmap_scan) {
			continue;
		}
		MatchedIndexPlan m{};
		if (MatchConjunctsToIndex(adapter, snapshot, heap_tuples,
								  candidates[c], c, branch_atoms, false, m) &&
			!m.keys.empty()) {
			if (!found || m.tuple_selectivity < best_sel ||
				(m.tuple_selectivity == best_sel &&
				 m.covered_conjuncts.size() > best_match.covered_conjuncts.size())) {
				found = true;
				best_sel = m.tuple_selectivity;
				best_match = std::move(m);
			}
		}
	}
	if (!found) {
		return false;
	}

	const auto &cand = candidates[best_match.cand_idx];
	BitmapAccessNode leaf{};
	leaf.kind = BitmapNodeKind::INDEX_LEAF;
	leaf.index_id = cand.index_id;
	leaf.index_name = cand.index_name;
	leaf.partition_index_ids = cand.partition_index_ids;
	leaf.keys = std::move(best_match.keys);
	out_res.root_node_idx = static_cast<uint32_t>(nodes.size());
	out_res.exact_cover = (best_match.covered_conjuncts.size() == branch_conjuncts.size());
	out_res.selectivity = best_sel;
	nodes.push_back(std::move(leaf));
	return true;
}

}  // namespace

bool
SelectOptimalTableAccessPath(
	const TableAccessPathRequest &req,
	const RelationAccessCatalogSnapshot &snapshot,
	const AccessCatalogAdapter &adapter,
	TableAccessPath &out_path)
{
	out_path = TableAccessPath{};
	if (req.column_types == nullptr || req.column_types->empty() || snapshot.candidates.empty()) {
		return false;
	}
	if ((req.filters == nullptr || req.filters->empty()) && req.order_req == nullptr) {
		return false;
	}

	const double total_heap_pages = snapshot.total_heap_pages;
	const double total_heap_tuples = std::max(1.0, snapshot.total_heap_tuples);
	const double allvisfrac = std::clamp(snapshot.all_visible_fraction, 0.0, 1.0);
	const auto &candidates = snapshot.candidates;

	/* Skip index/bitmap overhead on tiny relations unless ORDER BY elision applies. */
	const double min_pages_gate = (req.order_req != nullptr) ? 2.0 : 12.0;
	if (total_heap_pages < min_pages_gate) {
		return false;
	}

	const size_t num_cols = req.column_types->size();
	const std::vector<Expression *> empty_filters;
	const std::vector<Expression *> &filters =
		(req.filters != nullptr) ? *req.filters : empty_filters;

	std::vector<AccessAtomPredicate> atoms;
	atoms.reserve(filters.size());
	for (const Expression *f : filters) {
		atoms.push_back(ParseFilterAtom(f, req.table_index, num_cols, adapter));
	}

	/* Required projected columns for Index-Only Scan coverage check. */
	std::set<uint16_t> base_projected_cols;
	if (req.projected_columns != nullptr && !req.projected_columns->empty()) {
		for (const auto &p : *req.projected_columns) {
			if (p.index < num_cols) {
				base_projected_cols.insert(static_cast<uint16_t>(p.index));
			}
		}
	} else {
		for (size_t c = 0; c < num_cols; ++c) {
			const bool dropped = (c < snapshot.columns.size()) && snapshot.columns[c].dropped_or_virtual;
			if (!dropped) {
				base_projected_cols.insert(static_cast<uint16_t>(c));
			}
		}
	}

	/* Baseline Parallel Vectorized SeqScan cost (in abstract page-equivalent units). */
	const double cost_seq_scan = total_heap_pages * 1.0 + total_heap_tuples * 0.004;
	const double est_final_rows = std::max(
		1.0,
		req.estimated_output_rows > 0
			? std::min(total_heap_tuples, static_cast<double>(req.estimated_output_rows))
			: total_heap_tuples);
	const double sort_rows_for_cost =
		(req.order_req != nullptr && req.order_req->has_limit && req.order_req->limit_rows > 0)
			? static_cast<double>(std::min<uint64_t>(req.order_req->limit_rows, 1000000ull))
			: est_final_rows;
	const double cost_explicit_sort = (req.order_req != nullptr)
		? (16.0 + est_final_rows * 0.015 * std::max(1.0, std::log2(std::max(2.0, sort_rows_for_cost))))
		: 0.0;

	double best_total_cost = cost_seq_scan + cost_explicit_sort;
	TableAccessPath best_path{};

	auto build_residual_list = [&](const std::set<size_t> &covered) {
		std::vector<Expression *> res;
		for (size_t i = 0; i < filters.size(); ++i) {
			if (covered.count(i) == 0 && filters[i] != nullptr) {
				res.push_back(filters[i]);
			}
		}
		return res;
	};

	const size_t partition_count = (req.is_partitioned && req.partitions != nullptr)
		? req.partitions->size()
		: 0;

	/* Evaluate single-index paths (INDEX_ONLY_SCAN, INDEX_SCAN, single-leaf BITMAP_HEAP_SCAN,
	 * and Order-Preserving INDEX_SCAN / INDEX_ONLY_SCAN). */
	std::vector<MatchedIndexPlan> bitmap_leaf_matches;
	bitmap_leaf_matches.reserve(candidates.size());

	for (size_t c = 0; c < candidates.size(); ++c) {
		const CandidateIndexMeta &cand = candidates[c];
		const bool allow_empty = (req.order_req != nullptr && (!req.is_partitioned || partition_count == 1));
		MatchedIndexPlan match{};
		if (!MatchConjunctsToIndex(adapter, snapshot, total_heap_tuples,
								   cand, c, atoms, allow_empty, match)) {
			continue;
		}

		const double est_idx_rows = std::max(1.0, match.tuple_selectivity * total_heap_tuples);
		const double est_idx_pages = std::max(1.0, match.index_range_selectivity * static_cast<double>(cand.index_pages) + 2.0);
		const double est_heap_pages = EstimateClusteredPagesWithSel(
			total_heap_pages, total_heap_tuples, est_idx_rows, match.lead_correlation);

		std::vector<Expression *> residuals = build_residual_list(match.covered_conjuncts);
		std::set<uint16_t> ios_needed_cols = base_projected_cols;
		for (const Expression *rf : residuals) {
			CollectReferencedTableCols(rf, req.table_index, ios_needed_cols);
		}
		std::vector<std::pair<uint16_t, uint16_t>> ios_col_map;
		const bool can_ios = cand.has_tuple_scan &&
			CheckIndexOnlyCoverage(cand, ios_needed_cols, ios_col_map);

		if (!match.keys.empty()) {
			if (cand.has_bitmap_scan) {
				bitmap_leaf_matches.push_back(match);
			}

			/* Unordered Parallel Index-Only Scan */
			if (can_ios && (!req.is_partitioned || cand.can_parallel)) {
				const double dirty_heap_pages = (1.0 - allvisfrac) * est_heap_pages;
				const double ios_scan_cost =
					est_idx_pages * 1.15 + dirty_heap_pages * 2.2 + est_idx_rows * 0.006;
				if (ios_scan_cost + cost_explicit_sort < best_total_cost * 0.92) {
					best_total_cost = ios_scan_cost + cost_explicit_sort;
					best_path = TableAccessPath{};
					best_path.method = TableAccessMethod::INDEX_ONLY_SCAN;
					best_path.direction = IndexScanDirection::FORWARD;
					best_path.preserves_order = false;
					best_path.index_id = cand.index_id;
					best_path.index_name = cand.index_name;
					best_path.partition_index_ids = cand.partition_index_ids;
					best_path.index_keys = match.keys;
					best_path.index_only_col_map = ios_col_map;
					best_path.residual_filters = residuals;
					best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(est_idx_rows));
					best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(dirty_heap_pages));
				}
			}

			/* Unordered Parallel Index Scan (favored on clustered ranges & selective lookups). */
			if (cand.has_tuple_scan && est_heap_pages <= total_heap_pages * 0.25) {
				const double c2 = match.lead_correlation * match.lead_correlation;
				const double uncorr_probes = std::min(est_idx_rows, total_heap_pages * 4.0);
				const double heap_io_cost =
					c2 * (est_heap_pages * 1.0) + (1.0 - c2) * (uncorr_probes * 2.1);
				const double idx_scan_cost =
					est_idx_pages * 1.15 + heap_io_cost + est_idx_rows * 0.007;
				if (idx_scan_cost + cost_explicit_sort < best_total_cost * 0.92) {
					best_total_cost = idx_scan_cost + cost_explicit_sort;
					best_path = TableAccessPath{};
					best_path.method = TableAccessMethod::INDEX_SCAN;
					best_path.direction = IndexScanDirection::FORWARD;
					best_path.preserves_order = false;
					best_path.index_id = cand.index_id;
					best_path.index_name = cand.index_name;
					best_path.partition_index_ids = cand.partition_index_ids;
					best_path.index_keys = match.keys;
					best_path.residual_filters = residuals;
					best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(est_idx_rows));
					best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(est_heap_pages));
				}
			}

			/* Single-Index Parallel Bitmap Heap Scan (sorted block order + ReadStream prefetch). */
			if (cand.has_bitmap_scan && est_heap_pages <= total_heap_pages * 0.55) {
				const double density = std::clamp(est_heap_pages / std::max(1.0, total_heap_pages), 0.0, 1.0);
				const double page_io_weight = 2.0 - 0.85 * std::sqrt(density);
				const double bitmap_startup = 14.0 + est_idx_rows * 0.0025;
				const double bmp_cost =
					bitmap_startup + est_idx_pages * 1.1 + est_heap_pages * page_io_weight + est_idx_rows * 0.006;
				if (bmp_cost + cost_explicit_sort < best_total_cost * 0.92) {
					best_total_cost = bmp_cost + cost_explicit_sort;
					best_path = TableAccessPath{};
					best_path.method = TableAccessMethod::BITMAP_HEAP_SCAN;
					best_path.index_id = cand.index_id;
					best_path.index_name = cand.index_name;
					BitmapAccessNode leaf{};
					leaf.kind = BitmapNodeKind::INDEX_LEAF;
					leaf.index_id = cand.index_id;
					leaf.index_name = cand.index_name;
					leaf.partition_index_ids = cand.partition_index_ids;
					leaf.keys = match.keys;
					best_path.bitmap_nodes.push_back(std::move(leaf));
					best_path.bitmap_root = 0;
					best_path.residual_filters = residuals;
					best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(est_idx_rows));
					best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(est_heap_pages));
				}
			}
		}

		/* Order-Preserving Index Scan / Index-Only Scan (elides PhysicalOrderBy). */
		if (req.order_req != nullptr && (!req.is_partitioned || partition_count == 1)) {
			IndexScanDirection ord_dir = IndexScanDirection::FORWARD;
			if (CheckIndexSatisfiesOrder(cand, match, *req.order_req, snapshot, atoms, ord_dir)) {
				double scan_fraction = 1.0;
				if (req.order_req->has_limit) {
					const double want_rows = (req.order_req->limit_rows > 0)
						? static_cast<double>(req.order_req->limit_rows)
						: std::min(100.0, est_final_rows);
					const double residual_sel = residuals.empty()
						? 1.0
						: std::clamp(est_final_rows / std::max(1.0, est_idx_rows), 0.01, 1.0);
					const double needed_idx_rows = want_rows / residual_sel;
					scan_fraction = std::clamp(needed_idx_rows / std::max(1.0, est_idx_rows), 1e-7, 1.0);
				}

				const double ord_idx_rows = std::max(1.0, est_idx_rows * scan_fraction);
				const double ord_idx_pages = std::max(1.0, est_idx_pages * scan_fraction + 2.0);
				const double ord_heap_pages = EstimateClusteredPagesWithSel(
					total_heap_pages, total_heap_tuples, ord_idx_rows, match.lead_correlation);

				const double single_worker_factor =
					1.0 + 1.4 * std::clamp((ord_idx_rows - 2048.0) / 16384.0, 0.0, 1.0);
				double ord_cost = 0.0;
				TableAccessMethod ord_method = TableAccessMethod::INDEX_SCAN;
				if (can_ios) {
					ord_method = TableAccessMethod::INDEX_ONLY_SCAN;
					const double dirty_pages = (1.0 - allvisfrac) * ord_heap_pages;
					ord_cost = single_worker_factor *
						(ord_idx_pages * 1.1 + dirty_pages * 2.2 + ord_idx_rows * 0.006);
				} else {
					const double c2 = match.lead_correlation * match.lead_correlation;
					const double uncorr_probes = std::min(ord_idx_rows, total_heap_pages * 4.0);
					const double heap_io_cost =
						c2 * (ord_heap_pages * 1.0) + (1.0 - c2) * (uncorr_probes * 2.1);
					ord_cost = single_worker_factor *
						(ord_idx_pages * 1.1 + heap_io_cost + ord_idx_rows * 0.008);
				}

				if (ord_cost < best_total_cost * 0.95) {
					best_total_cost = ord_cost;
					best_path = TableAccessPath{};
					best_path.method = ord_method;
					best_path.direction = ord_dir;
					best_path.preserves_order = true;
					best_path.index_id = cand.index_id;
					best_path.index_name = cand.index_name;
					best_path.partition_index_ids = cand.partition_index_ids;
					best_path.index_keys = match.keys;
					if (can_ios) {
						best_path.index_only_col_map = ios_col_map;
					}
					best_path.residual_filters = residuals;
					best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(ord_idx_rows));
					best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(ord_heap_pages));
				}
			}
		}
	}

	/* Multi-Index BITMAP_AND + Disjunctive BITMAP_OR Tree Synthesis. */
	{
		struct BitmapComponent {
			std::vector<BitmapAccessNode> local_nodes;
			uint32_t                      local_root = 0;
			std::string                   label;
			std::set<size_t>              exact_conjuncts;
			std::set<size_t>              touched_conjuncts;
			double                        selectivity = 1.0;
			double                        index_build_cost = 0.0;
		};

		std::vector<BitmapComponent> components;
		for (const auto &m : bitmap_leaf_matches) {
			const auto &cand = candidates[m.cand_idx];
			BitmapComponent comp{};
			BitmapAccessNode leaf{};
			leaf.kind = BitmapNodeKind::INDEX_LEAF;
			leaf.index_id = cand.index_id;
			leaf.index_name = cand.index_name;
			leaf.partition_index_ids = cand.partition_index_ids;
			leaf.keys = m.keys;
			comp.local_nodes.push_back(std::move(leaf));
			comp.local_root = 0;
			comp.label = cand.index_name;
			comp.exact_conjuncts = m.covered_conjuncts;
			comp.touched_conjuncts = m.covered_conjuncts;
			comp.selectivity = m.tuple_selectivity;
			const double idx_pages = std::max(1.0, m.index_range_selectivity * cand.index_pages + 2.0);
			const double idx_rows = std::max(1.0, m.tuple_selectivity * total_heap_tuples);
			comp.index_build_cost = 4.0 + idx_pages * 1.1 + idx_rows * 0.0015;
			components.push_back(std::move(comp));
		}

		/* Also synthesize BITMAP_OR components for any top-level OR conjuncts not handled by a single index. */
		for (size_t f = 0; f < filters.size(); ++f) {
			if (filters[f] == nullptr ||
				filters[f]->type != ExpressionType::BOUND_CONJUNCTION ||
				atoms[f].kind == AccessAtomPredicate::Kind::IN_LIST ||
				atoms[f].kind == AccessAtomPredicate::Kind::SCALAR_CMP) {
				continue;
			}
			const auto &conj = static_cast<const BoundConjunctionExpression &>(*filters[f]);
			if (conj.conjunction_kind != ConjunctionKind::OR) {
				continue;
			}

			std::vector<BitmapAccessNode> or_nodes;
			BuiltDisjunctiveBitmap built{};
			if (TrySynthesizeDisjunctiveBitmap(adapter, snapshot, req.table_index, num_cols,
											   total_heap_tuples, filters[f], 0, or_nodes, built)) {
				BitmapComponent comp{};
				comp.local_nodes = std::move(or_nodes);
				comp.local_root = built.root_node_idx;
				comp.label = "bitmap_or";
				if (built.exact_cover) {
					comp.exact_conjuncts.insert(f);
				}
				comp.touched_conjuncts.insert(f);
				comp.selectivity = built.selectivity;
				const double est_r = std::max(1.0, built.selectivity * total_heap_tuples);
				comp.index_build_cost = 6.0 * static_cast<double>(comp.local_nodes.size()) + est_r * 0.002;
				components.push_back(std::move(comp));
			}
		}

		if (!components.empty()) {
			std::sort(components.begin(), components.end(), [](const BitmapComponent &a, const BitmapComponent &b) {
				const double sa = a.index_build_cost + a.selectivity * 1000.0;
				const double sb = b.index_build_cost + b.selectivity * 1000.0;
				return sa < sb;
			});

			std::vector<size_t> chosen_comps{0};
			std::set<size_t> used_conjuncts = components[0].touched_conjuncts;
			std::set<size_t> exact_conjuncts = components[0].exact_conjuncts;
			double combined_sel = components[0].selectivity;
			double combined_build_cost = components[0].index_build_cost;

			auto eval_combo_cost = [&](double sel, double bcost) {
				const double rows = std::max(1.0, sel * total_heap_tuples);
				const double pages = EstimateHeapPagesTouched(total_heap_pages, rows, 0.0);
				const double density = std::clamp(pages / std::max(1.0, total_heap_pages), 0.0, 1.0);
				const double io_w = 2.0 - 0.85 * std::sqrt(density);
				return bcost + pages * io_w + rows * 0.006;
			};

			double cur_combo_cost = eval_combo_cost(combined_sel, combined_build_cost);
			static constexpr size_t kMaxBitmapAndArms = 4;

			while (chosen_comps.size() < kMaxBitmapAndArms) {
				size_t best_next = SIZE_MAX;
				double best_next_cost = cur_combo_cost;
				double best_next_sel = combined_sel;
				double best_next_bcost = combined_build_cost;

				for (size_t i = 1; i < components.size(); ++i) {
					if (std::find(chosen_comps.begin(), chosen_comps.end(), i) != chosen_comps.end()) {
						continue;
					}
					bool adds_new = false;
					bool overlaps = false;
					for (size_t tc : components[i].touched_conjuncts) {
						if (used_conjuncts.count(tc) == 0) {
							adds_new = true;
						} else {
							overlaps = true;
						}
					}
					if (!adds_new || overlaps) {
						continue;
					}

					const double cand_sel = combined_sel * std::pow(std::clamp(components[i].selectivity, 1e-7, 1.0), 0.85);
					const double cand_bcost = combined_build_cost + components[i].index_build_cost + 2.5;
					const double cand_cost = eval_combo_cost(cand_sel, cand_bcost);
					if (cand_cost < best_next_cost * 0.90) {
						best_next = i;
						best_next_cost = cand_cost;
						best_next_sel = cand_sel;
						best_next_bcost = cand_bcost;
					}
				}

				if (best_next == SIZE_MAX) {
					break;
				}

				chosen_comps.push_back(best_next);
				for (size_t tc : components[best_next].touched_conjuncts) {
					used_conjuncts.insert(tc);
				}
				for (size_t ec : components[best_next].exact_conjuncts) {
					exact_conjuncts.insert(ec);
				}
				combined_sel = best_next_sel;
				combined_build_cost = best_next_bcost;
				cur_combo_cost = best_next_cost;
			}

			const bool is_multi_or_disj =
				chosen_comps.size() > 1 || components[chosen_comps[0]].local_nodes.size() > 1;
			const double est_rows = std::max(1.0, combined_sel * total_heap_tuples);
			const double est_pages = EstimateHeapPagesTouched(total_heap_pages, est_rows, 0.0);

			if (is_multi_or_disj &&
				est_pages <= total_heap_pages * 0.55 &&
				cur_combo_cost + cost_explicit_sort < best_total_cost * 0.92) {
				best_total_cost = cur_combo_cost + cost_explicit_sort;
				best_path = TableAccessPath{};
				best_path.method = TableAccessMethod::BITMAP_HEAP_SCAN;

				std::vector<uint32_t> arm_roots;
				arm_roots.reserve(chosen_comps.size());
				for (size_t ci : chosen_comps) {
					const auto &comp = components[ci];
					const uint32_t base_off = static_cast<uint32_t>(best_path.bitmap_nodes.size());
					for (auto node : comp.local_nodes) {
						for (uint32_t &ch : node.children) {
							ch += base_off;
						}
						best_path.bitmap_nodes.push_back(std::move(node));
					}
					arm_roots.push_back(base_off + comp.local_root);
				}

				if (arm_roots.size() == 1) {
					best_path.bitmap_root = arm_roots[0];
					best_path.index_name = components[chosen_comps[0]].label;
				} else {
					BitmapAccessNode and_node{};
					and_node.kind = BitmapNodeKind::BITMAP_AND;
					and_node.children = std::move(arm_roots);
					best_path.bitmap_root = static_cast<uint32_t>(best_path.bitmap_nodes.size());
					best_path.bitmap_nodes.push_back(std::move(and_node));
					best_path.index_name = "bitmap_and";
				}
				best_path.residual_filters = build_residual_list(exact_conjuncts);
				best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(est_rows));
				best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(est_pages));
			}
		}
	}

	if (!best_path.IsIndexOrBitmap()) {
		return false;
	}

	out_path = std::move(best_path);
	return true;
}

}  // namespace yaap
