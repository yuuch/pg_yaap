#include "optimizer/physical/physical_plan_normalizer.hpp"

#include "expression/expr_compiler.hpp"
#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/physical/physical_operator_selection.hpp"
#include "optimizer/physical/physical_plan_utils.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {

using OutputColumn = PhysicalOperator::OutputColumn;

inline void CopyOutputs(PhysicalOperator &target, const PhysicalOperator &source) {
	CopyPhysicalOutputs(target, source);
}

inline bool BindingEquals(const ColumnBinding &left, const ColumnBinding &right) noexcept {
	return PhysicalBindingEquals(left, right);
}

inline bool OutputBindingVisible(const ColumnBinding &binding,
								 const std::vector<OutputColumn> &visible_outputs) noexcept {
	return PhysicalOutputBindingVisible(binding, visible_outputs);
}



inline void CollectExprColumnBindings(const Expression *expr, std::vector<ColumnBinding> &out) {
	CollectUniqueExpressionColumnRefs(expr, out);
}

std::vector<core::ExprInputColumn> BuildSideExprInputs(const std::vector<OutputColumn>& outputs) {
	std::vector<core::ExprInputColumn> inputs;
	inputs.reserve(outputs.size());
	for (size_t i = 0; i < outputs.size(); ++i) {
		core::ExprInputColumn col{};
		col.primary_binding = outputs[i].binding;
		col.has_primary = true;
		col.chunk_slot = static_cast<uint16_t>(i);
		col.type = outputs[i].logical_type;
		col.storage_phys = col.type.IsValid() ? col.type.StoragePhysicalType() : core::PhysicalType::INVALID;
		inputs.push_back(col);
	}
	return inputs;
}

bool ResolveJoinKeyOperandType(
	const Expression* expr,
	const std::vector<OutputColumn>& side_outputs,
	const std::vector<core::ExprInputColumn>& side_inputs,
	core::LogicalType& out_lt) {
	if (expr == nullptr) {
		return false;
	}
	if (expr->type == ExpressionType::BOUND_COLUMN_REF) {
		const auto* cr = static_cast<const BoundColumnRefExpression*>(expr);
		for (const auto& oc : side_outputs) {
			if (BindingEquals(oc.binding, cr->binding) && oc.logical_type.IsValid()) {
				out_lt = oc.logical_type;
				return true;
			}
		}
		if (cr->return_type.IsValid()) {
			out_lt = cr->return_type;
			return true;
		}
		return false;
	}
	core::LogicalType lt = core::LogicalType::Invalid();
	if (!core::InferExprType(expr, side_inputs, lt) || !lt.IsValid()) {
		lt = expr->return_type;
	}
	if (!lt.IsValid()) {
		return false;
	}
	if (lt.id == core::LogicalTypeId::DECIMAL) {
		const uint8_t out_prec =
			(lt.precision > 18 || lt.physical_type == core::PhysicalType::INT128) ? 38 : 18;
		lt = core::LogicalType::Decimal(out_prec, lt.scale);
	}
	if ((expr->type == ExpressionType::BOUND_PARAM || expr->type == ExpressionType::BOUND_SQL_VALUE) &&
		lt.id == core::LogicalTypeId::BPCHAR && lt.IsSingleByteChar()) {
		lt.flags &= ~core::kFlagBpcharSingleByte;
		lt.physical_type = core::PhysicalType::STRING;
	}
	out_lt = lt;
	return true;
}

bool SameJoinKeyStorageType(const core::LogicalType& a, const core::LogicalType& b) noexcept {
	using core::LogicalTypeId;
	const bool a_dec = (a.id == LogicalTypeId::DECIMAL);
	const bool b_dec = (b.id == LogicalTypeId::DECIMAL);
	const bool a_date = (a.id == LogicalTypeId::DATE);
	const bool b_date = (b.id == LogicalTypeId::DATE);
	if (a.StoragePhysicalType() != b.StoragePhysicalType() ||
		a_dec != b_dec ||
		a.IsSingleByteChar() != b.IsSingleByteChar() ||
		a_date != b_date) {
		return false;
	}
	if (a_dec) {
		return a.scale == b.scale;
	}
	return true;
}

bool ComputeJoinKeyTypeAlignment(
	const core::LogicalType& ls,
	const core::LogicalType& rs,
	bool& cast_left,
	core::LogicalType& left_target,
	core::NativeKernelId& left_kid,
	bool& cast_right,
	core::LogicalType& right_target,
	core::NativeKernelId& right_kid) noexcept {
	using core::LogicalType;
	using core::LogicalTypeId;
	using core::NativeKernelId;
	using core::PhysicalType;

	cast_left = false;
	cast_right = false;
	const PhysicalType l_phys = ls.StoragePhysicalType();
	const PhysicalType r_phys = rs.StoragePhysicalType();
	const bool l_single_byte = ls.IsSingleByteChar();
	const bool r_single_byte = rs.IsSingleByteChar();
	const bool l_dec = (ls.id == LogicalTypeId::DECIMAL);
	const bool r_dec = (rs.id == LogicalTypeId::DECIMAL);

	auto is_plain_int = [](const LogicalType& lt) noexcept {
		if (lt.id == LogicalTypeId::DECIMAL ||
			lt.IsSingleByteChar() ||
			lt.id == LogicalTypeId::BOOLEAN ||
			lt.id == LogicalTypeId::DATE ||
			lt.id == LogicalTypeId::TIME ||
			lt.id == LogicalTypeId::TIMESTAMP ||
			lt.id == LogicalTypeId::TIMESTAMPTZ) {
			return false;
		}
		const PhysicalType p = lt.StoragePhysicalType();
		return p == PhysicalType::INT8 ||
			   p == PhysicalType::INT16 ||
			   p == PhysicalType::INT32 ||
			   p == PhysicalType::UINT32 ||
			   p == PhysicalType::INT64 ||
			   p == PhysicalType::INT128;
	};

	if (l_single_byte && r_phys == PhysicalType::STRING) {
		cast_left = true;
		left_target = ls;
		left_target.flags &= ~core::kFlagBpcharSingleByte;
		if (left_target.id == LogicalTypeId::CHAR1) {
			left_target = LogicalType::Varchar();
			left_target.collation_tag = rs.collation_tag;
			left_target.capabilities = rs.capabilities;
		} else {
			left_target.physical_type = PhysicalType::STRING;
		}
		left_kid = NativeKernelId::kChar1ByteToStr;
		return true;
	}
	if (r_single_byte && l_phys == PhysicalType::STRING) {
		cast_right = true;
		right_target = rs;
		right_target.flags &= ~core::kFlagBpcharSingleByte;
		if (right_target.id == LogicalTypeId::CHAR1) {
			right_target = LogicalType::Varchar();
			right_target.collation_tag = ls.collation_tag;
			right_target.capabilities = ls.capabilities;
		} else {
			right_target.physical_type = PhysicalType::STRING;
		}
		right_kid = NativeKernelId::kChar1ByteToStr;
		return true;
	}
	if ((l_phys == PhysicalType::FLOAT32 || l_phys == PhysicalType::FLOAT64) &&
		(r_phys == PhysicalType::FLOAT32 || r_phys == PhysicalType::FLOAT64)) {
		if (l_phys != PhysicalType::FLOAT64) {
			cast_left = true;
			left_target = LogicalType::Double();
			left_kid = NativeKernelId::kCastFloatToFloat;
		}
		if (r_phys != PhysicalType::FLOAT64) {
			cast_right = true;
			right_target = LogicalType::Double();
			right_kid = NativeKernelId::kCastFloatToFloat;
		}
		return cast_left || cast_right;
	}
	if (ls.id == LogicalTypeId::DATE && rs.id == LogicalTypeId::TIMESTAMP) {
		cast_left = true;
		left_target = LogicalType::Timestamp();
		left_kid = NativeKernelId::kCastDateToTimestamp;
		return true;
	}
	if (rs.id == LogicalTypeId::DATE && ls.id == LogicalTypeId::TIMESTAMP) {
		cast_right = true;
		right_target = LogicalType::Timestamp();
		right_kid = NativeKernelId::kCastDateToTimestamp;
		return true;
	}
	auto max_plain_int_digits = [](PhysicalType p) noexcept -> int {
		switch (p) {
			case PhysicalType::INT16:  return 5;
			case PhysicalType::INT32:
			case PhysicalType::UINT32: return 10;
			case PhysicalType::INT64:  return 19;
			case PhysicalType::INT128: return 39;
			default:                   return 39;
		}
	};

	if (l_dec && r_dec) {
		if (ls.scale < 0 || rs.scale < 0) {
			return false;
		}
		const int8_t max_sc = std::max(ls.scale, rs.scale);
		const int l_prec = ls.precision > 0
			? static_cast<int>(ls.precision)
			: (l_phys == PhysicalType::INT128 ? 38 : 18);
		const int r_prec = rs.precision > 0
			? static_cast<int>(rs.precision)
			: (r_phys == PhysicalType::INT128 ? 38 : 18);
		const int needed_prec =
			std::max(std::max(0, l_prec - static_cast<int>(ls.scale)),
					 std::max(0, r_prec - static_cast<int>(rs.scale))) +
			static_cast<int>(max_sc);
		if (needed_prec > 38) {
			return false;
		}
		const bool wide = (l_phys == PhysicalType::INT128 ||
						   r_phys == PhysicalType::INT128 ||
						   ls.precision > 18 ||
						   rs.precision > 18 ||
						   needed_prec > 18 ||
						   max_sc > 6);
		const LogicalType target = LogicalType::Decimal(wide ? 38 : 18, max_sc);
		if (l_phys != target.StoragePhysicalType() || ls.scale != max_sc) {
			cast_left = true;
			left_target = target;
			left_kid = NativeKernelId::kCastDecToDec;
		}
		if (r_phys != target.StoragePhysicalType() || rs.scale != max_sc) {
			cast_right = true;
			right_target = target;
			right_kid = NativeKernelId::kCastDecToDec;
		}
		return cast_left || cast_right;
	}
	if (l_dec && is_plain_int(rs)) {
		if (ls.scale < 0) {
			return false;
		}
		const int needed_prec = max_plain_int_digits(r_phys) + static_cast<int>(ls.scale);
		if (needed_prec > 38) {
			return false;
		}
		const bool wide = (l_phys == PhysicalType::INT128 ||
						   ls.precision > 18 ||
						   ls.scale > 6 ||
						   needed_prec > 18 ||
						   r_phys == PhysicalType::INT64 ||
						   r_phys == PhysicalType::INT128);
		const LogicalType target = LogicalType::Decimal(wide ? 38 : 18, ls.scale);
		if (l_phys != target.StoragePhysicalType()) {
			cast_left = true;
			left_target = target;
			left_kid = NativeKernelId::kCastDecToDec;
		}
		cast_right = true;
		right_target = target;
		right_kid = NativeKernelId::kCastIntToDec;
		return true;
	}
	if (r_dec && is_plain_int(ls)) {
		if (rs.scale < 0) {
			return false;
		}
		const int needed_prec = max_plain_int_digits(l_phys) + static_cast<int>(rs.scale);
		if (needed_prec > 38) {
			return false;
		}
		const bool wide = (r_phys == PhysicalType::INT128 ||
						   rs.precision > 18 ||
						   rs.scale > 6 ||
						   needed_prec > 18 ||
						   l_phys == PhysicalType::INT64 ||
						   l_phys == PhysicalType::INT128);
		const LogicalType target = LogicalType::Decimal(wide ? 38 : 18, rs.scale);
		cast_left = true;
		left_target = target;
		left_kid = NativeKernelId::kCastIntToDec;
		if (r_phys != target.StoragePhysicalType()) {
			cast_right = true;
			right_target = target;
			right_kid = NativeKernelId::kCastDecToDec;
		}
		return true;
	}
	if (is_plain_int(ls) && is_plain_int(rs)) {
		LogicalType target = LogicalType::Integer();
		if (l_phys == PhysicalType::INT128 || r_phys == PhysicalType::INT128) {
			target = LogicalType::Hugeint();
		} else if (l_phys == PhysicalType::INT64 || r_phys == PhysicalType::INT64 ||
				   ((l_phys == PhysicalType::UINT32) != (r_phys == PhysicalType::UINT32))) {
			target = LogicalType::Bigint();
		} else if (l_phys == PhysicalType::UINT32 && r_phys == PhysicalType::UINT32) {
			target = LogicalType::UInteger();
		} else if (l_phys == PhysicalType::INT32 || r_phys == PhysicalType::INT32) {
			target = LogicalType::Integer();
		} else {
			target = LogicalType::Smallint();
		}
		const PhysicalType tphys = target.StoragePhysicalType();
		if (l_phys != tphys) {
			cast_left = true;
			left_target = target;
			left_kid = (tphys == PhysicalType::INT128) ? NativeKernelId::kCopySlot : NativeKernelId::kCastIntToInt;
		}
		if (r_phys != tphys) {
			cast_right = true;
			right_target = target;
			right_kid = (tphys == PhysicalType::INT128) ? NativeKernelId::kCopySlot : NativeKernelId::kCastIntToInt;
		}
		return cast_left || cast_right;
	}
	return false;
}

void NormalizeHashJoinNodeKeys(PhysicalHashJoin& join, size_t& next_synth_table_idx) {
	if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr) {
		return;
	}
	const auto& left_outputs = join.children[0]->outputs;
	const auto& right_outputs = join.children[1]->outputs;
	const auto left_inputs = BuildSideExprInputs(left_outputs);
	const auto right_inputs = BuildSideExprInputs(right_outputs);

	std::vector<Expression*> flat_conds;
	flat_conds.reserve(join.conditions.size());
	auto flatten = [&](auto& self, Expression* expr) -> void {
		if (expr == nullptr) {
			return;
		}
		if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
			auto* conj = static_cast<BoundConjunctionExpression*>(expr);
			if (conj->conjunction_kind == ConjunctionKind::AND) {
				for (auto& ch : conj->children) {
					self(self, ch.get());
				}
				return;
			}
		}
		flat_conds.push_back(expr);
	};
	for (Expression* c : join.conditions) {
		flatten(flatten, c);
	}
	join.conditions = std::move(flat_conds);

	auto all_refs_in_side = [](const std::vector<ColumnBinding>& refs,
							   const std::vector<OutputColumn>& side_outputs) -> bool {
		if (refs.empty()) {
			return false;
		}
		for (const auto& r : refs) {
			if (!OutputBindingVisible(r, side_outputs)) {
				return false;
			}
		}
		return true;
	};

	bool has_left_table = false;
	TableIndex left_key_ti{0};
	bool has_right_table = false;
	TableIndex right_key_ti{0};

	auto intern_key_proj = [&](bool is_left,
							   std::unique_ptr<Expression> key_expr,
							   const core::LogicalType& key_lt) -> ColumnBinding {
		auto& projs = is_left ? join.left_key_projections : join.right_key_projections;
		for (const auto& existing : projs) {
			if (existing.expr != nullptr &&
				existing.expr->Equals(*key_expr) &&
				existing.logical_type.ExactEquals(key_lt)) {
				return existing.binding;
			}
		}
		if (is_left && !has_left_table) {
			left_key_ti = TableIndex{next_synth_table_idx++};
			has_left_table = true;
		} else if (!is_left && !has_right_table) {
			right_key_ti = TableIndex{next_synth_table_idx++};
			has_right_table = true;
		}
		const TableIndex ti = is_left ? left_key_ti : right_key_ti;
		const ColumnBinding binding{ti, ProjectionIndex{projs.size()}};
		Expression* owned = join.OwnExpression(std::move(key_expr));
		projs.push_back(PhysicalHashJoin::JoinKeyProjection{binding, owned, key_lt});
		return binding;
	};

	auto make_aligned_expr = [](std::unique_ptr<Expression> base,
								const core::LogicalType& src_lt,
								const core::LogicalType& target_lt,
								core::NativeKernelId kid) -> std::unique_ptr<Expression> {
		const char* fn_name =
			(kid == core::NativeKernelId::kChar1ByteToStr) ? "char1_to_str" : "cast";
		auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
			kid, fn_name, {src_lt}, target_lt);
		return std::make_unique<BoundCastExpression>(std::move(base), target_lt, std::move(bf));
	};

	auto rewrite_null_safe_residual_eq = [](const BoundFunctionExpression& fn) -> std::unique_ptr<Expression> {
		auto make_is_null_expr = [](std::unique_ptr<Expression> arg) -> std::unique_ptr<Expression> {
			const core::LogicalType arg_lt = arg->return_type;
			auto bf = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				core::NativeKernelId::kIsNull,
				"is_null",
				{arg_lt},
				core::LogicalType::Boolean());
			auto is_null_fn = std::make_unique<BoundFunctionExpression>(
				"is_null", std::move(bf), core::LogicalType::Boolean());
			is_null_fn->children.push_back(std::move(arg));
			return is_null_fn;
		};
		auto is_null_const = [](const Expression* e) noexcept -> bool {
			return e != nullptr &&
				   e->type == ExpressionType::BOUND_CONSTANT &&
				   static_cast<const BoundConstantExpression*>(e)->IsNull();
		};
		const bool lhs_null = is_null_const(fn.children[0].get());
		const bool rhs_null = is_null_const(fn.children[1].get());
		if (lhs_null && rhs_null) {
			return std::make_unique<BoundConstantExpression>(core::Value::Boolean(true));
		}
		if (lhs_null) {
			return make_is_null_expr(fn.children[1]->Copy());
		}
		if (rhs_null) {
			return make_is_null_expr(fn.children[0]->Copy());
		}
		auto c = std::make_unique<BoundCaseExpression>(core::LogicalType::Boolean());
		c->case_checks.push_back(CaseCheck{
			make_is_null_expr(fn.children[0]->Copy()),
			make_is_null_expr(fn.children[1]->Copy())});
		c->case_checks.push_back(CaseCheck{
			make_is_null_expr(fn.children[1]->Copy()),
			std::make_unique<BoundConstantExpression>(core::Value::Boolean(false))});
		c->else_expr = fn.Copy();
		return c;
	};

	for (size_t i = 0; i < join.conditions.size(); ++i) {
		Expression* expr = join.conditions[i];
		if (expr == nullptr || expr->type != ExpressionType::BOUND_FUNCTION) {
			continue;
		}
		auto* fn = static_cast<BoundFunctionExpression*>(expr);
		if (fn->function_name != "=" || fn->children.size() != 2 ||
			fn->children[0] == nullptr || fn->children[1] == nullptr ||
			(fn->bound_fn.IsValid() && !fn->bound_fn.IsNative())) {
			continue;
		}
		auto maybe_lower_null_safe_residual = [&]() {
			if (join.null_keys_match) {
				join.conditions[i] = join.OwnExpression(rewrite_null_safe_residual_eq(*fn));
			}
		};

		std::vector<ColumnBinding> lhs_refs;
		std::vector<ColumnBinding> rhs_refs;
		CollectExprColumnBindings(fn->children[0].get(), lhs_refs);
		CollectExprColumnBindings(fn->children[1].get(), rhs_refs);

		const Expression* left_raw = nullptr;
		const Expression* right_raw = nullptr;
		if (all_refs_in_side(lhs_refs, left_outputs) && all_refs_in_side(rhs_refs, right_outputs)) {
			left_raw = fn->children[0].get();
			right_raw = fn->children[1].get();
		} else if (all_refs_in_side(lhs_refs, right_outputs) && all_refs_in_side(rhs_refs, left_outputs)) {
			left_raw = fn->children[1].get();
			right_raw = fn->children[0].get();
		} else {
			maybe_lower_null_safe_residual();
			continue;
		}

		const Expression* left_expr = left_raw;
		const Expression* right_expr = right_raw;

		core::LogicalType left_lt{};
		core::LogicalType right_lt{};
		if (!ResolveJoinKeyOperandType(left_expr, left_outputs, left_inputs, left_lt) ||
			!ResolveJoinKeyOperandType(right_expr, right_outputs, right_inputs, right_lt)) {
			maybe_lower_null_safe_residual();
			continue;
		}

		bool cast_left = false;
		bool cast_right = false;
		core::LogicalType left_target = left_lt;
		core::LogicalType right_target = right_lt;
		core::NativeKernelId left_kid = core::NativeKernelId::kNone;
		core::NativeKernelId right_kid = core::NativeKernelId::kNone;
		if (!SameJoinKeyStorageType(left_lt, right_lt)) {
			if (!ComputeJoinKeyTypeAlignment(
					left_lt, right_lt,
					cast_left, left_target, left_kid,
					cast_right, right_target, right_kid)) {
				/* Incompatible storage banks that cannot be aligned remain residual predicates. */
				maybe_lower_null_safe_residual();
				continue;
			}
		}

		const bool left_is_col = (left_expr->type == ExpressionType::BOUND_COLUMN_REF);
		const bool right_is_col = (right_expr->type == ExpressionType::BOUND_COLUMN_REF);
		const bool need_left_proj = !left_is_col || cast_left;
		const bool need_right_proj = !right_is_col || cast_right;
		if (!need_left_proj && !need_right_proj &&
			left_expr == left_raw && right_expr == right_raw) {
			continue;
		}

		ColumnBinding lb{};
		core::LogicalType final_left_lt = cast_left ? left_target : left_lt;
		if (need_left_proj) {
			auto l_copy = left_expr->Copy();
			if (cast_left) {
				l_copy = make_aligned_expr(std::move(l_copy), left_lt, left_target, left_kid);
			}
			lb = intern_key_proj(/*is_left=*/true, std::move(l_copy), final_left_lt);
		} else {
			lb = static_cast<const BoundColumnRefExpression*>(left_expr)->binding;
		}

		ColumnBinding rb{};
		core::LogicalType final_right_lt = cast_right ? right_target : right_lt;
		if (need_right_proj) {
			auto r_copy = right_expr->Copy();
			if (cast_right) {
				r_copy = make_aligned_expr(std::move(r_copy), right_lt, right_target, right_kid);
			}
			rb = intern_key_proj(/*is_left=*/false, std::move(r_copy), final_right_lt);
		} else {
			rb = static_cast<const BoundColumnRefExpression*>(right_expr)->binding;
		}

		auto eq = std::make_unique<BoundFunctionExpression>("=");
		eq->return_type = core::LogicalType::Boolean();
		SynthesizedBinaryBinding cmp_binding{};
		if (TryResolveComparisonBinding("=", final_left_lt, final_right_lt, cmp_binding) &&
			cmp_binding.bound_fn.IsValid()) {
			eq->bound_fn = std::move(cmp_binding.bound_fn);
		} else if (fn->bound_fn.IsValid()) {
			eq->bound_fn = fn->bound_fn;
		} else if (final_left_lt.SupportsByteHashEq()) {
			eq->bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
				core::NativeKernelId::kCmpBytesEqNe,
				"=",
				{final_left_lt, final_right_lt},
				core::LogicalType::Boolean(),
				core::KernelBindData::Cmp(core::CmpKind::EQ));
		}
		eq->children.push_back(std::make_unique<BoundColumnRefExpression>(lb, "join_key", "lhs", final_left_lt));
		eq->children.push_back(std::make_unique<BoundColumnRefExpression>(rb, "join_key", "rhs", final_right_lt));
		join.conditions[i] = join.OwnExpression(std::move(eq));
	}
}

void NormalizePhysicalHashJoinKeysTree(PhysicalOperator& op, size_t& next_synth_table_idx) {
	for (auto& ch : op.children) {
		if (ch != nullptr) {
			NormalizePhysicalHashJoinKeysTree(*ch, next_synth_table_idx);
		}
	}
	if (op.type == PhysicalOperatorType::HASH_JOIN) {
		NormalizeHashJoinNodeKeys(static_cast<PhysicalHashJoin&>(op), next_synth_table_idx);
	}
}

void AppendUniqueBinding(const ColumnBinding& b, std::vector<ColumnBinding>& out) {
	for (const auto& existing : out) {
		if (BindingEquals(existing, b)) {
			return;
		}
	}
	out.push_back(b);
}

bool ContainsBinding(const std::vector<ColumnBinding>& list, const ColumnBinding& target) {
	for (const auto& b : list) {
		if (BindingEquals(b, target)) {
			return true;
		}
	}
	return false;
}

bool OutputBindingListsMatch(const std::vector<OutputColumn>& lhs,
                             const std::vector<OutputColumn>& rhs) {
	if (lhs.size() != rhs.size()) {
		return false;
	}
	for (size_t i = 0; i < lhs.size(); ++i) {
		if (!BindingEquals(lhs[i].binding, rhs[i].binding)) {
			return false;
		}
	}
	return true;
}

size_t CountOutputMatches(const PhysicalOperator* source_op,
                          const std::vector<ColumnBinding>* required_refs) {
	if (source_op == nullptr || required_refs == nullptr || required_refs->empty()) {
		return 0;
	}
	size_t matched = 0;
	for (const auto& req : *required_refs) {
		for (const auto& oc : source_op->outputs) {
			if (BindingEquals(req, oc.binding)) {
				++matched;
				break;
			}
		}
	}
	return matched;
}

inline bool IsScalarSubplanNode(const PhysicalOperator *op) noexcept {
	return IsScalarPhysicalNode(op);
}

ColumnBinding InternPhysicalPreProjection(
    std::vector<PhysicalPreProjection>& projs,
    PhysicalOperator& owner,
    bool& has_ti,
    TableIndex& pre_ti,
    size_t& next_synth_ti,
    std::unique_ptr<Expression> candidate) {
	const core::LogicalType lt = candidate->return_type;
	for (const auto& existing : projs) {
		if (existing.expr != nullptr &&
		    existing.expr->Equals(*candidate) &&
		    existing.logical_type.ExactEquals(lt)) {
			return existing.binding;
		}
	}
	if (!has_ti) {
		pre_ti = TableIndex{next_synth_ti++};
		has_ti = true;
	}
	const ColumnBinding binding{pre_ti, ProjectionIndex{projs.size()}};
	Expression* owned = owner.OwnExpression(std::move(candidate));
	projs.push_back(PhysicalPreProjection{binding, owned, lt});
	return binding;
}

void NormalizePhysicalPreProjectionsTree(PhysicalOperator& op, size_t& next_synth_ti) {
	for (auto& ch : op.children) {
		if (ch != nullptr) {
			NormalizePhysicalPreProjectionsTree(*ch, next_synth_ti);
		}
	}
	auto wrap_with_filter = [](const Expression* orig_filter,
	                           std::unique_ptr<Expression> arg) -> std::unique_ptr<Expression> {
		if (orig_filter == nullptr || arg == nullptr ||
		    arg->type == ExpressionType::BOUND_COLUMN_REF ||
		    arg->type == ExpressionType::BOUND_CONSTANT) {
			return arg;
		}
		const core::LogicalType ret_type = arg->return_type;
		auto c = std::make_unique<BoundCaseExpression>(ret_type);
		CaseCheck chk;
		chk.when_expr = orig_filter->Copy();
		chk.then_expr = std::move(arg);
		c->case_checks.push_back(std::move(chk));
		c->else_expr = std::make_unique<BoundConstantExpression>(core::Value::Null(ret_type));
		return c;
	};
	if (op.type == PhysicalOperatorType::HASH_GROUP_BY) {
		auto& agg = static_cast<PhysicalHashAggregate&>(op);
		bool has_ti = false;
		TableIndex pre_ti{0};
		for (size_t i = 0; i < agg.groups.size(); ++i) {
			Expression* g = agg.groups[i];
			if (g == nullptr || g->type == ExpressionType::BOUND_COLUMN_REF) {
				continue;
			}
			const core::LogicalType lt = g->return_type;
			const ColumnBinding b = InternPhysicalPreProjection(
			    agg.pre_projections, agg, has_ti, pre_ti, next_synth_ti, g->Copy());
			agg.groups[i] = agg.OwnExpression(
			    std::make_unique<BoundColumnRefExpression>(b, "agg_pre", "grp_" + std::to_string(i), lt));
		}
		for (Expression* expr : agg.expressions) {
			auto* ba = dynamic_cast<BoundAggregateExpression*>(expr);
			if (ba == nullptr) {
				continue;
			}
			std::unique_ptr<Expression> orig_filter =
			    ba->filter_expr != nullptr ? ba->filter_expr->Copy() : nullptr;
			if (ba->filter_expr != nullptr && ba->filter_expr->type != ExpressionType::BOUND_COLUMN_REF) {
				const core::LogicalType lt = ba->filter_expr->return_type;
				const ColumnBinding b = InternPhysicalPreProjection(
				    agg.pre_projections, agg, has_ti, pre_ti, next_synth_ti, ba->filter_expr->Copy());
				ba->filter_expr = std::make_unique<BoundColumnRefExpression>(b, "agg_pre", "filter", lt);
			}
			for (auto& ch : ba->children) {
				if (ch != nullptr && ch->type != ExpressionType::BOUND_COLUMN_REF) {
					const core::LogicalType lt = ch->return_type;
					auto wrapped = wrap_with_filter(orig_filter.get(), ch->Copy());
					const ColumnBinding b = InternPhysicalPreProjection(
					    agg.pre_projections, agg, has_ti, pre_ti, next_synth_ti, std::move(wrapped));
					ch = std::make_unique<BoundColumnRefExpression>(b, "agg_pre", "arg", lt);
				}
			}
			for (auto& ok : ba->order_by) {
				if (ok.expr != nullptr && ok.expr->type != ExpressionType::BOUND_COLUMN_REF) {
					const core::LogicalType lt = ok.expr->return_type;
					auto wrapped = wrap_with_filter(orig_filter.get(), ok.expr->Copy());
					const ColumnBinding b = InternPhysicalPreProjection(
					    agg.pre_projections, agg, has_ti, pre_ti, next_synth_ti, std::move(wrapped));
					ok.expr = std::make_unique<BoundColumnRefExpression>(b, "agg_pre", "ord", lt);
				}
			}
		}
	} else if (op.type == PhysicalOperatorType::WINDOW) {
		auto& win = static_cast<PhysicalWindow&>(op);
		bool has_ti = false;
		TableIndex pre_ti{0};
		auto rewrite_slot = [&](Expression*& slot) {
			if (slot == nullptr || slot->type == ExpressionType::BOUND_COLUMN_REF) {
				return;
			}
			const core::LogicalType lt = slot->return_type;
			const ColumnBinding b = InternPhysicalPreProjection(
			    win.pre_projections, win, has_ti, pre_ti, next_synth_ti, slot->Copy());
			slot = win.OwnExpression(
			    std::make_unique<BoundColumnRefExpression>(b, "win_pre", "in", lt));
		};
		for (Expression*& p : win.partitions) {
			rewrite_slot(p);
		}
		for (Expression*& o : win.orders) {
			rewrite_slot(o);
		}
		for (auto& we : win.window_exprs) {
			std::unique_ptr<Expression> orig_filter =
			    we.filter_expr != nullptr ? we.filter_expr->Copy() : nullptr;
			if (we.filter_expr != nullptr) {
				rewrite_slot(we.filter_expr);
			}
			const std::string& fn = we.function_name;
			const bool is_lag_lead =
			    we.kind == WindowFunctionKind::LAG ||
			    we.kind == WindowFunctionKind::LEAD ||
			    (we.kind == WindowFunctionKind::UNKNOWN && (fn == "lag" || fn == "lead"));
			const bool is_nth_val =
			    we.kind == WindowFunctionKind::NTH_VALUE ||
			    (we.kind == WindowFunctionKind::UNKNOWN && fn == "nth_value");
			const bool is_single_arg_nav =
			    we.kind == WindowFunctionKind::FIRST_VALUE ||
			    we.kind == WindowFunctionKind::LAST_VALUE ||
			    we.kind == WindowFunctionKind::NTILE ||
			    (we.kind == WindowFunctionKind::UNKNOWN &&
			     (fn == "first_value" || fn == "last_value" || fn == "ntile"));
			const bool is_no_arg_rank =
			    we.kind == WindowFunctionKind::ROW_NUMBER ||
			    we.kind == WindowFunctionKind::RANK ||
			    we.kind == WindowFunctionKind::DENSE_RANK ||
			    we.kind == WindowFunctionKind::COUNT_STAR ||
			    we.kind == WindowFunctionKind::PERCENT_RANK ||
			    we.kind == WindowFunctionKind::CUME_DIST;
			if (is_lag_lead) {
				if (!we.args.empty()) {
					rewrite_slot(we.args[0]);
				}
				if (we.args.size() >= 3) {
					rewrite_slot(we.args[2]);
				}
			} else if (is_nth_val) {
				if (we.args.size() >= 1) {
					rewrite_slot(we.args[0]);
				}
				if (we.args.size() >= 2) {
					rewrite_slot(we.args[1]);
				}
			} else if (is_single_arg_nav) {
				if (!we.args.empty()) {
					rewrite_slot(we.args[0]);
				}
			} else if (!is_no_arg_rank &&
			           (we.kind == WindowFunctionKind::SUM ||
			            we.kind == WindowFunctionKind::COUNT ||
			            we.kind == WindowFunctionKind::AVG ||
			            we.kind == WindowFunctionKind::MIN ||
			            we.kind == WindowFunctionKind::MAX ||
			            fn == "sum" || fn == "count" || fn == "avg" || fn == "min" || fn == "max" ||
			            (we.kind == WindowFunctionKind::UNKNOWN && !we.args.empty()))) {
				for (Expression*& arg : we.args) {
					if (arg != nullptr && arg->type != ExpressionType::BOUND_COLUMN_REF) {
						if (orig_filter != nullptr && arg->type != ExpressionType::BOUND_CONSTANT) {
							const core::LogicalType lt = arg->return_type;
							auto wrapped = wrap_with_filter(orig_filter.get(), arg->Copy());
							const ColumnBinding b = InternPhysicalPreProjection(
							    win.pre_projections, win, has_ti, pre_ti, next_synth_ti, std::move(wrapped));
							arg = win.OwnExpression(
							    std::make_unique<BoundColumnRefExpression>(b, "win_pre", "in", lt));
						} else {
							rewrite_slot(arg);
						}
					}
				}
			}
		}
	}
}

void CollectDelimOuterBindingsForTarget(const PhysicalOperator* sub,
                                        TableIndex delim_index,
                                        std::vector<ColumnBinding>& out) {
	if (sub == nullptr) {
		return;
	}
	if (sub->type == PhysicalOperatorType::DELIM_SCAN) {
		const auto* ds = static_cast<const PhysicalDelimScan*>(sub);
		if (ds->delim_index.has_value() && *ds->delim_index == delim_index) {
			const auto& bindings = (ds->delim_outer_bindings.size() == ds->correlated_columns.size())
			    ? ds->delim_outer_bindings
			    : ds->correlated_columns;
			for (const auto& b : bindings) {
				AppendUniqueBinding(b, out);
			}
		}
	}
	for (const auto& ch : sub->children) {
		CollectDelimOuterBindingsForTarget(ch.get(), delim_index, out);
	}
}

void PrunePhysicalPlanColumns(PhysicalOperator& op,
                              const std::vector<ColumnBinding>* required_from_parent) {
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			auto& scan = static_cast<PhysicalTableScan&>(op);
			if (scan.emit_rowref || required_from_parent == nullptr || scan.projected_columns.empty()) {
				return;
			}
			std::vector<ProjectionIndex> kept_proj;
			std::vector<OutputColumn> kept_outputs;
			for (size_t i = 0; i < scan.projected_columns.size(); ++i) {
				const ColumnBinding b{scan.table_index, scan.projected_columns[i]};
				if (ContainsBinding(*required_from_parent, b)) {
					kept_proj.push_back(scan.projected_columns[i]);
					if (i < scan.outputs.size()) {
						kept_outputs.push_back(scan.outputs[i]);
					}
				}
			}
			if (kept_proj.empty()) {
				auto storage_width_rank = [](const core::LogicalType& lt) noexcept -> int {
					switch (lt.StoragePhysicalType()) {
						case core::PhysicalType::BOOL:
						case core::PhysicalType::INT8:    return 1;
						case core::PhysicalType::INT16:   return 2;
						case core::PhysicalType::INT32:
						case core::PhysicalType::UINT32:
						case core::PhysicalType::FLOAT32: return 4;
						case core::PhysicalType::INT64:
						case core::PhysicalType::FLOAT64: return 8;
						case core::PhysicalType::INT128:  return 16;
						case core::PhysicalType::STRING:  return 1000;
						default:                          return 500;
					}
				};
				size_t best_idx = 0;
				if (scan.outputs.size() == scan.projected_columns.size()) {
					int best_rank = storage_width_rank(scan.outputs[0].logical_type);
					for (size_t i = 1; i < scan.outputs.size(); ++i) {
						const int r = storage_width_rank(scan.outputs[i].logical_type);
						if (r < best_rank) {
							best_rank = r;
							best_idx = i;
						}
					}
				}
				kept_proj.push_back(scan.projected_columns[best_idx]);
				if (best_idx < scan.outputs.size()) {
					kept_outputs.push_back(scan.outputs[best_idx]);
				}
			}
			if (kept_proj.size() == kept_outputs.size()) {
				scan.projected_columns = std::move(kept_proj);
				scan.outputs = std::move(kept_outputs);
			}
			return;
		}
		case PhysicalOperatorType::VALUES_SCAN: {
			auto& scan = static_cast<PhysicalValuesScan&>(op);
			if (required_from_parent == nullptr || scan.outputs.empty()) {
				return;
			}
			std::vector<ProjectionIndex> kept_proj;
			std::vector<OutputColumn> kept_outputs;
			for (const auto& oc : scan.outputs) {
				if (ContainsBinding(*required_from_parent, oc.binding)) {
					kept_proj.push_back(oc.binding.column_index);
					kept_outputs.push_back(oc);
				}
			}
			if (kept_outputs.empty()) {
				kept_proj.push_back(scan.outputs[0].binding.column_index);
				kept_outputs.push_back(scan.outputs[0]);
			}
			scan.projected_columns = std::move(kept_proj);
			scan.outputs = std::move(kept_outputs);
			return;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::CTE_SCAN:
			return;
		case PhysicalOperatorType::PROJECTION: {
			auto& proj = static_cast<PhysicalProjection&>(op);
			if (proj.children.size() != 1 || proj.children[0] == nullptr ||
			    proj.select_list.size() != proj.outputs.size()) {
				return;
			}
			std::vector<Expression*> kept_selects;
			std::vector<OutputColumn> kept_outputs;
			std::set<size_t> remapped_pinned;
			bool preserve_existing_pinned = false;
			auto keep_for_side_effect = [&](size_t idx, const Expression* e) -> bool {
				if (!proj.guards.preserve_throwing_expressions) {
					return false;
				}
				if (proj.guards.IsPinned(idx)) {
					return true;
				}
				return e != nullptr &&
				       e->type != ExpressionType::BOUND_CONSTANT &&
				       !core::IsGuaranteedNonThrowingExpr(
				           e, /*allow_window_ref=*/true, /*allow_single_table_i16_sum_i64=*/false);
			};
			auto push_kept_index = [&](size_t idx) {
				if (proj.guards.IsPinned(idx)) {
					remapped_pinned.insert(kept_selects.size());
				}
				kept_selects.push_back(proj.select_list[idx]);
				kept_outputs.push_back(proj.outputs[idx]);
			};
			if (required_from_parent == nullptr || required_from_parent->empty()) {
				if (required_from_parent != nullptr && required_from_parent->empty() && !proj.select_list.empty()) {
					if (proj.guards.preserve_throwing_expressions) {
						for (size_t i = 0; i < proj.select_list.size(); ++i) {
							if (keep_for_side_effect(i, proj.select_list[i])) {
								push_kept_index(i);
							}
						}
					}
					if (kept_selects.empty()) {
						push_kept_index(0);
					}
				} else {
					kept_selects = proj.select_list;
					kept_outputs = proj.outputs;
					preserve_existing_pinned = true;
				}
			} else {
				for (size_t i = 0; i < proj.select_list.size(); ++i) {
					if (ContainsBinding(*required_from_parent, proj.outputs[i].binding) ||
					    keep_for_side_effect(i, proj.select_list[i])) {
						push_kept_index(i);
					}
				}
				if (kept_selects.empty() && !proj.select_list.empty()) {
					push_kept_index(0);
				}
			}
			if (!preserve_existing_pinned) {
				proj.guards.pinned_expression_indices = std::move(remapped_pinned);
			}
			std::vector<ColumnBinding> child_required;
			for (const Expression* e : kept_selects) {
				CollectExprColumnBindings(e, child_required);
			}
			PrunePhysicalPlanColumns(*proj.children[0], &child_required);
			proj.select_list = std::move(kept_selects);
			proj.outputs = std::move(kept_outputs);
			return;
		}
		case PhysicalOperatorType::FILTER: {
			auto& flt = static_cast<PhysicalFilter&>(op);
			if (flt.children.size() != 1 || flt.children[0] == nullptr) {
				return;
			}
			if (required_from_parent == nullptr) {
				PrunePhysicalPlanColumns(*flt.children[0], nullptr);
			} else {
				std::vector<ColumnBinding> child_req = *required_from_parent;
				for (const Expression* e : flt.expressions) {
					CollectExprColumnBindings(e, child_req);
				}
				PrunePhysicalPlanColumns(*flt.children[0], &child_req);
			}
			CopyOutputs(flt, *flt.children[0]);
			return;
		}
		case PhysicalOperatorType::ORDER_BY: {
			auto& ord = static_cast<PhysicalOrderBy&>(op);
			if (ord.children.size() != 1 || ord.children[0] == nullptr) {
				return;
			}
			if (required_from_parent == nullptr) {
				PrunePhysicalPlanColumns(*ord.children[0], nullptr);
			} else {
				std::vector<ColumnBinding> child_req = *required_from_parent;
				for (const Expression* e : ord.orders) {
					CollectExprColumnBindings(e, child_req);
				}
				PrunePhysicalPlanColumns(*ord.children[0], &child_req);
			}
			CopyOutputs(ord, *ord.children[0]);
			return;
		}
		case PhysicalOperatorType::HEAP_FETCH: {
			auto& hf = static_cast<PhysicalHeapFetch&>(op);
			if (hf.children.size() != 1 || hf.children[0] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> child_req;
			AppendUniqueBinding(hf.rowref_binding, child_req);
			for (const auto& oc : hf.outputs) {
				bool is_fetched = false;
				if (oc.binding.table_index == hf.table_index) {
					for (const auto& fc : hf.fetch_columns) {
						if (fc.index == oc.binding.column_index.index) {
							is_fetched = true;
							break;
						}
					}
				}
				if (!is_fetched) {
					AppendUniqueBinding(oc.binding, child_req);
				}
			}
			PrunePhysicalPlanColumns(*hf.children[0], &child_req);
			return;
		}
		case PhysicalOperatorType::TOP_N: {
			auto& tn = static_cast<PhysicalTopN&>(op);
			if (tn.children.size() != 1 || tn.children[0] == nullptr) {
				return;
			}
			if (required_from_parent == nullptr) {
				PrunePhysicalPlanColumns(*tn.children[0], nullptr);
			} else {
				std::vector<ColumnBinding> child_req = *required_from_parent;
				for (const Expression* e : tn.orders) {
					CollectExprColumnBindings(e, child_req);
				}
				for (const auto& pp : tn.pre_projections) {
					CollectExprColumnBindings(pp.expr, child_req);
				}
				PrunePhysicalPlanColumns(*tn.children[0], &child_req);
			}
			CopyOutputs(tn, *tn.children[0]);
			return;
		}
		case PhysicalOperatorType::RANGE_JOIN: {
			auto& rj = static_cast<PhysicalRangeJoin&>(op);
			if (rj.children.size() != 2 || rj.children[0] == nullptr || rj.children[1] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> cond_req;
			for (const auto& rp : rj.range_preds) {
				CollectExprColumnBindings(rp.probe_expr, cond_req);
				CollectExprColumnBindings(rp.build_expr, cond_req);
			}
			for (const Expression* e : rj.residual_filters) {
				CollectExprColumnBindings(e, cond_req);
			}
			std::vector<ColumnBinding> left_req = cond_req;
			std::vector<ColumnBinding> right_req = cond_req;
			if (required_from_parent != nullptr && !required_from_parent->empty()) {
				for (const auto& r : *required_from_parent) {
					AppendUniqueBinding(r, left_req);
					AppendUniqueBinding(r, right_req);
				}
			} else {
				for (const auto& oc : rj.outputs) {
					AppendUniqueBinding(oc.binding, left_req);
					AppendUniqueBinding(oc.binding, right_req);
				}
			}
			if (rj.delim_join) {
				for (const auto& corr : rj.correlated_columns) {
					AppendUniqueBinding(corr, left_req);
				}
				if (rj.delim_index.has_value()) {
					CollectDelimOuterBindingsForTarget(rj.children[1].get(), *rj.delim_index, left_req);
				}
			}
			PrunePhysicalPlanColumns(*rj.children[0], left_req.empty() ? nullptr : &left_req);
			PrunePhysicalPlanColumns(*rj.children[1], right_req.empty() ? nullptr : &right_req);
			std::vector<OutputColumn> avail = rj.children[0]->outputs;
			avail.insert(avail.end(), rj.children[1]->outputs.begin(), rj.children[1]->outputs.end());
			if (required_from_parent == nullptr) {
				rj.outputs = std::move(avail);
			} else {
				std::vector<OutputColumn> filtered;
				for (const auto& req : *required_from_parent) {
					for (const auto& oc : avail) {
						if (BindingEquals(oc.binding, req) && !OutputBindingVisible(oc.binding, filtered)) {
							filtered.push_back(oc);
							break;
						}
					}
				}
				rj.outputs = filtered.empty() ? std::move(avail) : std::move(filtered);
			}
			return;
		}
		case PhysicalOperatorType::LIMIT: {
			if (op.children.size() != 1 || op.children[0] == nullptr) {
				return;
			}
			PrunePhysicalPlanColumns(*op.children[0], required_from_parent);
			CopyOutputs(op, *op.children[0]);
			return;
		}
		case PhysicalOperatorType::EXPAND_ROWS: {
			auto& exp = static_cast<PhysicalExpandRows&>(op);
			if (exp.children.size() != 1 || exp.children[0] == nullptr) {
				return;
			}
			if (required_from_parent == nullptr) {
				PrunePhysicalPlanColumns(*exp.children[0], nullptr);
			} else {
				std::vector<ColumnBinding> child_req = *required_from_parent;
				CollectExprColumnBindings(exp.repeat_count, child_req);
				PrunePhysicalPlanColumns(*exp.children[0], &child_req);
			}
			CopyOutputs(exp, *exp.children[0]);
			return;
		}
		case PhysicalOperatorType::HASH_GROUP_BY: {
			auto& agg = static_cast<PhysicalHashAggregate&>(op);
			if (agg.children.size() != 1 || agg.children[0] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> child_req;
			bool need_full = false;
			for (const Expression* g : agg.groups) {
				CollectExprColumnBindings(g, child_req);
			}
			for (const Expression* e : agg.expressions) {
				CollectExprColumnBindings(e, child_req);
				if (e != nullptr && e->type == ExpressionType::BOUND_AGGREGATE &&
				    static_cast<const BoundAggregateExpression*>(e)->is_distinct) {
					need_full = true;
				}
			}
			for (const auto& pp : agg.pre_projections) {
				CollectExprColumnBindings(pp.expr, child_req);
			}
			PrunePhysicalPlanColumns(*agg.children[0], need_full ? nullptr : &child_req);
			return;
		}
		case PhysicalOperatorType::DISTINCT: {
			auto& dist = static_cast<PhysicalDistinct&>(op);
			if (dist.children.size() != 1 || dist.children[0] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> child_req;
			for (const Expression* e : dist.expressions) {
				CollectExprColumnBindings(e, child_req);
			}
			for (const auto& oc : dist.outputs) {
				AppendUniqueBinding(oc.binding, child_req);
			}
			PrunePhysicalPlanColumns(*dist.children[0], child_req.empty() ? nullptr : &child_req);
			return;
		}
		case PhysicalOperatorType::SET_OPERATION: {
			for (auto& ch : op.children) {
				if (ch != nullptr) {
					PrunePhysicalPlanColumns(*ch, nullptr);
				}
			}
			return;
		}
		case PhysicalOperatorType::WINDOW: {
			auto& win = static_cast<PhysicalWindow&>(op);
			if (win.children.size() != 1 || win.children[0] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> pass_through_req;
			if (required_from_parent != nullptr) {
				for (const auto& req : *required_from_parent) {
					if (req.table_index != win.table_index) {
						AppendUniqueBinding(req, pass_through_req);
					}
				}
			} else {
				for (const auto& oc : win.children[0]->outputs) {
					AppendUniqueBinding(oc.binding, pass_through_req);
				}
			}
			std::vector<ColumnBinding> child_req = pass_through_req;
			for (const Expression* p : win.partitions) {
				CollectExprColumnBindings(p, child_req);
			}
			for (const Expression* o : win.orders) {
				CollectExprColumnBindings(o, child_req);
			}
			for (const auto& we : win.window_exprs) {
				for (const Expression* a : we.args) {
					CollectExprColumnBindings(a, child_req);
				}
				CollectExprColumnBindings(we.filter_expr, child_req);
			}
			for (const auto& pp : win.pre_projections) {
				CollectExprColumnBindings(pp.expr, child_req);
			}
			PrunePhysicalPlanColumns(*win.children[0], &child_req);
			std::vector<OutputColumn> win_own_outputs;
			for (const auto& oc : win.outputs) {
				if (oc.binding.table_index == win.table_index) {
					win_own_outputs.push_back(oc);
				}
			}
			win.outputs.clear();
			if (required_from_parent == nullptr) {
				win.outputs = win.children[0]->outputs;
			} else {
				for (const auto& oc : win.children[0]->outputs) {
					if (ContainsBinding(pass_through_req, oc.binding)) {
						win.outputs.push_back(oc);
					}
				}
			}
			win.outputs.insert(win.outputs.end(), win_own_outputs.begin(), win_own_outputs.end());
			return;
		}
		case PhysicalOperatorType::MATERIALIZED_CTE: {
			auto& cte = static_cast<PhysicalMaterializedCTE&>(op);
			if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr) {
				return;
			}
			PrunePhysicalPlanColumns(*cte.children[0], cte.output_bindings.empty() ? nullptr : &cte.output_bindings);
			PrunePhysicalPlanColumns(*cte.children[1], required_from_parent);
			CopyOutputs(cte, *cte.children[1]);
			return;
		}
		case PhysicalOperatorType::RECURSIVE_CTE: {
			auto& rec = static_cast<PhysicalRecursiveCTE&>(op);
			if (rec.children.size() != 3 || rec.children[0] == nullptr ||
			    rec.children[1] == nullptr || rec.children[2] == nullptr) {
				return;
			}
			PrunePhysicalPlanColumns(*rec.children[0], rec.output_bindings.empty() ? nullptr : &rec.output_bindings);
			PrunePhysicalPlanColumns(*rec.children[1], rec.recursive_output_bindings.empty() ? nullptr : &rec.recursive_output_bindings);
			PrunePhysicalPlanColumns(*rec.children[2], required_from_parent);
			CopyOutputs(rec, *rec.children[2]);
			return;
		}
		case PhysicalOperatorType::CROSS_PRODUCT: {
			if (op.children.size() != 2 || op.children[0] == nullptr || op.children[1] == nullptr) {
				return;
			}
			std::vector<ColumnBinding> eff_req;
			if (required_from_parent != nullptr && !required_from_parent->empty()) {
				eff_req = *required_from_parent;
			} else {
				for (const auto& oc : op.outputs) {
					AppendUniqueBinding(oc.binding, eff_req);
				}
			}
			PrunePhysicalPlanColumns(*op.children[0], &eff_req);
			PrunePhysicalPlanColumns(*op.children[1], &eff_req);
			std::vector<OutputColumn> avail = op.children[0]->outputs;
			avail.insert(avail.end(), op.children[1]->outputs.begin(), op.children[1]->outputs.end());
			if (required_from_parent == nullptr) {
				op.outputs = std::move(avail);
			} else {
				std::vector<OutputColumn> filtered;
				for (const auto& req : *required_from_parent) {
					for (const auto& oc : avail) {
						if (BindingEquals(oc.binding, req) && !OutputBindingVisible(oc.binding, filtered)) {
							filtered.push_back(oc);
							break;
						}
					}
				}
				op.outputs = filtered.empty() ? std::move(avail) : std::move(filtered);
			}
			return;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			auto& join = static_cast<PhysicalHashJoin&>(op);
			if (join.children.size() != 2 || join.children[0] == nullptr || join.children[1] == nullptr) {
				return;
			}
			const bool semi_or_anti = (join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI);
			const bool mark_join = (join.join_type == JoinType::MARK);
			const bool has_valid_mark = mark_join && join.mark_index.has_value();
			const bool scalar_delim = (join.delim_join && join.join_type == JoinType::SINGLE);
			const ColumnBinding mark_ref{has_valid_mark ? *join.mark_index : TableIndex{static_cast<size_t>(-1)}, ProjectionIndex{0}};
			bool had_mark_output = false;
			if (has_valid_mark) {
				for (const auto& oc : join.outputs) {
					if (BindingEquals(oc.binding, mark_ref)) {
						had_mark_output = true;
						break;
					}
				}
			}
			const bool mark_requested = has_valid_mark &&
			    !join.mark_inverted &&
			    (required_from_parent == nullptr
			        ? had_mark_output
			        : ContainsBinding(*required_from_parent, mark_ref));

			const bool left_matches = semi_or_anti && OutputBindingListsMatch(join.outputs, join.children[0]->outputs);
			const bool right_matches = semi_or_anti && OutputBindingListsMatch(join.outputs, join.children[1]->outputs);
			const size_t left_req_cnt = semi_or_anti ? CountOutputMatches(join.children[0].get(), required_from_parent) : 0;
			const size_t right_req_cnt = semi_or_anti ? CountOutputMatches(join.children[1].get(), required_from_parent) : 0;
			const bool use_req_side = semi_or_anti && (left_req_cnt != right_req_cnt) && (left_req_cnt > 0 || right_req_cnt > 0);
			const bool use_join_side = semi_or_anti && join.join_type == JoinType::SEMI && (left_matches != right_matches);
			const bool right_output_semi = semi_or_anti &&
			    (use_req_side ? (right_req_cnt > left_req_cnt) : (use_join_side ? right_matches : false));

			std::vector<ColumnBinding> cond_req;
			for (const Expression* e : join.conditions) {
				CollectExprColumnBindings(e, cond_req);
			}
			std::vector<ColumnBinding> left_req = cond_req;
			std::vector<ColumnBinding> right_req = cond_req;
			for (const auto& kp : join.left_key_projections) {
				CollectExprColumnBindings(kp.expr, left_req);
			}
			for (const auto& kp : join.right_key_projections) {
				CollectExprColumnBindings(kp.expr, right_req);
			}
			std::vector<ColumnBinding> eff_req;
			if (required_from_parent != nullptr && !required_from_parent->empty()) {
				eff_req = *required_from_parent;
			} else {
				for (const auto& oc : join.outputs) {
					AppendUniqueBinding(oc.binding, eff_req);
				}
			}
			if (!semi_or_anti && !mark_join) {
				for (const auto& r : eff_req) {
					AppendUniqueBinding(r, left_req);
					AppendUniqueBinding(r, right_req);
				}
			} else if (semi_or_anti) {
				auto& target_req = right_output_semi ? right_req : left_req;
				for (const auto& r : eff_req) {
					AppendUniqueBinding(r, target_req);
				}
			} else if (mark_join) {
				for (const auto& r : eff_req) {
					if (!has_valid_mark || !BindingEquals(r, mark_ref)) {
						AppendUniqueBinding(r, left_req);
					}
				}
				if (required_from_parent == nullptr) {
					for (const auto& oc : join.children[0]->outputs) {
						AppendUniqueBinding(oc.binding, left_req);
					}
				}
			}
			if (join.delim_join) {
				for (const auto& corr : join.correlated_columns) {
					AppendUniqueBinding(corr, left_req);
				}
				if (join.delim_index.has_value()) {
					CollectDelimOuterBindingsForTarget(join.children[1].get(), *join.delim_index, left_req);
				}
			}
			if (!semi_or_anti && !mark_join && required_from_parent == nullptr) {
				for (const auto& oc : join.children[0]->outputs) {
					AppendUniqueBinding(oc.binding, left_req);
				}
				for (const auto& oc : join.children[1]->outputs) {
					AppendUniqueBinding(oc.binding, right_req);
				}
			}
			const bool scalar_child =
			    IsScalarSubplanNode(join.children[0].get()) || IsScalarSubplanNode(join.children[1].get());
			PrunePhysicalPlanColumns(*join.children[0],
			    (scalar_child || left_req.empty()) ? nullptr : &left_req);
			PrunePhysicalPlanColumns(*join.children[1],
			    (scalar_child || right_req.empty()) ? nullptr : &right_req);

			if (semi_or_anti) {
				join.outputs = right_output_semi ? join.children[1]->outputs : join.children[0]->outputs;
			} else if (mark_join) {
				OutputColumn saved_mark{mark_ref, "mark", "mark", core::LogicalType::Boolean()};
				for (const auto& oc : join.outputs) {
					if (BindingEquals(oc.binding, mark_ref)) {
						saved_mark = oc;
						break;
					}
				}
				join.outputs = join.children[0]->outputs;
				if (mark_requested) {
					join.outputs.push_back(saved_mark);
				}
			} else if (scalar_delim) {
				join.outputs = join.children[0]->outputs;
				join.outputs.insert(join.outputs.end(),
				                    join.children[1]->outputs.begin(),
				                    join.children[1]->outputs.end());
			} else {
				std::vector<OutputColumn> avail = join.children[0]->outputs;
				avail.insert(avail.end(), join.children[1]->outputs.begin(), join.children[1]->outputs.end());
				if (required_from_parent == nullptr) {
					join.outputs = std::move(avail);
				} else {
					std::vector<OutputColumn> filtered;
					for (const auto& req : *required_from_parent) {
						for (const auto& oc : avail) {
							if (BindingEquals(oc.binding, req) && !OutputBindingVisible(oc.binding, filtered)) {
								filtered.push_back(oc);
								break;
							}
						}
					}
					join.outputs = filtered.empty() ? std::move(avail) : std::move(filtered);
				}
			}
			FinalizePhysicalHashJoinExecMode(join, semi_or_anti, right_output_semi);
			return;
		}
	}
}

}  // namespace

void CollectMaxPhysicalTableIndex(const PhysicalOperator &op, size_t &max_idx) {
	auto bump = [&](TableIndex ti) {
		if (ti.index != static_cast<size_t>(-1) && ti.index > max_idx) {
			max_idx = ti.index;
		}
	};
	for (const auto &oc : op.outputs) {
		bump(oc.binding.table_index);
	}
	switch (op.type) {
		case PhysicalOperatorType::TABLE_SCAN: {
			const auto &scan = static_cast<const PhysicalTableScan &>(op);
			bump(scan.table_index);
			if (scan.emit_rowref) {
				bump(scan.rowref_binding.table_index);
			}
			break;
		}
		case PhysicalOperatorType::HEAP_FETCH: {
			const auto &hf = static_cast<const PhysicalHeapFetch &>(op);
			bump(hf.table_index);
			bump(hf.rowref_binding.table_index);
			break;
		}
		case PhysicalOperatorType::TOP_N: {
			const auto &tn = static_cast<const PhysicalTopN &>(op);
			for (const auto &pp : tn.pre_projections) {
				bump(pp.binding.table_index);
			}
			break;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
			bump(static_cast<const PhysicalDummyScan &>(op).table_index);
			break;
		case PhysicalOperatorType::VALUES_SCAN:
			bump(static_cast<const PhysicalValuesScan &>(op).table_index);
			break;
		case PhysicalOperatorType::PROJECTION:
			bump(static_cast<const PhysicalProjection &>(op).table_index);
			break;
		case PhysicalOperatorType::SET_OPERATION:
			bump(static_cast<const PhysicalSetOperation &>(op).table_index);
			break;
		case PhysicalOperatorType::WINDOW: {
			const auto &win = static_cast<const PhysicalWindow &>(op);
			bump(win.table_index);
			for (const auto &pp : win.pre_projections) {
				bump(pp.binding.table_index);
			}
			break;
		}
		case PhysicalOperatorType::HASH_JOIN: {
			const auto &hj = static_cast<const PhysicalHashJoin &>(op);
			if (hj.mark_index.has_value()) {
				bump(*hj.mark_index);
			}
			for (const auto &kp : hj.left_key_projections) {
				bump(kp.binding.table_index);
			}
			for (const auto &kp : hj.right_key_projections) {
				bump(kp.binding.table_index);
			}
			break;
		}
		case PhysicalOperatorType::DELIM_SCAN:
			bump(static_cast<const PhysicalDelimScan &>(op).table_index);
			break;
		case PhysicalOperatorType::MATERIALIZED_CTE:
			bump(static_cast<const PhysicalMaterializedCTE &>(op).table_index);
			break;
		case PhysicalOperatorType::RECURSIVE_CTE: {
			const auto &rc = static_cast<const PhysicalRecursiveCTE &>(op);
			bump(rc.table_index);
			bump(rc.working_table_index);
			break;
		}
		case PhysicalOperatorType::CTE_SCAN:
			bump(static_cast<const PhysicalCTEScan &>(op).table_index);
			break;
		case PhysicalOperatorType::HASH_GROUP_BY: {
			const auto &agg = static_cast<const PhysicalHashAggregate &>(op);
			bump(agg.group_index);
			bump(agg.aggregate_index);
			for (const auto &pp : agg.pre_projections) {
				bump(pp.binding.table_index);
			}
			break;
		}
		default:
			break;
	}
	for (const auto &ch : op.children) {
		if (ch != nullptr) {
			CollectMaxPhysicalTableIndex(*ch, max_idx);
		}
	}
}

void NormalizePhysicalPlan(PhysicalOperator &root, bool prune_columns) {
	size_t max_ti = 0;
	CollectMaxPhysicalTableIndex(root, max_ti);
	size_t next_synth_ti = max_ti + 1;
	NormalizePhysicalHashJoinKeysTree(root, next_synth_ti);
	NormalizePhysicalPreProjectionsTree(root, next_synth_ti);
	if (prune_columns) {
		PrunePhysicalPlanColumns(root, nullptr);
	}
}

void PrunePhysicalColumns(PhysicalOperator &root) {
	PrunePhysicalPlanColumns(root, nullptr);
}

}  // namespace yaap
