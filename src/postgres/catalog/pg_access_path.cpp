extern "C" {
#include "postgres.h"
#include "access/amapi.h"
#include "access/genam.h"
#include "access/htup_details.h"
#include "access/relation.h"
#include "access/skey.h"
#include "access/stratnum.h"
#include "catalog/pg_am_d.h"
#include "catalog/pg_attribute.h"
#include "catalog/pg_class.h"
#include "catalog/pg_collation_d.h"
#include "catalog/pg_index.h"
#include "catalog/pg_statistic.h"
#include "catalog/pg_type_d.h"
#include "optimizer/plancat.h"
#include "storage/bufmgr.h"
#include "utils/lsyscache.h"
#include "utils/rel.h"
#include "utils/syscache.h"
}

#include "postgres/catalog/pg_access_path.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"
#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/functions/function_binder.hpp"
#include "postgres/types/pg_edge_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap::postgres {

namespace {

class ScopedIndexRelation {
public:
	ScopedIndexRelation() = default;
	ScopedIndexRelation(Oid index_oid, LOCKMODE lockmode) : lockmode_(lockmode)
	{
		if (OidIsValid(index_oid))
			rel_ = InvokePgKernelCall([&]() { return index_open(index_oid, lockmode); });
	}

	ScopedIndexRelation(const ScopedIndexRelation &) = delete;
	ScopedIndexRelation &operator=(const ScopedIndexRelation &) = delete;

	ScopedIndexRelation(ScopedIndexRelation &&other) noexcept
		: rel_(other.rel_), lockmode_(other.lockmode_)
	{
		other.rel_ = nullptr;
	}

	~ScopedIndexRelation() noexcept
	{
		Close();
	}

	void Close() noexcept
	{
		if (rel_ != nullptr)
		{
			Relation r = rel_;
			LOCKMODE lm = lockmode_;
			rel_ = nullptr;
			index_close(r, lm);
		}
	}

	Relation get() const noexcept { return rel_; }
	explicit operator bool() const noexcept { return rel_ != nullptr; }

private:
	Relation rel_ = nullptr;
	LOCKMODE lockmode_ = AccessShareLock;
};

struct PgIndexAttrMeta {
	uint16_t table_col_idx = 0; /* 0-based parent/table column index */
	bool     can_return = false;
};

struct PgIndexKeyMeta {
	uint16_t table_col_idx = 0;
	Oid      opfamily = InvalidOid;
	Oid      opcintype = InvalidOid;
	Oid      collation = InvalidOid;
	int16    indoption = 0;
};

struct PgIndexCandidate {
	uint32_t                     index_oid = 0;
	std::string                  index_name;
	std::vector<uint32_t>        partition_index_oids;
	bool                         is_unique = false;
	bool                         am_can_order = false;
	bool                         am_can_backward = false;
	bool                         am_can_parallel = false;
	bool                         am_has_gettuple = false;
	bool                         am_has_getbitmap = false;
	bool                         am_search_array = false;
	bool                         am_search_nulls = false;
	uint32_t                     index_pages = 1;
	std::vector<PgIndexKeyMeta>  keys;
	std::vector<PgIndexAttrMeta> all_attrs; /* size == indnatts (keys + INCLUDE columns) */
};

struct ColumnPhysicalMeta {
	Oid    type_oid = InvalidOid;
	int32  typmod = -1;
	Oid    collation_oid = InvalidOid;
	bool   not_null = false;
	bool   dropped_or_virtual = false;
	double correlation = 0.0;
};

bool
ExtractSingleIndexCandidate(Relation idx_rel,
							const std::vector<int32_t> *leaf_to_parent_col,
							size_t num_parent_cols,
							PgIndexCandidate &out)
{
	if (idx_rel == nullptr || idx_rel->rd_rel == nullptr || idx_rel->rd_index == nullptr)
		return false;
	if (idx_rel->rd_rel->relam != BTREE_AM_OID)
		return false;

	Form_pg_index idx_form = idx_rel->rd_index;
	if (!idx_form->indisvalid || !idx_form->indisready || !idx_form->indislive)
		return false;

	/* Exclude partial indexes and expression indexes. */
	const bool has_pred_or_expr = InvokePgKernelCall([&]() {
		return RelationGetIndexPredicate(idx_rel) != NIL ||
			   RelationGetIndexExpressions(idx_rel) != NIL;
	});
	if (has_pred_or_expr)
		return false;

	IndexAmRoutine *am = idx_rel->rd_indam;
	if (am == nullptr || (am->amgettuple == nullptr && am->amgetbitmap == nullptr))
		return false;

	const int nkeys = idx_form->indnkeyatts;
	const int natts = idx_form->indnatts;
	if (nkeys <= 0 || natts < nkeys || natts > INDEX_MAX_KEYS)
		return false;

	out = PgIndexCandidate{};
	out.index_oid = static_cast<uint32_t>(RelationGetRelid(idx_rel));
	out.index_name = RelationGetRelationName(idx_rel);
	out.is_unique = idx_form->indisunique;
	out.am_can_order = am->amcanorder;
	out.am_can_backward = am->amcanbackward;
	out.am_can_parallel = am->amcanparallel;
	out.am_has_gettuple = (am->amgettuple != nullptr);
	out.am_has_getbitmap = (am->amgetbitmap != nullptr);
	out.am_search_array = am->amsearcharray;
	out.am_search_nulls = am->amsearchnulls;
	out.index_pages = std::max<uint32_t>(
		1u,
		static_cast<uint32_t>(InvokePgKernelCall([&]() { return RelationGetNumberOfBlocks(idx_rel); })));

	out.keys.reserve(static_cast<size_t>(nkeys));
	out.all_attrs.reserve(static_cast<size_t>(natts));

	for (int a = 0; a < natts; ++a)
	{
		const AttrNumber raw_attno = idx_form->indkey.values[a];
		if (raw_attno <= 0)
			return false;

		uint16_t parent_col_idx = 0;
		if (leaf_to_parent_col != nullptr)
		{
			if (static_cast<size_t>(raw_attno) >= leaf_to_parent_col->size() ||
				(*leaf_to_parent_col)[static_cast<size_t>(raw_attno)] < 0)
				return false;
			parent_col_idx = static_cast<uint16_t>((*leaf_to_parent_col)[static_cast<size_t>(raw_attno)]);
		}
		else
		{
			parent_col_idx = static_cast<uint16_t>(raw_attno - 1);
		}
		if (parent_col_idx >= num_parent_cols)
			return false;

		const bool can_ret = InvokePgKernelCall([&]() {
			return index_can_return(idx_rel, a + 1);
		});
		out.all_attrs.push_back(PgIndexAttrMeta{parent_col_idx, can_ret});

		if (a < nkeys)
		{
			PgIndexKeyMeta km{};
			km.table_col_idx = parent_col_idx;
			km.opfamily = idx_rel->rd_opfamily[a];
			km.opcintype = idx_rel->rd_opcintype[a];
			km.collation = (idx_rel->rd_indcollation != nullptr)
				? idx_rel->rd_indcollation[a]
				: InvalidOid;
			km.indoption = (idx_rel->rd_indoption != nullptr)
				? idx_rel->rd_indoption[a]
				: 0;
			out.keys.push_back(km);
		}
	}
	return true;
}

bool
IndexCandidatesCompatibleAcrossPartitions(const PgIndexCandidate &a, const PgIndexCandidate &b)
{
	if (a.keys.size() != b.keys.size() ||
		a.all_attrs.size() != b.all_attrs.size() ||
		a.am_has_gettuple != b.am_has_gettuple ||
		a.am_has_getbitmap != b.am_has_getbitmap ||
		a.am_search_array != b.am_search_array ||
		a.am_search_nulls != b.am_search_nulls)
		return false;

	for (size_t k = 0; k < a.keys.size(); ++k)
	{
		if (a.keys[k].table_col_idx != b.keys[k].table_col_idx ||
			a.keys[k].opfamily != b.keys[k].opfamily ||
			a.keys[k].opcintype != b.keys[k].opcintype ||
			a.keys[k].collation != b.keys[k].collation ||
			a.keys[k].indoption != b.keys[k].indoption)
			return false;
	}
	for (size_t i = 0; i < a.all_attrs.size(); ++i)
	{
		if (a.all_attrs[i].table_col_idx != b.all_attrs[i].table_col_idx ||
			a.all_attrs[i].can_return != b.all_attrs[i].can_return)
			return false;
	}
	return true;
}

double
LookupColumnCorrelation(Oid relid, AttrNumber attno, bool inh)
{
	ScopedSysCacheTuple tup = ScopedSysCacheTuple::Search3(
		STATRELATTINH,
		ObjectIdGetDatum(relid),
		Int16GetDatum(attno),
		BoolGetDatum(inh));
	if (!tup.valid())
		return 0.0;

	AttStatsSlot slot{};
	if (!InvokePgKernelCall([&]() {
			return get_attstatsslot(&slot, tup.get(), STATISTIC_KIND_CORRELATION, InvalidOid, ATTSTATSSLOT_NUMBERS);
		}))
		return 0.0;

	double corr = (slot.nnumbers > 0 && slot.numbers != nullptr) ? slot.numbers[0] : 0.0;
	InvokePgKernelCall([&]() { free_attstatsslot(&slot); });
	if (!std::isfinite(corr))
		return 0.0;
	return std::clamp(corr, -1.0, 1.0);
}

bool
IsIndexScalarOperand(const yaap::Expression *expr) noexcept
{
	if (expr == nullptr)
		return false;
	if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
		return !static_cast<const yaap::BoundConstantExpression *>(expr)->IsNull();
	if (expr->type == yaap::ExpressionType::BOUND_PARAM)
		return static_cast<const yaap::BoundParamExpression *>(expr)->IsExtern();
	return expr->type == yaap::ExpressionType::BOUND_SQL_VALUE;
}

Oid
ResolveScalarOperandPgTypeOid(const yaap::Expression *expr,
							  const yaap::core::TypeRegistry *type_registry) noexcept
{
	if (expr == nullptr)
		return InvalidOid;
	if (expr->type == yaap::ExpressionType::BOUND_PARAM)
		return static_cast<Oid>(static_cast<const yaap::BoundParamExpression *>(expr)->type_tag);
	if (expr->type == yaap::ExpressionType::BOUND_SQL_VALUE)
		return static_cast<Oid>(static_cast<const yaap::BoundSqlValueExpression *>(expr)->type_tag);
	if (type_registry != nullptr)
	{
		const PgColumnCodecSpec spec = BuildColumnCodecSpec(expr->return_type, *type_registry);
		if (OidIsValid(static_cast<Oid>(spec.host_type_tag)))
			return static_cast<Oid>(spec.host_type_tag);
	}
	return PgEdgeCodec::PgTypeOidForLogicalType(expr->return_type);
}

int32_t
ResolveScalarOperandTypmod(const yaap::Expression *expr) noexcept
{
	if (expr == nullptr)
		return -1;
	if (expr->type == yaap::ExpressionType::BOUND_PARAM)
		return static_cast<const yaap::BoundParamExpression *>(expr)->typmod;
	if (expr->type == yaap::ExpressionType::BOUND_SQL_VALUE)
		return static_cast<const yaap::BoundSqlValueExpression *>(expr)->typmod;
	return -1;
}

/* Only unwrap lossless widening integer casts or identical-type reinterpret casts
 * on the indexed column side; never unwrap bpchar->text or narrowing casts. */
const yaap::BoundColumnRefExpression *
ExtractIndexableColumnRef(const yaap::Expression *expr, yaap::TableIndex table_index) noexcept
{
	while (expr != nullptr)
	{
		if (expr->type == yaap::ExpressionType::BOUND_COLUMN_REF)
		{
			const auto *col = static_cast<const yaap::BoundColumnRefExpression *>(expr);
			return (col->binding.table_index == table_index) ? col : nullptr;
		}
		if (expr->type == yaap::ExpressionType::BOUND_CAST)
		{
			const auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
			if (cast->child == nullptr || cast->try_cast)
				return nullptr;
			const auto &src = cast->child->return_type;
			const auto &dst = cast->return_type;
			const auto kid = cast->bound_fn.native_kernel_id;
			if (kid == yaap::core::NativeKernelId::kCastReinterpret && src.id == dst.id)
			{
				expr = cast->child.get();
				continue;
			}
			if (kid == yaap::core::NativeKernelId::kCastIntToInt &&
				src.IsSignedIntegral() && dst.IsSignedIntegral() &&
				yaap::core::PhysicalTypeByteWidth(dst.physical_type) >=
					yaap::core::PhysicalTypeByteWidth(src.physical_type))
			{
				expr = cast->child.get();
				continue;
			}
			return nullptr;
		}
		if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			if (yaap::core::IsBoundCastLikeFunction(fn))
			{
				const auto &src = fn->children[0]->return_type;
				const auto &dst = fn->return_type;
				if (src.IsSignedIntegral() && dst.IsSignedIntegral() &&
					yaap::core::PhysicalTypeByteWidth(dst.physical_type) >=
						yaap::core::PhysicalTypeByteWidth(src.physical_type))
				{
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

StrategyNumber
BtreeStrategyForOpName(const std::string &op) noexcept
{
	if (op == "<")  return BTLessStrategyNumber;
	if (op == "<=") return BTLessEqualStrategyNumber;
	if (op == "=")  return BTEqualStrategyNumber;
	if (op == ">=") return BTGreaterEqualStrategyNumber;
	if (op == ">")  return BTGreaterStrategyNumber;
	return InvalidStrategy;
}

Oid
ExtractComparisonCollation(const yaap::BoundFunctionExpression &fn,
						   const yaap::BoundColumnRefExpression &col_ref,
						   const yaap::Expression &val_expr) noexcept
{
	if (fn.bound_fn.provider == yaap::core::FunctionProviderKind::HOST_ADAPTER &&
		IsPgScalarFuncPayload(fn.bound_fn.host_payload.data(), fn.bound_fn.host_payload.size()))
	{
		PgFuncBindingPayload payload{};
		std::memcpy(&payload, fn.bound_fn.host_payload.data(), sizeof(payload));
		if (OidIsValid(static_cast<Oid>(payload.input_collid)))
			return static_cast<Oid>(payload.input_collid);
	}
	if (col_ref.return_type.collation_tag != 0)
		return static_cast<Oid>(col_ref.return_type.collation_tag);
	if (val_expr.return_type.collation_tag != 0)
		return static_cast<Oid>(val_expr.return_type.collation_tag);
	return InvalidOid;
}

/* Recognizes strict B-tree comparisons against a literal NULL constant (`col = NULL`,
 * `NULL < col`, etc.), which always evaluate to SQL UNKNOWN and can be safely pruned
 * from positive WHERE / OR branches (`col IN (10, 20, NULL)` -> `col IN (10, 20)`). */
bool
IsAlwaysUnknownColCmpNull(const yaap::Expression *expr,
						  yaap::TableIndex table_index,
						  size_t num_cols) noexcept
{
	if (expr == nullptr || expr->type != yaap::ExpressionType::BOUND_FUNCTION)
		return false;
	const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
	if (fn.children.size() != 2 || fn.children[0] == nullptr || fn.children[1] == nullptr)
		return false;
	if (BtreeStrategyForOpName(fn.function_name) == InvalidStrategy)
		return false;

	const auto is_null_const = [](const yaap::Expression *e) noexcept {
		return e != nullptr &&
			   e->type == yaap::ExpressionType::BOUND_CONSTANT &&
			   static_cast<const yaap::BoundConstantExpression *>(e)->IsNull();
	};

	const yaap::BoundColumnRefExpression *lhs_col =
		ExtractIndexableColumnRef(fn.children[0].get(), table_index);
	if (lhs_col != nullptr && lhs_col->binding.column_index.index < num_cols &&
		is_null_const(fn.children[1].get()))
		return true;

	const yaap::BoundColumnRefExpression *rhs_col =
		ExtractIndexableColumnRef(fn.children[1].get(), table_index);
	if (rhs_col != nullptr && rhs_col->binding.column_index.index < num_cols &&
		is_null_const(fn.children[0].get()))
		return true;

	return false;
}

struct ParsedAtomPredicate {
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
	StrategyNumber                  btree_strategy = InvalidStrategy;
	Oid                             pred_collation = InvalidOid;
	Oid                             rhs_type_oid = InvalidOid;
	int32_t                         rhs_typmod = -1;
	std::vector<const yaap::Expression *> args;
};

ParsedAtomPredicate
ParseFilterAtom(const yaap::Expression *expr,
				yaap::TableIndex table_index,
				size_t num_cols,
				const yaap::core::TypeRegistry *type_registry)
{
	ParsedAtomPredicate out{};
	if (expr == nullptr)
		return out;

	if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
	{
		const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
		if ((fn.function_name == "is_null" || fn.function_name == "is_not_null") &&
			fn.children.size() == 1 && fn.children[0] != nullptr)
		{
			/* IS NULL / IS NOT NULL requires direct column reference (no cast). */
			if (fn.children[0]->type == yaap::ExpressionType::BOUND_COLUMN_REF)
			{
				const auto *col = static_cast<const yaap::BoundColumnRefExpression *>(fn.children[0].get());
				if (col->binding.table_index == table_index && col->binding.column_index.index < num_cols)
				{
					out.kind = (fn.function_name == "is_null")
						? ParsedAtomPredicate::Kind::IS_NULL
						: ParsedAtomPredicate::Kind::IS_NOT_NULL;
					out.table_col_idx = static_cast<uint16_t>(col->binding.column_index.index);
					return out;
				}
			}
			return out;
		}

		if (fn.children.size() == 2 && fn.children[0] != nullptr && fn.children[1] != nullptr)
		{
			const StrategyNumber raw_strat = BtreeStrategyForOpName(fn.function_name);
			if (raw_strat == InvalidStrategy)
				return out;

			const yaap::BoundColumnRefExpression *col =
				ExtractIndexableColumnRef(fn.children[0].get(), table_index);
			const yaap::Expression *val = fn.children[1].get();
			std::string eff_op = fn.function_name;
			if (col == nullptr || !IsIndexScalarOperand(val))
			{
				col = ExtractIndexableColumnRef(fn.children[1].get(), table_index);
				val = fn.children[0].get();
				eff_op = FlipComparisonOp(fn.function_name);
			}
			if (col == nullptr || !IsIndexScalarOperand(val) ||
				col->binding.column_index.index >= num_cols)
				return out;

			const Oid rhs_oid = ResolveScalarOperandPgTypeOid(val, type_registry);
			if (!OidIsValid(rhs_oid))
				return out;

			out.kind = ParsedAtomPredicate::Kind::SCALAR_CMP;
			out.table_col_idx = static_cast<uint16_t>(col->binding.column_index.index);
			out.op_name = std::move(eff_op);
			out.btree_strategy = BtreeStrategyForOpName(out.op_name);
			out.pred_collation = ExtractComparisonCollation(fn, *col, *val);
			out.rhs_type_oid = rhs_oid;
			out.rhs_typmod = ResolveScalarOperandTypmod(val);
			out.args.push_back(val);
			return out;
		}
		return out;
	}

	/* Recognize `col IN (v1, v2, ...)` / `col = v1 OR col = v2 ...` expanded OR conjunctions,
	 * pruning always-UNKNOWN `col = NULL` branches in positive filter contexts. */
	if (expr->type == yaap::ExpressionType::BOUND_CONJUNCTION)
	{
		const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
		if (conj.conjunction_kind == yaap::ConjunctionKind::OR &&
			conj.children.size() >= 2 && conj.children.size() <= 4096)
		{
			bool have_common = false;
			uint16_t common_col = 0;
			Oid common_rhs_oid = InvalidOid;
			int32_t common_typmod = -1;
			Oid common_coll = InvalidOid;
			std::vector<const yaap::Expression *> elems;
			elems.reserve(conj.children.size());

			for (size_t i = 0; i < conj.children.size(); ++i)
			{
				if (IsAlwaysUnknownColCmpNull(conj.children[i].get(), table_index, num_cols))
					continue;
				ParsedAtomPredicate sub = ParseFilterAtom(
					conj.children[i].get(), table_index, num_cols, type_registry);
				if (sub.kind != ParsedAtomPredicate::Kind::SCALAR_CMP ||
					sub.btree_strategy != BTEqualStrategyNumber ||
					sub.args.size() != 1)
					return out;
				if (!have_common)
				{
					common_col = sub.table_col_idx;
					common_rhs_oid = sub.rhs_type_oid;
					common_typmod = sub.rhs_typmod;
					common_coll = sub.pred_collation;
					have_common = true;
				}
				else
				{
					if (sub.table_col_idx != common_col ||
						sub.rhs_type_oid != common_rhs_oid ||
						sub.pred_collation != common_coll)
						return out;
				}
				elems.push_back(sub.args[0]);
			}

			if (elems.empty())
				return out;

			out.kind = (elems.size() == 1)
				? ParsedAtomPredicate::Kind::SCALAR_CMP
				: ParsedAtomPredicate::Kind::IN_LIST;
			out.table_col_idx = common_col;
			out.op_name = "=";
			out.btree_strategy = BTEqualStrategyNumber;
			out.pred_collation = common_coll;
			out.rhs_type_oid = common_rhs_oid;
			out.rhs_typmod = common_typmod;
			out.args = std::move(elems);
			return out;
		}
	}

	return out;
}

bool
TryBindAtomToIndexKey(const ParsedAtomPredicate &atom,
					  const PgIndexCandidate &idx,
					  size_t key_pos,
					  yaap::IndexScanKeyBound &out_bound)
{
	if (key_pos >= idx.keys.size())
		return false;
	const PgIndexKeyMeta &km = idx.keys[key_pos];
	if (atom.table_col_idx != km.table_col_idx)
		return false;

	if (atom.kind == ParsedAtomPredicate::Kind::IS_NULL ||
		atom.kind == ParsedAtomPredicate::Kind::IS_NOT_NULL)
	{
		if (!idx.am_search_nulls)
			return false;
		out_bound = yaap::IndexScanKeyBound{};
		out_bound.kind = (atom.kind == ParsedAtomPredicate::Kind::IS_NULL)
			? yaap::IndexKeyBoundKind::IS_NULL
			: yaap::IndexKeyBoundKind::IS_NOT_NULL;
		out_bound.index_attno = static_cast<uint16_t>(key_pos + 1);
		out_bound.table_col_idx = atom.table_col_idx;
		return true;
	}

	if (atom.kind != ParsedAtomPredicate::Kind::SCALAR_CMP &&
		atom.kind != ParsedAtomPredicate::Kind::IN_LIST)
		return false;

	if (atom.kind == ParsedAtomPredicate::Kind::IN_LIST && !idx.am_search_array)
		return false;

	if (OidIsValid(km.collation))
	{
		const Oid eff_pred_coll = OidIsValid(atom.pred_collation)
			? atom.pred_collation
			: DEFAULT_COLLATION_OID;
		if (eff_pred_coll != km.collation)
			return false;
	}

	const Oid opno = InvokePgKernelCall([&]() {
		return get_opfamily_member(km.opfamily, km.opcintype, atom.rhs_type_oid, atom.btree_strategy);
	});
	if (!OidIsValid(opno))
		return false;
	const RegProcedure opfunc = InvokePgKernelCall([&]() {
		return get_opcode(opno);
	});
	if (!OidIsValid(opfunc))
		return false;

	Oid arr_oid = InvalidOid;
	if (atom.kind == ParsedAtomPredicate::Kind::IN_LIST)
	{
		arr_oid = InvokePgKernelCall([&]() {
			return get_array_type(atom.rhs_type_oid);
		});
		if (!OidIsValid(arr_oid))
			return false;
	}

	out_bound = yaap::IndexScanKeyBound{};
	out_bound.kind = (atom.kind == ParsedAtomPredicate::Kind::IN_LIST)
		? yaap::IndexKeyBoundKind::IN_LIST
		: yaap::IndexKeyBoundKind::SCALAR_CMP;
	out_bound.index_attno = static_cast<uint16_t>(key_pos + 1);
	out_bound.table_col_idx = atom.table_col_idx;
	out_bound.strategy_num = static_cast<int16_t>(atom.btree_strategy);
	out_bound.subtype_tag = (atom.rhs_type_oid == km.opcintype)
		? 0u
		: static_cast<uint32_t>(atom.rhs_type_oid);
	out_bound.collation_tag = static_cast<uint32_t>(km.collation);
	out_bound.op_func_id = static_cast<uint32_t>(opfunc);
	int16 rhs_typlen = 0;
	bool rhs_typbyval = false;
	char rhs_typalign = 'i';
	InvokePgKernelCall([&]() {
		get_typlenbyvalalign(atom.rhs_type_oid, &rhs_typlen, &rhs_typbyval, &rhs_typalign);
	});
	out_bound.rhs_type_tag = static_cast<uint32_t>(atom.rhs_type_oid);
	out_bound.rhs_typmod = atom.rhs_typmod;
	out_bound.rhs_typlen = rhs_typlen;
	out_bound.rhs_typbyval = rhs_typbyval;
	out_bound.rhs_typalign = rhs_typalign;
	out_bound.array_type_tag = static_cast<uint32_t>(arr_oid);
	out_bound.args = atom.args;
	return true;
}

double
EstimateAtomListSelectivity(const PgStatsProvider &provider,
							const yaap::BaseRelationStats &rel_stats,
							uint16_t col_idx,
							const std::vector<const ParsedAtomPredicate *> &atoms,
							double heap_tuples)
{
	if (atoms.empty())
		return 1.0;

	const auto it = rel_stats.column_stats.find(static_cast<size_t>(col_idx));
	const yaap::ColumnStats *col_stats = (it != rel_stats.column_stats.end()) ? &it->second : nullptr;
	const double null_frac = (col_stats != nullptr) ? std::clamp(col_stats->null_fraction, 0.0, 1.0) : 0.0;
	const size_t distinct = (col_stats != nullptr && col_stats->distinct.distinct_count > 0)
		? col_stats->distinct.distinct_count
		: static_cast<size_t>(std::max(1.0, std::min(heap_tuples, 1000.0)));

	for (const ParsedAtomPredicate *a : atoms)
	{
		if (a->kind == ParsedAtomPredicate::Kind::IS_NULL)
			return std::max(1e-6, null_frac > 0.0 ? null_frac : (1.0 / std::max(10.0, heap_tuples)));
		if (a->kind == ParsedAtomPredicate::Kind::IN_LIST)
		{
			double sum_sel = 0.0;
			for (const yaap::Expression *elem : a->args)
			{
				double one = -1.0;
				if (col_stats != nullptr && elem != nullptr &&
					elem->type == yaap::ExpressionType::BOUND_CONSTANT)
				{
					one = provider.EstimateComparisonSelectivity(
						*col_stats,
						static_cast<const yaap::BoundConstantExpression *>(elem),
						"=");
				}
				if (one < 0.0)
					one = (1.0 - null_frac) / static_cast<double>(std::max<size_t>(1, distinct));
				sum_sel += one;
			}
			return std::clamp(sum_sel, 1e-6, 1.0 - null_frac);
		}
	}

	/* Collect constant comparisons for combined selectivity estimation. */
	std::vector<yaap::ColumnFilterConstraint> const_constraints;
	bool has_param_eq = false;
	bool has_param_lower = false;
	bool has_param_upper = false;
	bool only_not_null = true;

	for (const ParsedAtomPredicate *a : atoms)
	{
		if (a->kind == ParsedAtomPredicate::Kind::IS_NOT_NULL)
			continue;
		only_not_null = false;
		if (a->kind == ParsedAtomPredicate::Kind::SCALAR_CMP && a->args.size() == 1)
		{
			if (a->args[0]->type == yaap::ExpressionType::BOUND_CONSTANT)
			{
				yaap::ColumnFilterConstraint c{};
				c.constant = const_cast<yaap::BoundConstantExpression *>(
					static_cast<const yaap::BoundConstantExpression *>(a->args[0]));
				c.op_name = a->op_name;
				const_constraints.push_back(c);
			}
			else
			{
				if (a->btree_strategy == BTEqualStrategyNumber)
					has_param_eq = true;
				else if (a->btree_strategy == BTGreaterStrategyNumber ||
						 a->btree_strategy == BTGreaterEqualStrategyNumber)
					has_param_lower = true;
				else if (a->btree_strategy == BTLessStrategyNumber ||
						 a->btree_strategy == BTLessEqualStrategyNumber)
					has_param_upper = true;
			}
		}
	}

	if (only_not_null)
		return std::clamp(1.0 - null_frac, 1e-6, 1.0);

	double sel = 1.0;
	if (!const_constraints.empty())
	{
		double csel = -1.0;
		if (col_stats != nullptr)
		{
			csel = (const_constraints.size() == 1)
				? provider.EstimateComparisonSelectivity(
					  *col_stats, const_constraints[0].constant, const_constraints[0].op_name)
				: provider.EstimateCombinedSelectivity(*col_stats, const_constraints);
		}
		if (csel < 0.0)
		{
			bool eq = false, lo = false, hi = false;
			for (const auto &cc : const_constraints)
			{
				if (cc.op_name == "=") eq = true;
				else if (cc.op_name == ">" || cc.op_name == ">=") lo = true;
				else if (cc.op_name == "<" || cc.op_name == "<=") hi = true;
			}
			if (eq)
				csel = (1.0 - null_frac) / static_cast<double>(std::max<size_t>(1, distinct));
			else if (lo && hi)
				csel = 0.01;
			else
				csel = 0.25;
		}
		sel = std::min(sel, std::clamp(csel, 1e-7, 1.0));
	}

	if (has_param_eq)
	{
		const double peq = (1.0 - null_frac) / static_cast<double>(std::max<size_t>(1, distinct));
		sel = std::min(sel, std::clamp(peq, 1e-7, 1.0));
	}
	else if (has_param_lower && has_param_upper)
	{
		sel = std::min(sel, 0.005 * std::max(0.01, 1.0 - null_frac));
	}
	else if (has_param_lower || has_param_upper)
	{
		sel = std::min(sel, 0.3333 * std::max(0.01, 1.0 - null_frac));
	}

	return std::clamp(sel, 0.0, 1.0);
}

struct MatchedIndexPlan {
	size_t                                 cand_idx = 0;
	std::vector<yaap::IndexScanKeyBound>   keys;
	std::set<size_t>                       covered_conjuncts;
	std::vector<bool>                      key_has_single_eq;
	double                                 tuple_selectivity = 1.0;
	double                                 index_range_selectivity = 1.0;
	double                                 lead_correlation = 0.0;
};

bool
MatchConjunctsToIndex(const PgStatsProvider &provider,
					  const yaap::BaseRelationStats &rel_stats,
					  double heap_tuples,
					  const std::vector<ColumnPhysicalMeta> &col_metas,
					  const PgIndexCandidate &cand,
					  size_t cand_idx,
					  const std::vector<ParsedAtomPredicate> &atoms,
					  bool allow_empty_keys,
					  MatchedIndexPlan &out_match)
{
	out_match = MatchedIndexPlan{};
	out_match.cand_idx = cand_idx;
	out_match.key_has_single_eq.assign(cand.keys.size(), false);
	if (!cand.keys.empty() && cand.keys[0].table_col_idx < col_metas.size())
		out_match.lead_correlation = col_metas[cand.keys[0].table_col_idx].correlation;

	bool prefix_continues = true;
	bool prefix_all_single_eq = true;
	size_t single_eq_count = 0;
	double tuple_sel = 1.0;
	double range_sel = 1.0;

	for (size_t k = 0; k < cand.keys.size(); ++k)
	{
		const uint16_t target_col = cand.keys[k].table_col_idx;
		std::vector<size_t> eq_indices;
		std::vector<size_t> in_indices;
		std::vector<size_t> range_indices;
		std::vector<size_t> null_indices;
		std::vector<size_t> not_null_indices;

		for (size_t f = 0; f < atoms.size(); ++f)
		{
			if (atoms[f].kind == ParsedAtomPredicate::Kind::NONE ||
				atoms[f].table_col_idx != target_col)
				continue;
			yaap::IndexScanKeyBound probe{};
			if (!TryBindAtomToIndexKey(atoms[f], cand, k, probe))
				continue;

			switch (atoms[f].kind)
			{
				case ParsedAtomPredicate::Kind::SCALAR_CMP:
					if (atoms[f].btree_strategy == BTEqualStrategyNumber)
						eq_indices.push_back(f);
					else
						range_indices.push_back(f);
					break;
				case ParsedAtomPredicate::Kind::IN_LIST:
					in_indices.push_back(f);
					break;
				case ParsedAtomPredicate::Kind::IS_NULL:
					null_indices.push_back(f);
					break;
				case ParsedAtomPredicate::Kind::IS_NOT_NULL:
					not_null_indices.push_back(f);
					break;
				case ParsedAtomPredicate::Kind::NONE:
					break;
			}
		}

		const bool any_for_k = !eq_indices.empty() || !in_indices.empty() ||
							   !range_indices.empty() || !null_indices.empty() ||
							   !not_null_indices.empty();
		if (!any_for_k)
		{
			if (k == 0 && !allow_empty_keys)
				return false;
			/* Gap in prefix: stop B-tree key attachment so we never scan a full
			 * leading key space just to filter trailing columns inside nbtree. */
			break;
		}

		std::vector<size_t> chosen_for_k;
		bool k_is_eq_or_in = false;
		if (!eq_indices.empty())
		{
			/* Attach all equality bounds on column k (plus any redundant range bounds on k). */
			chosen_for_k = eq_indices;
			chosen_for_k.insert(chosen_for_k.end(), range_indices.begin(), range_indices.end());
			out_match.key_has_single_eq[k] = true;
			k_is_eq_or_in = true;
			if (prefix_all_single_eq)
				++single_eq_count;
		}
		else if (!in_indices.empty())
		{
			chosen_for_k.push_back(in_indices.front());
			chosen_for_k.insert(chosen_for_k.end(), range_indices.begin(), range_indices.end());
			k_is_eq_or_in = true;
			prefix_all_single_eq = false;
		}
		else if (!null_indices.empty())
		{
			chosen_for_k.push_back(null_indices.front());
			out_match.key_has_single_eq[k] = true;
			k_is_eq_or_in = true;
			prefix_all_single_eq = false;
		}
		else if (!range_indices.empty())
		{
			chosen_for_k = range_indices;
			prefix_all_single_eq = false;
		}
		else
		{
			/* Only attach IS NOT NULL when it is accompanied by a selective prefix
			 * or when null_fraction is high enough to be selective. */
			if (k == 0 && !allow_empty_keys)
			{
				const auto it = rel_stats.column_stats.find(static_cast<size_t>(target_col));
				const double nf = (it != rel_stats.column_stats.end()) ? it->second.null_fraction : 0.0;
				if (nf < 0.7)
					return false;
			}
			chosen_for_k.push_back(not_null_indices.front());
			prefix_all_single_eq = false;
		}

		std::vector<const ParsedAtomPredicate *> chosen_atoms;
		chosen_atoms.reserve(chosen_for_k.size());
		for (size_t f : chosen_for_k)
		{
			yaap::IndexScanKeyBound bound{};
			if (TryBindAtomToIndexKey(atoms[f], cand, k, bound))
			{
				out_match.keys.push_back(std::move(bound));
				out_match.covered_conjuncts.insert(f);
				chosen_atoms.push_back(&atoms[f]);
			}
		}

		const double col_sel = EstimateAtomListSelectivity(
			provider, rel_stats, target_col, chosen_atoms, heap_tuples);
		const double damped = (k == 0) ? col_sel : std::pow(std::clamp(col_sel, 1e-7, 1.0), 0.8);
		tuple_sel *= damped;
		if (prefix_continues)
			range_sel *= damped;
		else
			range_sel *= std::max(0.25, damped);

		if (!k_is_eq_or_in)
			prefix_continues = false;
	}

	if (out_match.keys.empty() && !allow_empty_keys)
		return false;

	if (cand.is_unique && single_eq_count == cand.keys.size() && heap_tuples > 0.0)
	{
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
	if (heap_pages <= 0.0 || est_rows <= 0.0)
		return 0.0;
	const double random_pages = heap_pages * (1.0 - std::exp(-est_rows / heap_pages));
	const double clustered_pages = std::clamp(
		std::max(1.0, (est_rows / std::max(est_rows, heap_pages)) * heap_pages),
		1.0,
		random_pages);
	const double c2 = std::clamp(correlation * correlation, 0.0, 1.0);
	return std::clamp(c2 * clustered_pages + (1.0 - c2) * random_pages, 1.0, heap_pages);
}

double
EstimateClusteredPagesWithSel(double heap_pages,
							  double heap_tuples,
							  double est_rows,
							  double correlation) noexcept
{
	if (heap_pages <= 0.0 || est_rows <= 0.0)
		return 0.0;
	const double random_pages = heap_pages * (1.0 - std::exp(-est_rows / heap_pages));
	const double sel = (heap_tuples > 0.0) ? std::clamp(est_rows / heap_tuples, 0.0, 1.0) : 1.0;
	const double clustered_pages = std::clamp(std::max(1.0, sel * heap_pages), 1.0, random_pages);
	const double c2 = std::clamp(correlation * correlation, 0.0, 1.0);
	return std::clamp(c2 * clustered_pages + (1.0 - c2) * random_pages, 1.0, heap_pages);
}

void
CollectReferencedTableCols(const yaap::Expression *expr,
						   yaap::TableIndex table_index,
						   std::set<uint16_t> &out_cols)
{
	if (expr == nullptr)
		return;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			const auto &c = static_cast<const yaap::BoundColumnRefExpression &>(*expr);
			if (c.binding.table_index == table_index)
				out_cols.insert(static_cast<uint16_t>(c.binding.column_index.index));
			return;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundFunctionExpression &>(*expr).children)
				CollectReferencedTableCols(ch.get(), table_index, out_cols);
			return;
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression &>(*expr).children)
				CollectReferencedTableCols(ch.get(), table_index, out_cols);
			return;
		case yaap::ExpressionType::BOUND_CAST:
			CollectReferencedTableCols(
				static_cast<const yaap::BoundCastExpression &>(*expr).child.get(),
				table_index,
				out_cols);
			return;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto &cs = static_cast<const yaap::BoundCaseExpression &>(*expr);
			for (const auto &chk : cs.case_checks)
			{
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
CheckIndexOnlyCoverage(const PgIndexCandidate &cand,
					   const std::set<uint16_t> &required_table_cols,
					   std::vector<std::pair<uint16_t, uint16_t>> &out_col_map)
{
	out_col_map.clear();
	out_col_map.reserve(required_table_cols.size());
	for (uint16_t tcol : required_table_cols)
	{
		uint16_t matched_idx_attno = 0;
		for (size_t a = 0; a < cand.all_attrs.size(); ++a)
		{
			if (cand.all_attrs[a].table_col_idx == tcol && cand.all_attrs[a].can_return)
			{
				matched_idx_attno = static_cast<uint16_t>(a + 1);
				break;
			}
		}
		if (matched_idx_attno == 0)
			return false;
		out_col_map.emplace_back(tcol, matched_idx_attno);
	}
	return true;
}

bool
ColumnHasNonNullGuarantee(uint16_t table_col_idx,
						  const std::vector<ColumnPhysicalMeta> &col_metas,
						  const std::vector<ParsedAtomPredicate> &atoms) noexcept
{
	if (table_col_idx < col_metas.size() && col_metas[table_col_idx].not_null)
		return true;
	for (const auto &a : atoms)
	{
		if (a.table_col_idx != table_col_idx)
			continue;
		if (a.kind == ParsedAtomPredicate::Kind::SCALAR_CMP ||
			a.kind == ParsedAtomPredicate::Kind::IN_LIST ||
			a.kind == ParsedAtomPredicate::Kind::IS_NOT_NULL)
			return true;
	}
	return false;
}

bool
CheckIndexSatisfiesOrder(const PgIndexCandidate &cand,
						 const MatchedIndexPlan &match,
						 const yaap::IndexOrderRequirement &order_req,
						 const std::vector<ColumnPhysicalMeta> &col_metas,
						 const std::vector<ParsedAtomPredicate> &atoms,
						 yaap::IndexScanDirection &out_direction)
{
	if (!cand.am_can_order || !cand.am_has_gettuple || order_req.keys.empty())
		return false;

	const yaap::IndexScanDirection dirs[2] = {
		yaap::IndexScanDirection::FORWARD,
		yaap::IndexScanDirection::BACKWARD,
	};

	for (yaap::IndexScanDirection dir : dirs)
	{
		if (dir == yaap::IndexScanDirection::BACKWARD && !cand.am_can_backward)
			continue;

		size_t k = 0;
		size_t m = 0;
		bool ok = true;
		std::set<uint16_t> satisfied_cols;

		while (m < order_req.keys.size())
		{
			const auto &ord_key = order_req.keys[m];
			const uint16_t want_col = static_cast<uint16_t>(ord_key.table_col.index);

			/* Redundant duplicate ORDER BY column or column fixed to a single value by equality. */
			if (satisfied_cols.count(want_col) != 0)
			{
				++m;
				continue;
			}
			bool fixed_by_single_eq = false;
			for (size_t pk = 0; pk < cand.keys.size(); ++pk)
			{
				if (cand.keys[pk].table_col_idx == want_col &&
					pk < match.key_has_single_eq.size() &&
					match.key_has_single_eq[pk])
				{
					fixed_by_single_eq = true;
					break;
				}
			}
			if (fixed_by_single_eq)
			{
				satisfied_cols.insert(want_col);
				++m;
				continue;
			}

			/* Skip index prefix keys constrained to a single equality value. */
			while (k < cand.keys.size() &&
				   k < match.key_has_single_eq.size() &&
				   match.key_has_single_eq[k] &&
				   cand.keys[k].table_col_idx != want_col)
			{
				satisfied_cols.insert(cand.keys[k].table_col_idx);
				++k;
			}

			if (k >= cand.keys.size())
			{
				ok = false;
				break;
			}

			const PgIndexKeyMeta &ik = cand.keys[k];
			if (ik.table_col_idx != want_col)
			{
				ok = false;
				break;
			}

			/* Verify collation match for collatable types. */
			if (OidIsValid(ik.collation) || ord_key.collation_tag != 0)
			{
				const Oid eff_ord_coll = (ord_key.collation_tag != 0)
					? static_cast<Oid>(ord_key.collation_tag)
					: DEFAULT_COLLATION_OID;
				const Oid eff_idx_coll = OidIsValid(ik.collation)
					? ik.collation
					: DEFAULT_COLLATION_OID;
				if (eff_ord_coll != eff_idx_coll)
				{
					ok = false;
					break;
				}
			}

			const bool idx_desc = (ik.indoption & INDOPTION_DESC) != 0;
			const bool idx_nf = (ik.indoption & INDOPTION_NULLS_FIRST) != 0;
			const bool prod_asc = (dir == yaap::IndexScanDirection::FORWARD) ? !idx_desc : idx_desc;
			const bool prod_nf = (dir == yaap::IndexScanDirection::FORWARD) ? idx_nf : !idx_nf;

			if (prod_asc != ord_key.ascending)
			{
				ok = false;
				break;
			}
			if (prod_nf != ord_key.nulls_first &&
				!ColumnHasNonNullGuarantee(want_col, col_metas, atoms))
			{
				ok = false;
				break;
			}

			satisfied_cols.insert(want_col);
			++k;
			++m;
		}

		if (ok && m == order_req.keys.size())
		{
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
TrySynthesizeDisjunctiveBitmap(const PgStatsProvider &provider,
							   const yaap::BaseRelationStats &rel_stats,
							   yaap::TableIndex table_index,
							   size_t num_cols,
							   double heap_tuples,
							   const std::vector<ColumnPhysicalMeta> &col_metas,
							   const std::vector<PgIndexCandidate> &candidates,
							   const yaap::core::TypeRegistry *type_registry,
							   const yaap::Expression *expr,
							   uint32_t depth,
							   std::vector<yaap::BitmapAccessNode> &nodes,
							   BuiltDisjunctiveBitmap &out_res)
{
	if (expr == nullptr || depth > 4 || nodes.size() > 64)
		return false;

	if (expr->type == yaap::ExpressionType::BOUND_CONJUNCTION)
	{
		const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
		if (conj.conjunction_kind == yaap::ConjunctionKind::OR &&
			conj.children.size() >= 2 && conj.children.size() <= 32)
		{
			/* First check if this OR is a same-column IN_LIST (or single SCALAR_CMP after
			 * pruning `col = NULL` dead branches) on a single index! */
			ParsedAtomPredicate in_atom = ParseFilterAtom(expr, table_index, num_cols, type_registry);
			if (in_atom.kind == ParsedAtomPredicate::Kind::IN_LIST ||
				in_atom.kind == ParsedAtomPredicate::Kind::SCALAR_CMP)
			{
				std::vector<ParsedAtomPredicate> one_vec{std::move(in_atom)};
				double best_sel = 2.0;
				MatchedIndexPlan best_match{};
				bool found = false;
				for (size_t c = 0; c < candidates.size(); ++c)
				{
					if (!candidates[c].am_has_getbitmap)
						continue;
					MatchedIndexPlan m{};
					if (MatchConjunctsToIndex(provider, rel_stats, heap_tuples,
											  col_metas, candidates[c], c, one_vec, false, m) &&
						!m.keys.empty())
					{
						if (!found || m.tuple_selectivity < best_sel)
						{
							found = true;
							best_sel = m.tuple_selectivity;
							best_match = std::move(m);
						}
					}
				}
				if (found)
				{
					const auto &cand = candidates[best_match.cand_idx];
					yaap::BitmapAccessNode leaf{};
					leaf.kind = yaap::BitmapNodeKind::INDEX_LEAF;
					leaf.index_id = cand.index_oid;
					leaf.index_name = cand.index_name;
					leaf.partition_index_ids = cand.partition_index_oids;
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

			for (const auto &branch : conj.children)
			{
				if (IsAlwaysUnknownColCmpNull(branch.get(), table_index, num_cols))
					continue;
				BuiltDisjunctiveBitmap sub{};
				if (!TrySynthesizeDisjunctiveBitmap(provider, rel_stats, table_index, num_cols,
													heap_tuples, col_metas, candidates, type_registry,
													branch.get(), depth + 1, nodes, sub))
				{
					nodes.resize(rollback_size);
					return false;
				}
				child_indices.push_back(sub.root_node_idx);
				if (!sub.exact_cover)
					all_exact = false;
				union_not_sel *= std::clamp(1.0 - sub.selectivity, 0.0, 1.0);
			}

			if (child_indices.empty())
			{
				nodes.resize(rollback_size);
				return false;
			}
			if (child_indices.size() == 1)
			{
				out_res.root_node_idx = child_indices[0];
				out_res.exact_cover = all_exact;
				out_res.selectivity = std::clamp(1.0 - union_not_sel, 1e-6, 1.0);
				return true;
			}

			yaap::BitmapAccessNode or_node{};
			or_node.kind = yaap::BitmapNodeKind::BITMAP_OR;
			or_node.children = std::move(child_indices);
			out_res.root_node_idx = static_cast<uint32_t>(nodes.size());
			out_res.exact_cover = all_exact;
			out_res.selectivity = std::clamp(1.0 - union_not_sel, 1e-6, 1.0);
			nodes.push_back(std::move(or_node));
			return true;
		}
	}

	/* Conjunctive leaf branch (AND or single atomic predicate). */
	std::vector<const yaap::Expression *> branch_conjuncts;
	auto collect_and = [&](auto &self, const yaap::Expression *e) -> void {
		if (e == nullptr)
			return;
		if (e->type == yaap::ExpressionType::BOUND_CONJUNCTION)
		{
			const auto &c = static_cast<const yaap::BoundConjunctionExpression &>(*e);
			if (c.conjunction_kind == yaap::ConjunctionKind::AND)
			{
				for (const auto &ch : c.children)
					self(self, ch.get());
				return;
			}
		}
		branch_conjuncts.push_back(e);
	};
	collect_and(collect_and, expr);
	if (branch_conjuncts.empty())
		return false;

	std::vector<ParsedAtomPredicate> branch_atoms;
	branch_atoms.reserve(branch_conjuncts.size());
	for (const yaap::Expression *bc : branch_conjuncts)
		branch_atoms.push_back(ParseFilterAtom(bc, table_index, num_cols, type_registry));

	bool found = false;
	double best_sel = 2.0;
	MatchedIndexPlan best_match{};
	for (size_t c = 0; c < candidates.size(); ++c)
	{
		if (!candidates[c].am_has_getbitmap)
			continue;
		MatchedIndexPlan m{};
		if (MatchConjunctsToIndex(provider, rel_stats, heap_tuples,
								  col_metas, candidates[c], c, branch_atoms, false, m) &&
			!m.keys.empty())
		{
			if (!found || m.tuple_selectivity < best_sel ||
				(m.tuple_selectivity == best_sel &&
				 m.covered_conjuncts.size() > best_match.covered_conjuncts.size()))
			{
				found = true;
				best_sel = m.tuple_selectivity;
				best_match = std::move(m);
			}
		}
	}
	if (!found)
		return false;

	const auto &cand = candidates[best_match.cand_idx];
	yaap::BitmapAccessNode leaf{};
	leaf.kind = yaap::BitmapNodeKind::INDEX_LEAF;
	leaf.index_id = cand.index_oid;
	leaf.index_name = cand.index_name;
	leaf.partition_index_ids = cand.partition_index_oids;
	leaf.keys = std::move(best_match.keys);
	out_res.root_node_idx = static_cast<uint32_t>(nodes.size());
	out_res.exact_cover = (best_match.covered_conjuncts.size() == branch_conjuncts.size());
	out_res.selectivity = best_sel;
	nodes.push_back(std::move(leaf));
	return true;
}

}  // namespace

const PgAccessPathProvider &
PgAccessPathProvider::Instance() noexcept
{
	static const PgAccessPathProvider instance;
	return instance;
}

bool
PgAccessPathProvider::SelectTableAccessPath(
	const yaap::TableAccessPathRequest &req,
	yaap::TableAccessPath &out_path) const
{
	out_path = yaap::TableAccessPath{};
	if (req.relid == 0 || req.column_types == nullptr || req.column_types->empty())
		return false;
	if (req.is_partitioned && (req.partitions == nullptr || req.partitions->empty()))
		return false;
	if ((req.filters == nullptr || req.filters->empty()) && req.order_req == nullptr)
		return false;

	const size_t num_cols = req.column_types->size();
	std::vector<ColumnPhysicalMeta> col_metas(num_cols);
	std::vector<PgIndexCandidate> candidates;
	double total_heap_pages = 0.0;
	double total_heap_tuples = 0.0;
	double weighted_vis_pages = 0.0;

	/* 1. Inspect table & index catalogs (including partitioned leaf index alignment). */
	{
		ScopedRelation base_rel = ScopedRelation::Open(static_cast<Oid>(req.relid), AccessShareLock);
		if (!base_rel)
			return false;
		Relation rel = base_rel.get();
		TupleDesc tupdesc = RelationGetDescr(rel);
		const int max_att = std::min<int>(tupdesc->natts, static_cast<int>(num_cols));
		for (int a = 0; a < max_att; ++a)
		{
			Form_pg_attribute attr = TupleDescAttr(tupdesc, a);
			if (attr->attisdropped || attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
			{
				col_metas[static_cast<size_t>(a)].dropped_or_virtual = true;
				continue;
			}
			col_metas[static_cast<size_t>(a)].type_oid = attr->atttypid;
			col_metas[static_cast<size_t>(a)].typmod = attr->atttypmod;
			col_metas[static_cast<size_t>(a)].collation_oid = attr->attcollation;
			col_metas[static_cast<size_t>(a)].not_null = attr->attnotnull;
			col_metas[static_cast<size_t>(a)].correlation = LookupColumnCorrelation(
				static_cast<Oid>(req.relid),
				static_cast<AttrNumber>(a + 1),
				req.is_partitioned);
		}

		if (!req.is_partitioned)
		{
			if ((rel->rd_rel->relkind != RELKIND_RELATION &&
				 rel->rd_rel->relkind != RELKIND_MATVIEW) ||
				rel->rd_rel->relam != HEAP_TABLE_AM_OID)
				return false;
			if (rel->rd_rel->relkind == RELKIND_MATVIEW && !RelationIsPopulated(rel))
				return false;

			BlockNumber pages = 0;
			double tuples = 0.0;
			double allvis = 0.0;
			InvokePgKernelCall([&]() {
				estimate_rel_size(rel, nullptr, &pages, &tuples, &allvis);
			});
			total_heap_pages = static_cast<double>(pages);
			total_heap_tuples = std::max(1.0, tuples);
			weighted_vis_pages = total_heap_pages * std::clamp(allvis, 0.0, 1.0);

			::List *idx_oids = InvokePgKernelCall([&]() { return RelationGetIndexList(rel); });
			ListCell *lc = nullptr;
			foreach(lc, idx_oids)
			{
				const Oid idx_oid = lfirst_oid(lc);
				ScopedIndexRelation idx_rel(idx_oid, AccessShareLock);
				PgIndexCandidate cand{};
				if (idx_rel && ExtractSingleIndexCandidate(idx_rel.get(), nullptr, num_cols, cand))
					candidates.push_back(std::move(cand));
			}
			InvokePgKernelCall([&]() { list_free(idx_oids); });
		}
		else
		{
			const auto &parts = *req.partitions;
			for (size_t p = 0; p < parts.size(); ++p)
			{
				ScopedRelation leaf_guard = ScopedRelation::Open(static_cast<Oid>(parts[p].relid), AccessShareLock);
				if (!leaf_guard || leaf_guard.get()->rd_rel->relam != HEAP_TABLE_AM_OID)
					return false;

				BlockNumber pages = 0;
				double tuples = 0.0;
				double allvis = 0.0;
				InvokePgKernelCall([&]() {
					estimate_rel_size(leaf_guard.get(), nullptr, &pages, &tuples, &allvis);
				});
				total_heap_pages += static_cast<double>(pages);
				total_heap_tuples += std::max(0.0, tuples);
				weighted_vis_pages += static_cast<double>(pages) * std::clamp(allvis, 0.0, 1.0);

				int max_leaf_attno = 0;
				for (int16_t la : parts[p].parent_to_leaf_attno)
					if (la > max_leaf_attno)
						max_leaf_attno = la;
				std::vector<int32_t> leaf_to_parent(static_cast<size_t>(max_leaf_attno + 1), -1);
				for (size_t pc = 0; pc < parts[p].parent_to_leaf_attno.size() && pc < num_cols; ++pc)
				{
					const int16_t la = parts[p].parent_to_leaf_attno[pc];
					if (la > 0 && static_cast<size_t>(la) < leaf_to_parent.size())
						leaf_to_parent[static_cast<size_t>(la)] = static_cast<int32_t>(pc);
				}

				if (p == 0)
				{
					/* Fallback to leaf 0 correlation if parent lacks inherited correlation stats. */
					for (size_t pc = 0; pc < parts[0].parent_to_leaf_attno.size() && pc < num_cols; ++pc)
					{
						if (col_metas[pc].correlation == 0.0 && parts[0].parent_to_leaf_attno[pc] > 0)
						{
							col_metas[pc].correlation = LookupColumnCorrelation(
								static_cast<Oid>(parts[0].relid),
								static_cast<AttrNumber>(parts[0].parent_to_leaf_attno[pc]),
								false);
						}
					}
				}

				::List *leaf_idxs = InvokePgKernelCall([&]() {
					return RelationGetIndexList(leaf_guard.get());
				});
				std::vector<PgIndexCandidate> leaf_cands;
				ListCell *lc = nullptr;
				foreach(lc, leaf_idxs)
				{
					ScopedIndexRelation idx_rel(lfirst_oid(lc), AccessShareLock);
					if (!idx_rel)
						continue;
					if (p > 0 && idx_rel.get()->rd_index != nullptr)
					{
						const int lk = idx_rel.get()->rd_index->indnkeyatts;
						const int la = idx_rel.get()->rd_index->indnatts;
						bool shape_matches_any = false;
						for (const auto &base_c : candidates)
						{
							if (static_cast<int>(base_c.keys.size()) == lk &&
								static_cast<int>(base_c.all_attrs.size()) == la)
							{
								shape_matches_any = true;
								break;
							}
						}
						if (!shape_matches_any)
							continue;
					}
					PgIndexCandidate cand{};
					if (ExtractSingleIndexCandidate(idx_rel.get(), &leaf_to_parent, num_cols, cand))
						leaf_cands.push_back(std::move(cand));
				}
				InvokePgKernelCall([&]() { list_free(leaf_idxs); });

				if (p == 0)
				{
					for (auto &c : leaf_cands)
					{
						c.partition_index_oids.reserve(parts.size());
						c.partition_index_oids.push_back(c.index_oid);
						candidates.push_back(std::move(c));
					}
				}
				else
				{
					std::vector<PgIndexCandidate> surviving;
					surviving.reserve(candidates.size());
					for (auto &base_c : candidates)
					{
						for (const auto &lc_cand : leaf_cands)
						{
							if (IndexCandidatesCompatibleAcrossPartitions(base_c, lc_cand))
							{
								base_c.partition_index_oids.push_back(lc_cand.index_oid);
								base_c.index_pages += lc_cand.index_pages;
								base_c.is_unique = base_c.is_unique && lc_cand.is_unique;
								surviving.push_back(std::move(base_c));
								break;
							}
						}
					}
					candidates = std::move(surviving);
					if (candidates.empty())
						return false;
				}
			}
			total_heap_tuples = std::max(1.0, total_heap_tuples);
		}
	}

	if (candidates.empty())
		return false;

	/* Skip index/bitmap overhead on tiny relations unless ORDER BY elision applies. */
	const double min_pages_gate = (req.order_req != nullptr) ? 2.0 : 12.0;
	if (total_heap_pages < min_pages_gate)
		return false;

	const double allvisfrac = (total_heap_pages > 0.0)
		? std::clamp(weighted_vis_pages / total_heap_pages, 0.0, 1.0)
		: 0.0;

	/* 2. Populate column MCV/histogram stats for selectivity estimation. */
	const auto &stats_provider = PgStatsProvider::Instance();
	yaap::LogicalGet stub_get(req.table_index, 0, req.relid, "");
	stub_get.output_types = *req.column_types;
	stub_get.is_partitioned = req.is_partitioned;
	if (req.partitions != nullptr)
		stub_get.partitions = *req.partitions;
	stub_get.SetBaseCardinality(static_cast<size_t>(std::ceil(total_heap_tuples)));
	yaap::BaseRelationStats rel_stats{};
	(void) stats_provider.PopulateGetStats(stub_get, rel_stats);

	const std::vector<yaap::Expression *> empty_filters;
	const std::vector<yaap::Expression *> &filters =
		(req.filters != nullptr) ? *req.filters : empty_filters;

	std::vector<ParsedAtomPredicate> atoms;
	atoms.reserve(filters.size());
	for (const yaap::Expression *f : filters)
		atoms.push_back(ParseFilterAtom(f, req.table_index, num_cols, req.type_registry));

	/* Required projected columns for Index-Only Scan coverage check. */
	std::set<uint16_t> base_projected_cols;
	if (req.projected_columns != nullptr && !req.projected_columns->empty())
	{
		for (const auto &p : *req.projected_columns)
			if (p.index < num_cols)
				base_projected_cols.insert(static_cast<uint16_t>(p.index));
	}
	else
	{
		for (size_t c = 0; c < num_cols; ++c)
			if (!col_metas[c].dropped_or_virtual)
				base_projected_cols.insert(static_cast<uint16_t>(c));
	}

	/* Baseline Parallel Vectorized SeqScan cost (in abstract page-equivalent units). */
	const double cost_seq_scan = total_heap_pages * 1.0 + total_heap_tuples * 0.004;
	const double est_final_rows = std::max(
		1.0,
		req.estimated_output_rows > 0
			? std::min(total_heap_tuples, static_cast<double>(req.estimated_output_rows))
			: total_heap_tuples);
	const double sort_rows_for_cost = (req.order_req != nullptr && req.order_req->has_limit && req.order_req->limit_rows > 0)
		? static_cast<double>(std::min<uint64_t>(req.order_req->limit_rows, 1000000ull))
		: est_final_rows;
	const double cost_explicit_sort = (req.order_req != nullptr)
		? (16.0 + est_final_rows * 0.015 * std::max(1.0, std::log2(std::max(2.0, sort_rows_for_cost))))
		: 0.0;

	double best_total_cost = cost_seq_scan + cost_explicit_sort;
	yaap::TableAccessPath best_path{};

	auto build_residual_list = [&](const std::set<size_t> &covered) {
		std::vector<yaap::Expression *> res;
		for (size_t i = 0; i < filters.size(); ++i)
		{
			if (covered.count(i) == 0 && filters[i] != nullptr)
				res.push_back(filters[i]);
		}
		return res;
	};

	/* 3. Evaluate single-index paths (INDEX_ONLY_SCAN, INDEX_SCAN, single-leaf BITMAP_HEAP_SCAN,
	 *    and Phase 3 Order-Preserving INDEX_SCAN / INDEX_ONLY_SCAN). */
	std::vector<MatchedIndexPlan> bitmap_leaf_matches;
	bitmap_leaf_matches.reserve(candidates.size());

	for (size_t c = 0; c < candidates.size(); ++c)
	{
		const PgIndexCandidate &cand = candidates[c];
		const bool allow_empty = (req.order_req != nullptr && (!req.is_partitioned || req.partitions->size() == 1));
		MatchedIndexPlan match{};
		if (!MatchConjunctsToIndex(stats_provider, rel_stats, total_heap_tuples,
								   col_metas, cand, c, atoms, allow_empty, match))
			continue;

		const double est_idx_rows = std::max(1.0, match.tuple_selectivity * total_heap_tuples);
		const double est_idx_pages = std::max(1.0, match.index_range_selectivity * static_cast<double>(cand.index_pages) + 2.0);
		const double est_heap_pages = EstimateClusteredPagesWithSel(
			total_heap_pages, total_heap_tuples, est_idx_rows, match.lead_correlation);

		std::vector<yaap::Expression *> residuals = build_residual_list(match.covered_conjuncts);
		std::set<uint16_t> ios_needed_cols = base_projected_cols;
		for (const yaap::Expression *rf : residuals)
			CollectReferencedTableCols(rf, req.table_index, ios_needed_cols);
		std::vector<std::pair<uint16_t, uint16_t>> ios_col_map;
		const bool can_ios = cand.am_has_gettuple &&
			CheckIndexOnlyCoverage(cand, ios_needed_cols, ios_col_map);

		/* 3a. Unordered INDEX_ONLY_SCAN / INDEX_SCAN / single-index BITMAP_HEAP_SCAN (+ sort if order_req). */
		if (!match.keys.empty())
		{
			if (cand.am_has_getbitmap)
				bitmap_leaf_matches.push_back(match);

			/* Unordered Parallel Index-Only Scan */
			if (can_ios && (!req.is_partitioned || cand.am_can_parallel))
			{
				const double dirty_heap_pages = (1.0 - allvisfrac) * est_heap_pages;
				const double ios_scan_cost =
					est_idx_pages * 1.15 + dirty_heap_pages * 2.2 + est_idx_rows * 0.006;
				if (ios_scan_cost + cost_explicit_sort < best_total_cost * 0.92)
				{
					best_total_cost = ios_scan_cost + cost_explicit_sort;
					best_path = yaap::TableAccessPath{};
					best_path.method = yaap::TableAccessMethod::INDEX_ONLY_SCAN;
					best_path.direction = yaap::IndexScanDirection::FORWARD;
					best_path.preserves_order = false;
					best_path.index_id = cand.index_oid;
					best_path.index_name = cand.index_name;
					best_path.partition_index_ids = cand.partition_index_oids;
					best_path.index_keys = match.keys;
					best_path.index_only_col_map = ios_col_map;
					best_path.residual_filters = residuals;
					best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(est_idx_rows));
					best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(dirty_heap_pages));
				}
			}

			/* Unordered Parallel Index Scan (favored on clustered ranges & selective lookups). */
			if (cand.am_has_gettuple && est_heap_pages <= total_heap_pages * 0.25)
			{
				/* Mackert-Lohman interpolation: clustered TIDs read consecutive pages sequentially
				 * (1.0 * est_heap_pages) reusing the pinned buffer; uncorrelated TID streams pay
				 * per-tuple random page pins (2.1 * uncorr_probes) where BitmapHeapScan wins. */
				const double c2 = match.lead_correlation * match.lead_correlation;
				const double uncorr_probes = std::min(est_idx_rows, total_heap_pages * 4.0);
				const double heap_io_cost =
					c2 * (est_heap_pages * 1.0) + (1.0 - c2) * (uncorr_probes * 2.1);
				const double idx_scan_cost =
					est_idx_pages * 1.15 + heap_io_cost + est_idx_rows * 0.007;
				if (idx_scan_cost + cost_explicit_sort < best_total_cost * 0.92)
				{
					best_total_cost = idx_scan_cost + cost_explicit_sort;
					best_path = yaap::TableAccessPath{};
					best_path.method = yaap::TableAccessMethod::INDEX_SCAN;
					best_path.direction = yaap::IndexScanDirection::FORWARD;
					best_path.preserves_order = false;
					best_path.index_id = cand.index_oid;
					best_path.index_name = cand.index_name;
					best_path.partition_index_ids = cand.partition_index_oids;
					best_path.index_keys = match.keys;
					best_path.residual_filters = residuals;
					best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(est_idx_rows));
					best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(est_heap_pages));
				}
			}

			/* Single-Index Parallel Bitmap Heap Scan (sorted block order + ReadStream prefetch). */
			if (cand.am_has_getbitmap && est_heap_pages <= total_heap_pages * 0.55)
			{
				const double density = std::clamp(est_heap_pages / std::max(1.0, total_heap_pages), 0.0, 1.0);
				const double page_io_weight = 2.0 - 0.85 * std::sqrt(density);
				const double bitmap_startup = 14.0 + est_idx_rows * 0.0025;
				const double bmp_cost =
					bitmap_startup + est_idx_pages * 1.1 + est_heap_pages * page_io_weight + est_idx_rows * 0.006;
				if (bmp_cost + cost_explicit_sort < best_total_cost * 0.92)
				{
					best_total_cost = bmp_cost + cost_explicit_sort;
					best_path = yaap::TableAccessPath{};
					best_path.method = yaap::TableAccessMethod::BITMAP_HEAP_SCAN;
					best_path.index_id = cand.index_oid;
					best_path.index_name = cand.index_name;
					yaap::BitmapAccessNode leaf{};
					leaf.kind = yaap::BitmapNodeKind::INDEX_LEAF;
					leaf.index_id = cand.index_oid;
					leaf.index_name = cand.index_name;
					leaf.partition_index_ids = cand.partition_index_oids;
					leaf.keys = match.keys;
					best_path.bitmap_nodes.push_back(std::move(leaf));
					best_path.bitmap_root = 0;
					best_path.residual_filters = residuals;
					best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(est_idx_rows));
					best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(est_heap_pages));
				}
			}
		}

		/* 3b. Phase 3: Order-Preserving Index Scan / Index-Only Scan (elides PhysicalOrderBy!). */
		if (req.order_req != nullptr && (!req.is_partitioned || req.partitions->size() == 1))
		{
			yaap::IndexScanDirection ord_dir = yaap::IndexScanDirection::FORWARD;
			if (CheckIndexSatisfiesOrder(cand, match, *req.order_req, col_metas, atoms, ord_dir))
			{
				double scan_fraction = 1.0;
				if (req.order_req->has_limit)
				{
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

				/* Selective scans (< 2048 rows) already run on 1 worker in ExecIndexScan::ComputeDesiredWorkers;
				 * ramp the single-worker serialization penalty smoothly up to 2.4x for large ordered scans. */
				const double single_worker_factor =
					1.0 + 1.4 * std::clamp((ord_idx_rows - 2048.0) / 16384.0, 0.0, 1.0);
				double ord_cost = 0.0;
				yaap::TableAccessMethod ord_method = yaap::TableAccessMethod::INDEX_SCAN;
				if (can_ios)
				{
					ord_method = yaap::TableAccessMethod::INDEX_ONLY_SCAN;
					const double dirty_pages = (1.0 - allvisfrac) * ord_heap_pages;
					ord_cost = single_worker_factor *
						(ord_idx_pages * 1.1 + dirty_pages * 2.2 + ord_idx_rows * 0.006);
				}
				else
				{
					const double c2 = match.lead_correlation * match.lead_correlation;
					const double uncorr_probes = std::min(ord_idx_rows, total_heap_pages * 4.0);
					const double heap_io_cost =
						c2 * (ord_heap_pages * 1.0) + (1.0 - c2) * (uncorr_probes * 2.1);
					ord_cost = single_worker_factor *
						(ord_idx_pages * 1.1 + heap_io_cost + ord_idx_rows * 0.008);
				}

				/*Zero sort cost because PhysicalOrderBy is elided! */
				if (ord_cost < best_total_cost * 0.95)
				{
					best_total_cost = ord_cost;
					best_path = yaap::TableAccessPath{};
					best_path.method = ord_method;
					best_path.direction = ord_dir;
					best_path.preserves_order = true;
					best_path.index_id = cand.index_oid;
					best_path.index_name = cand.index_name;
					best_path.partition_index_ids = cand.partition_index_oids;
					best_path.index_keys = match.keys;
					if (can_ios)
						best_path.index_only_col_map = ios_col_map;
					best_path.residual_filters = residuals;
					best_path.estimated_index_rows = static_cast<uint64_t>(std::ceil(ord_idx_rows));
					best_path.estimated_heap_pages = static_cast<uint32_t>(std::ceil(ord_heap_pages));
				}
			}
		}
	}

	/* 4. Multi-Index BITMAP_AND + Disjunctive BITMAP_OR Tree Synthesis (Phase 1). */
	{
		struct BitmapComponent {
			std::vector<yaap::BitmapAccessNode> local_nodes;
			uint32_t                            local_root = 0;
			std::string                         label;
			std::set<size_t>                    exact_conjuncts;
			std::set<size_t>                    touched_conjuncts;
			double                              selectivity = 1.0;
			double                              index_build_cost = 0.0;
		};

		std::vector<BitmapComponent> components;
		for (const auto &m : bitmap_leaf_matches)
		{
			const auto &cand = candidates[m.cand_idx];
			BitmapComponent comp{};
			yaap::BitmapAccessNode leaf{};
			leaf.kind = yaap::BitmapNodeKind::INDEX_LEAF;
			leaf.index_id = cand.index_oid;
			leaf.index_name = cand.index_name;
			leaf.partition_index_ids = cand.partition_index_oids;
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
		for (size_t f = 0; f < filters.size(); ++f)
		{
			if (filters[f] == nullptr ||
				filters[f]->type != yaap::ExpressionType::BOUND_CONJUNCTION ||
				atoms[f].kind == ParsedAtomPredicate::Kind::IN_LIST ||
				atoms[f].kind == ParsedAtomPredicate::Kind::SCALAR_CMP)
				continue;
			const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*filters[f]);
			if (conj.conjunction_kind != yaap::ConjunctionKind::OR)
				continue;

			std::vector<yaap::BitmapAccessNode> or_nodes;
			BuiltDisjunctiveBitmap built{};
			if (TrySynthesizeDisjunctiveBitmap(stats_provider, rel_stats, req.table_index, num_cols,
											   total_heap_tuples, col_metas, candidates,
											   req.type_registry, filters[f], 0, or_nodes, built))
			{
				BitmapComponent comp{};
				comp.local_nodes = std::move(or_nodes);
				comp.local_root = built.root_node_idx;
				comp.label = "bitmap_or";
				if (built.exact_cover)
					comp.exact_conjuncts.insert(f);
				comp.touched_conjuncts.insert(f);
				comp.selectivity = built.selectivity;
				const double est_r = std::max(1.0, built.selectivity * total_heap_tuples);
				comp.index_build_cost = 6.0 * static_cast<double>(comp.local_nodes.size()) + est_r * 0.002;
				components.push_back(std::move(comp));
			}
		}

		if (!components.empty())
		{
			std::sort(components.begin(), components.end(), [](const BitmapComponent &a, const BitmapComponent &b) {
				const double sa = a.index_build_cost + a.selectivity * 1000.0;
				const double sb = b.index_build_cost + b.selectivity * 1000.0;
				return sa < sb;
			});

			/* Greedy BITMAP_AND combination starting from best component. */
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

			while (chosen_comps.size() < kMaxBitmapAndArms)
			{
				size_t best_next = SIZE_MAX;
				double best_next_cost = cur_combo_cost;
				double best_next_sel = combined_sel;
				double best_next_bcost = combined_build_cost;

				for (size_t i = 1; i < components.size(); ++i)
				{
					if (std::find(chosen_comps.begin(), chosen_comps.end(), i) != chosen_comps.end())
						continue;
					bool adds_new = false;
					bool overlaps = false;
					for (size_t tc : components[i].touched_conjuncts)
					{
						if (used_conjuncts.count(tc) == 0)
							adds_new = true;
						else
							overlaps = true;
					}
					if (!adds_new || overlaps)
						continue;

					const double cand_sel = combined_sel * std::pow(std::clamp(components[i].selectivity, 1e-7, 1.0), 0.85);
					const double cand_bcost = combined_build_cost + components[i].index_build_cost + 2.5;
					const double cand_cost = eval_combo_cost(cand_sel, cand_bcost);
					if (cand_cost < best_next_cost * 0.90)
					{
						best_next = i;
						best_next_cost = cand_cost;
						best_next_sel = cand_sel;
						best_next_bcost = cand_bcost;
					}
				}

				if (best_next == SIZE_MAX)
					break;

				chosen_comps.push_back(best_next);
				for (size_t tc : components[best_next].touched_conjuncts)
					used_conjuncts.insert(tc);
				for (size_t ec : components[best_next].exact_conjuncts)
					exact_conjuncts.insert(ec);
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
				cur_combo_cost + cost_explicit_sort < best_total_cost * 0.92)
			{
				best_total_cost = cur_combo_cost + cost_explicit_sort;
				best_path = yaap::TableAccessPath{};
				best_path.method = yaap::TableAccessMethod::BITMAP_HEAP_SCAN;

				std::vector<uint32_t> arm_roots;
				arm_roots.reserve(chosen_comps.size());
				for (size_t ci : chosen_comps)
				{
					const auto &comp = components[ci];
					const uint32_t base_off = static_cast<uint32_t>(best_path.bitmap_nodes.size());
					for (auto node : comp.local_nodes)
					{
						for (uint32_t &ch : node.children)
							ch += base_off;
						best_path.bitmap_nodes.push_back(std::move(node));
					}
					arm_roots.push_back(base_off + comp.local_root);
				}

				if (arm_roots.size() == 1)
				{
					best_path.bitmap_root = arm_roots[0];
					best_path.index_name = components[chosen_comps[0]].label;
				}
				else
				{
					yaap::BitmapAccessNode and_node{};
					and_node.kind = yaap::BitmapNodeKind::BITMAP_AND;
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

	if (!best_path.IsIndexOrBitmap())
		return false;

	/* Retain AccessShareLock until EOX on every index chosen for execution so
	 * concurrent DROP/REINDEX DDL cannot invalidate the plan before ExecutorRun. */
	InvokePgKernelCall([&]() {
		auto lock_index_until_eox = [](uint32_t raw_oid) {
			const Oid oid = static_cast<Oid>(raw_oid);
			if (!OidIsValid(oid))
				return;
			Relation irel = index_open(oid, AccessShareLock);
			index_close(irel, NoLock);
		};
		lock_index_until_eox(best_path.index_id);
		for (uint32_t pid : best_path.partition_index_ids)
			lock_index_until_eox(pid);
		for (const auto &bn : best_path.bitmap_nodes)
		{
			lock_index_until_eox(bn.index_id);
			for (uint32_t pid : bn.partition_index_ids)
				lock_index_until_eox(pid);
		}
	});

	out_path = std::move(best_path);
	return true;
}

}  // namespace yaap::postgres
