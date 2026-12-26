#include "postgres/catalog/partition_pruner.hpp"

extern "C" {
#include "postgres.h"
#include "access/relation.h"
#include "access/stratnum.h"
#include "catalog/pg_class.h"
#include "partitioning/partbounds.h"
#include "partitioning/partdesc.h"
#include "utils/lsyscache.h"
#include "utils/partcache.h"
#include "utils/rel.h"
}

#include <cmath>
#include <cstring>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/expression/expr_compiler.hpp"
#include "core/expression/expression.hpp"
#include "core/types/decimal.hpp"
#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/functions/function_binder.hpp"
#include "postgres/types/pg_edge_codec.hpp"

namespace yaap::postgres {

namespace {

enum class CmpPredKind : uint8_t {
	EQ = 0,
	LT,
	LE,
	GT,
	GE,
};

inline int32
ComparePartitionRboundDatum(FmgrInfo *partsupfunc,
							Oid *partcollation,
							Datum *rb_datums,
							PartitionRangeDatumKind *rb_kind,
							Datum *tuple_values,
							int n_tuple_values)
{
	return InvokePgKernelCall([&]() {
		return partition_rbound_datum_cmp(
			partsupfunc, partcollation, rb_datums, rb_kind, tuple_values, n_tuple_values);
	});
}

struct RawConstraint {
	size_t col_idx = 0;
	enum class Kind : uint8_t {
		CMP = 0,
		IS_NULL,
		IS_NOT_NULL,
		IN_LIST,
	} kind = Kind::CMP;
	CmpPredKind cmp_kind = CmpPredKind::EQ;
	uint32_t collation_id = 0;
	yaap::core::Value value;
	std::vector<yaap::core::Value> in_values;
	bool in_has_null = false;
	bool always_false = false;
};

CmpPredKind
FlipCmpKind(CmpPredKind k) noexcept
{
	switch (k)
	{
		case CmpPredKind::LT: return CmpPredKind::GT;
		case CmpPredKind::LE: return CmpPredKind::GE;
		case CmpPredKind::GT: return CmpPredKind::LT;
		case CmpPredKind::GE: return CmpPredKind::LE;
		case CmpPredKind::EQ: return CmpPredKind::EQ;
	}
	return CmpPredKind::EQ;
}

bool
MapFnToCmpKind(const yaap::BoundFunctionExpression &fn, CmpPredKind &out_kind) noexcept
{
	if (fn.function_name == "=" || fn.function_name == "==")
	{
		out_kind = CmpPredKind::EQ;
		return true;
	}
	if (fn.function_name == "<")
	{
		out_kind = CmpPredKind::LT;
		return true;
	}
	if (fn.function_name == "<=")
	{
		out_kind = CmpPredKind::LE;
		return true;
	}
	if (fn.function_name == ">")
	{
		out_kind = CmpPredKind::GT;
		return true;
	}
	if (fn.function_name == ">=")
	{
		out_kind = CmpPredKind::GE;
		return true;
	}
	return false;
}

bool
TryResolveConstOrRuntime(const yaap::Expression *expr,
						   const yaap::core::RuntimeValueResolver *runtime_resolver,
						   yaap::core::Value &out_val)
{
	if (expr == nullptr)
		return false;
	if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
	{
		out_val = static_cast<const yaap::BoundConstantExpression *>(expr)->val;
		return true;
	}
	if (runtime_resolver != nullptr && (*runtime_resolver) &&
		(expr->type == yaap::ExpressionType::BOUND_SQL_VALUE ||
		 expr->type == yaap::ExpressionType::BOUND_PARAM))
	{
		return (*runtime_resolver)(*expr, out_val);
	}
	return false;
}

uint32_t
EffectivePredCollation(const yaap::BoundFunctionExpression &fn,
					   const yaap::BoundColumnRefExpression &col,
					   const yaap::Expression *other_arg) noexcept
{
	if (fn.bound_fn.provider == yaap::core::FunctionProviderKind::HOST_ADAPTER &&
		IsPgScalarFuncPayload(fn.bound_fn.host_payload.data(), fn.bound_fn.host_payload.size()))
	{
		PgFuncBindingPayload payload{};
		std::memcpy(&payload, fn.bound_fn.host_payload.data(), sizeof(payload));
		if (payload.input_collid != 0)
			return payload.input_collid;
	}
	if (other_arg != nullptr &&
		other_arg->return_type.collation_tag != 0 &&
		col.return_type.collation_tag != 0 &&
		other_arg->return_type.collation_tag != col.return_type.collation_tag)
	{
		return 0;
	}
	return col.return_type.collation_tag;
}

bool
ExtractSingleComparison(const yaap::Expression *expr,
					  yaap::TableIndex scan_table_index,
					  const yaap::core::RuntimeValueResolver *runtime_resolver,
					  RawConstraint &out)
{
	if (expr == nullptr || expr->type != yaap::ExpressionType::BOUND_FUNCTION)
		return false;

	const auto &fn = static_cast<const yaap::BoundFunctionExpression &>(*expr);
	if (fn.children.size() == 1 &&
		fn.bound_fn.IsValid() &&
		(fn.bound_fn.native_kernel_id == yaap::core::NativeKernelId::kIsNull ||
		 fn.bound_fn.native_kernel_id == yaap::core::NativeKernelId::kIsNotNull))
	{
		const yaap::Expression *arg = fn.children[0].get();
		if (arg == nullptr || arg->type != yaap::ExpressionType::BOUND_COLUMN_REF)
			return false;
		const auto *col = static_cast<const yaap::BoundColumnRefExpression *>(arg);
		if (col->binding.table_index != scan_table_index)
			return false;
		out = RawConstraint{};
		out.col_idx = col->binding.column_index.index;
		out.kind = (fn.bound_fn.native_kernel_id == yaap::core::NativeKernelId::kIsNull)
			? RawConstraint::Kind::IS_NULL
			: RawConstraint::Kind::IS_NOT_NULL;
		return true;
	}

	CmpPredKind cmp_kind = CmpPredKind::EQ;
	if (fn.children.size() != 2 || !MapFnToCmpKind(fn, cmp_kind))
		return false;

	const yaap::Expression *lhs = fn.children[0].get();
	const yaap::Expression *rhs = fn.children[1].get();
	const yaap::BoundColumnRefExpression *col = nullptr;
	const yaap::Expression *other_arg = nullptr;
	yaap::core::Value val;

	if (lhs != nullptr && lhs->type == yaap::ExpressionType::BOUND_COLUMN_REF &&
		TryResolveConstOrRuntime(rhs, runtime_resolver, val))
	{
		col = static_cast<const yaap::BoundColumnRefExpression *>(lhs);
		other_arg = rhs;
	}
	else if (rhs != nullptr && rhs->type == yaap::ExpressionType::BOUND_COLUMN_REF &&
			 TryResolveConstOrRuntime(lhs, runtime_resolver, val))
	{
		col = static_cast<const yaap::BoundColumnRefExpression *>(rhs);
		other_arg = lhs;
		cmp_kind = FlipCmpKind(cmp_kind);
	}
	else
	{
		return false;
	}

	if (col->binding.table_index != scan_table_index)
		return false;

	out = RawConstraint{};
	out.col_idx = col->binding.column_index.index;
	out.kind = RawConstraint::Kind::CMP;
	out.cmp_kind = cmp_kind;
	out.collation_id = EffectivePredCollation(fn, *col, other_arg);
	out.always_false = val.IsNull();
	out.value = std::move(val);
	return true;
}

bool
ExtractOrInConstraint(const yaap::BoundConjunctionExpression &or_expr,
					  yaap::TableIndex scan_table_index,
					  const yaap::core::RuntimeValueResolver *runtime_resolver,
					  RawConstraint &out)
{
	if (or_expr.conjunction_kind != yaap::ConjunctionKind::OR || or_expr.children.empty())
		return false;

	out = RawConstraint{};
	out.kind = RawConstraint::Kind::IN_LIST;
	bool col_set = false;

	for (const auto &ch : or_expr.children)
	{
		RawConstraint item;
		if (!ExtractSingleComparison(ch.get(), scan_table_index, runtime_resolver, item))
			return false;
		if (!col_set)
		{
			out.col_idx = item.col_idx;
			out.collation_id = item.collation_id;
			col_set = true;
		}
		else if (item.col_idx != out.col_idx)
		{
			return false;
		}

		if (item.kind == RawConstraint::Kind::CMP && item.cmp_kind == CmpPredKind::EQ)
		{
			if (item.always_false)
				continue; /* `x = NULL` inside OR never matches */
			if (item.collation_id != out.collation_id)
				return false;
			out.in_values.push_back(std::move(item.value));
		}
		else if (item.kind == RawConstraint::Kind::IS_NULL)
		{
			out.in_has_null = true;
		}
		else
		{
			return false;
		}
	}
	if (!col_set)
		return false;
	if (out.in_values.empty() && !out.in_has_null)
		out.always_false = true;
	return true;
}

void
CollectConstraintsRecursive(const yaap::Expression *expr,
							yaap::TableIndex scan_table_index,
							const yaap::core::RuntimeValueResolver *runtime_resolver,
							std::vector<RawConstraint> &out,
							std::vector<const yaap::BoundConjunctionExpression *> &out_general_ors,
							bool &out_impossible)
{
	if (expr == nullptr || out_impossible)
		return;

	if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const yaap::BoundConstantExpression *>(expr);
		if (c->val.IsNull() ||
			(c->val.type().id == yaap::core::LogicalTypeId::BOOLEAN &&
			 c->val.HasInt64() && c->val.GetInt64() == 0))
		{
			out_impossible = true;
		}
		return;
	}

	if (runtime_resolver != nullptr && (*runtime_resolver) &&
		(expr->type == yaap::ExpressionType::BOUND_SQL_VALUE ||
		 expr->type == yaap::ExpressionType::BOUND_PARAM))
	{
		yaap::core::Value rv;
		if ((*runtime_resolver)(*expr, rv))
		{
			if (rv.IsNull() ||
				(rv.type().id == yaap::core::LogicalTypeId::BOOLEAN &&
				 rv.HasInt64() && rv.GetInt64() == 0))
			{
				out_impossible = true;
			}
		}
		return;
	}

	if (expr->type == yaap::ExpressionType::BOUND_CONJUNCTION)
	{
		const auto &conj = static_cast<const yaap::BoundConjunctionExpression &>(*expr);
		if (conj.conjunction_kind == yaap::ConjunctionKind::AND)
		{
			for (const auto &ch : conj.children)
				CollectConstraintsRecursive(
					ch.get(), scan_table_index, runtime_resolver, out, out_general_ors, out_impossible);
			return;
		}
		if (conj.conjunction_kind == yaap::ConjunctionKind::OR)
		{
			RawConstraint in_c;
			if (ExtractOrInConstraint(conj, scan_table_index, runtime_resolver, in_c))
			{
				if (in_c.always_false)
					out_impossible = true;
				else
					out.push_back(std::move(in_c));
			}
			else if (!conj.children.empty())
			{
				out_general_ors.push_back(&conj);
			}
		}
		return;
	}

	RawConstraint single;
	if (ExtractSingleComparison(expr, scan_table_index, runtime_resolver, single))
	{
		if (single.always_false)
			out_impossible = true;
		else
			out.push_back(std::move(single));
	}
}

bool
CollationMatchesKey(Oid part_coll, uint32_t pred_coll, Oid part_typid) noexcept
{
	/* For collatable string types require exact collation match; non-collatable
	 * types have InvalidOid on both sides. */
	if (OidIsValid(part_coll))
		return pred_coll == static_cast<uint32_t>(part_coll);
	(void) part_typid;
	return true;
}

std::vector<int>
ComputeSurvivingChildIndices(Relation rel,
							 TupleDesc root_td,
							 const std::vector<RawConstraint> &constraints,
							 const yaap::core::TypeRegistry &reg)
{
	PartitionDesc partdesc = InvokePgKernelCall([&]() {
		return RelationGetPartitionDesc(rel, /*omit_detached=*/true);
	});
	PartitionKey key = InvokePgKernelCall([&]() { return RelationGetPartitionKey(rel); });
	if (partdesc == nullptr || partdesc->nparts <= 0)
		return {};
	if (key == nullptr || partdesc->boundinfo == nullptr)
	{
		std::vector<int> all(partdesc->nparts);
		for (int i = 0; i < partdesc->nparts; ++i)
			all[i] = i;
		return all;
	}

	PartitionBoundInfo boundinfo = partdesc->boundinfo;
	TupleDesc cur_td = RelationGetDescr(rel);

	/* Map each partition key slot k -> root parent 0-based col_idx (-1 if expr/unmapped). */
	std::vector<int> key_root_col(key->partnatts, -1);
	for (int k = 0; k < key->partnatts; ++k)
	{
		const AttrNumber cur_att = key->partattrs[k];
		if (cur_att <= 0 || cur_att > cur_td->natts)
			continue;
		Form_pg_attribute cur_attr = TupleDescAttr(cur_td, cur_att - 1);
		if (cur_attr->attisdropped)
			continue;
		if (rel->rd_rel->oid == RelationGetRelid(rel) && cur_td == root_td)
		{
			key_root_col[k] = cur_att - 1;
		}
		else
		{
			for (int r = 0; r < root_td->natts; ++r)
			{
				Form_pg_attribute r_attr = TupleDescAttr(root_td, r);
				if (!r_attr->attisdropped &&
					std::strcmp(NameStr(r_attr->attname), NameStr(cur_attr->attname)) == 0)
				{
					key_root_col[k] = r;
					break;
				}
			}
		}
	}

	auto make_all = [&]() {
		std::vector<int> all(partdesc->nparts);
		for (int i = 0; i < partdesc->nparts; ++i)
			all[i] = i;
		return all;
	};

	if (key->strategy == PARTITION_STRATEGY_LIST && key->partnatts == 1 && key_root_col[0] >= 0)
	{
		const int col0 = key_root_col[0];
		const Oid typid0 = key->parttypid[0];
		const int32 typmod0 = key->parttypmod[0];
		const Oid coll0 = key->partcollation[0];

		std::vector<bool> offset_ok(static_cast<size_t>(boundinfo->ndatums), true);
		bool null_ok = partition_bound_accepts_nulls(boundinfo);
		bool default_ok = partition_bound_has_default(boundinfo);

		for (const RawConstraint &c : constraints)
		{
			if (static_cast<int>(c.col_idx) != col0)
				continue;
			if (c.kind == RawConstraint::Kind::IS_NULL)
			{
				std::fill(offset_ok.begin(), offset_ok.end(), false);
				if (partition_bound_accepts_nulls(boundinfo))
					default_ok = false;
				continue;
			}
			if (c.kind == RawConstraint::Kind::IS_NOT_NULL)
			{
				null_ok = false;
				continue;
			}
			if (!CollationMatchesKey(coll0, c.collation_id, typid0))
				continue;

			if (c.kind == RawConstraint::Kind::IN_LIST)
			{
				std::vector<bool> step_off(static_cast<size_t>(boundinfo->ndatums), false);
				bool step_null = false;
				bool step_def = false;
				bool converted_all = true;

				if (c.in_has_null)
				{
					if (partition_bound_accepts_nulls(boundinfo))
						step_null = true;
					else
						step_def = partition_bound_has_default(boundinfo);
				}
				for (const auto &v : c.in_values)
				{
					Datum d = (Datum) 0;
					bool isnull = false;
					if (!PgEdgeCodec::ValueToDatum(v, typid0, typmod0, reg, d, isnull) || isnull)
					{
						converted_all = false;
						break;
					}
					bool is_equal = false;
					const int off = InvokePgKernelCall([&]() {
						return partition_list_bsearch(
							&key->partsupfunc[0], key->partcollation, boundinfo, d, &is_equal);
					});
					if (off >= 0 && is_equal)
						step_off[off] = true;
					else if (partition_bound_has_default(boundinfo))
						step_def = true;
				}
				if (!converted_all)
					continue;
				for (size_t i = 0; i < offset_ok.size(); ++i)
					offset_ok[i] = offset_ok[i] && step_off[i];
				null_ok = null_ok && step_null;
				default_ok = default_ok && step_def;
				continue;
			}

			/* CMP */
			Datum d = (Datum) 0;
			bool isnull = false;
			if (!PgEdgeCodec::ValueToDatum(c.value, typid0, typmod0, reg, d, isnull) || isnull)
				continue;

			std::vector<bool> step_off(static_cast<size_t>(boundinfo->ndatums), false);
			bool step_def = false;
			bool is_equal = false;
			int off = InvokePgKernelCall([&]() {
				return partition_list_bsearch(&key->partsupfunc[0], key->partcollation, boundinfo, d, &is_equal);
			});

			switch (c.cmp_kind)
			{
				case CmpPredKind::EQ:
					if (off >= 0 && is_equal)
						step_off[off] = true;
					else
						step_def = partition_bound_has_default(boundinfo);
					break;
				case CmpPredKind::GT:
				case CmpPredKind::GE:
				{
					const bool inclusive = (c.cmp_kind == CmpPredKind::GE);
					step_def = partition_bound_has_default(boundinfo);
					int minoff = 0;
					if (off >= 0)
						minoff = (!is_equal || !inclusive) ? off + 1 : off;
					for (int i = minoff; i < boundinfo->ndatums; ++i)
						step_off[i] = true;
					break;
				}
				case CmpPredKind::LT:
				case CmpPredKind::LE:
				{
					const bool inclusive = (c.cmp_kind == CmpPredKind::LE);
					step_def = partition_bound_has_default(boundinfo);
					int maxoff = off;
					if (maxoff >= 0 && is_equal && !inclusive)
						maxoff--;
					for (int i = 0; i <= maxoff; ++i)
						step_off[i] = true;
					break;
				}
			}

			for (size_t i = 0; i < offset_ok.size(); ++i)
				offset_ok[i] = offset_ok[i] && step_off[i];
			null_ok = false; /* strict comparison excludes NULL */
			default_ok = default_ok && step_def;
		}

		std::vector<bool> child_keep(static_cast<size_t>(partdesc->nparts), false);
		for (int i = 0; i < boundinfo->ndatums; ++i)
		{
			if (offset_ok[i] && boundinfo->indexes[i] >= 0)
				child_keep[boundinfo->indexes[i]] = true;
		}
		if (null_ok && boundinfo->null_index >= 0)
			child_keep[boundinfo->null_index] = true;
		if (default_ok && boundinfo->default_index >= 0)
			child_keep[boundinfo->default_index] = true;

		std::vector<int> out;
		for (int p = 0; p < partdesc->nparts; ++p)
			if (child_keep[p])
				out.push_back(p);
		return out;
	}

	if (key->strategy == PARTITION_STRATEGY_RANGE && key->partnatts >= 1 && key_root_col[0] >= 0)
	{
		const int col0 = key_root_col[0];
		const Oid typid0 = key->parttypid[0];
		const int32 typmod0 = key->parttypmod[0];
		const Oid coll0 = key->partcollation[0];
		const int partnatts = key->partnatts;

		const size_t n_offsets = static_cast<size_t>(boundinfo->ndatums) + 1;
		std::vector<bool> offset_ok(n_offsets, true);
		bool null_ok = partition_bound_has_default(boundinfo);

		for (const RawConstraint &c : constraints)
		{
			if (static_cast<int>(c.col_idx) != col0)
				continue;
			if (c.kind == RawConstraint::Kind::IS_NULL)
			{
				std::fill(offset_ok.begin(), offset_ok.end(), false);
				continue;
			}
			if (c.kind == RawConstraint::Kind::IS_NOT_NULL)
			{
				null_ok = false;
				continue;
			}
			if (!CollationMatchesKey(coll0, c.collation_id, typid0))
				continue;

			auto apply_range_cmp = [&](CmpPredKind ck, const yaap::core::Value &val,
									   std::vector<bool> &step_off, bool &ok_out) {
				ok_out = false;
				Datum d = (Datum) 0;
				bool isnull = false;
				if (!PgEdgeCodec::ValueToDatum(val, typid0, typmod0, reg, d, isnull) || isnull)
					return;
				step_off.assign(n_offsets, false);

				bool is_equal = false;
				int off = InvokePgKernelCall([&]() {
					return partition_range_datum_bsearch(
						key->partsupfunc, key->partcollation, boundinfo, 1, &d, &is_equal);
				});
				int minoff = 0;
				int maxoff = boundinfo->ndatums;

				switch (ck)
				{
					case CmpPredKind::EQ:
						if (off >= 0 && is_equal)
						{
							if (partnatts == 1)
							{
								minoff = off + 1;
								maxoff = off + 1;
							}
							else
							{
								int saved = off;
								while (off >= 1 &&
									   ComparePartitionRboundDatum(key->partsupfunc, key->partcollation,
											boundinfo->datums[off - 1], boundinfo->kind[off - 1], &d, 1) == 0)
									--off;
								if (boundinfo->kind[off][1] == PARTITION_RANGE_DATUM_MINVALUE)
									++off;
								minoff = off;
								off = saved;
								while (off < boundinfo->ndatums - 1 &&
									   ComparePartitionRboundDatum(key->partsupfunc, key->partcollation,
											boundinfo->datums[off + 1], boundinfo->kind[off + 1], &d, 1) == 0)
									++off;
								maxoff = off + 1;
							}
						}
						else
						{
							minoff = off + 1;
							maxoff = off + 1;
						}
						break;
					case CmpPredKind::GT:
					case CmpPredKind::GE:
					{
						const bool inclusive = (ck == CmpPredKind::GE);
						if (off < 0)
						{
							minoff = 0;
						}
						else if (is_equal && partnatts > 1)
						{
							if (inclusive)
							{
								while (off >= 1 &&
									   ComparePartitionRboundDatum(key->partsupfunc, key->partcollation,
											boundinfo->datums[off - 1], boundinfo->kind[off - 1], &d, 1) == 0)
									--off;
								minoff = (boundinfo->kind[off][1] == PARTITION_RANGE_DATUM_MINVALUE) ? off + 1 : off;
							}
							else
							{
								while (off < boundinfo->ndatums - 1 &&
									   ComparePartitionRboundDatum(key->partsupfunc, key->partcollation,
											boundinfo->datums[off + 1], boundinfo->kind[off + 1], &d, 1) == 0)
									++off;
								minoff = off + 1;
							}
						}
						else
						{
							minoff = off + 1;
						}
						break;
					}
					case CmpPredKind::LT:
					case CmpPredKind::LE:
					{
						const bool inclusive = (ck == CmpPredKind::LE);
						if (off >= 0)
						{
							if (is_equal && partnatts > 1)
							{
								if (inclusive)
								{
									while (off < boundinfo->ndatums - 1 &&
										   ComparePartitionRboundDatum(key->partsupfunc, key->partcollation,
												boundinfo->datums[off + 1], boundinfo->kind[off + 1], &d, 1) == 0)
										++off;
									maxoff = off + 1;
								}
								else
								{
									while (off >= 1 &&
										   ComparePartitionRboundDatum(key->partsupfunc, key->partcollation,
												boundinfo->datums[off - 1], boundinfo->kind[off - 1], &d, 1) == 0)
										--off;
									maxoff = off;
								}
							}
							else if (!is_equal || inclusive)
							{
								maxoff = off + 1;
							}
							else
							{
								maxoff = off;
							}
						}
						else
						{
							maxoff = off + 1;
						}
						break;
					}
				}

				if (minoff < boundinfo->ndatums && boundinfo->indexes[minoff] < 0 &&
					boundinfo->kind[minoff][0] == PARTITION_RANGE_DATUM_MINVALUE)
					minoff++;
				if (maxoff > 0 && maxoff <= boundinfo->ndatums && boundinfo->indexes[maxoff] < 0 &&
					boundinfo->kind[maxoff - 1][0] == PARTITION_RANGE_DATUM_MAXVALUE)
					maxoff--;

				for (int i = minoff; i <= maxoff && i < static_cast<int>(n_offsets); ++i)
					step_off[i] = true;
				ok_out = true;
			};

			if (c.kind == RawConstraint::Kind::IN_LIST)
			{
				std::vector<bool> union_off(n_offsets, false);
				bool step_null = c.in_has_null && partition_bound_has_default(boundinfo);
				bool converted_all = true;
				for (const auto &v : c.in_values)
				{
					std::vector<bool> item_off;
					bool item_ok = false;
					apply_range_cmp(CmpPredKind::EQ, v, item_off, item_ok);
					if (!item_ok)
					{
						converted_all = false;
						break;
					}
					for (size_t i = 0; i < n_offsets; ++i)
						union_off[i] = union_off[i] || item_off[i];
				}
				if (!converted_all)
					continue;
				for (size_t i = 0; i < n_offsets; ++i)
					offset_ok[i] = offset_ok[i] && union_off[i];
				null_ok = null_ok && step_null;
				continue;
			}

			std::vector<bool> step_off;
			bool step_ok = false;
			apply_range_cmp(c.cmp_kind, c.value, step_off, step_ok);
			if (!step_ok)
				continue;
			for (size_t i = 0; i < n_offsets; ++i)
				offset_ok[i] = offset_ok[i] && step_off[i];
			null_ok = false;
		}

		std::vector<bool> child_keep(static_cast<size_t>(partdesc->nparts), false);
		bool include_default = null_ok;
		for (int o = 0; o <= boundinfo->ndatums; ++o)
		{
			if (!offset_ok[o])
				continue;
			if (boundinfo->indexes[o] >= 0)
			{
				child_keep[boundinfo->indexes[o]] = true;
			}
			else
			{
				if (o == 0 && boundinfo->ndatums > 0 &&
					boundinfo->kind[0][0] == PARTITION_RANGE_DATUM_MINVALUE)
					continue;
				if (o == boundinfo->ndatums && boundinfo->ndatums > 0 &&
					boundinfo->kind[o - 1][0] == PARTITION_RANGE_DATUM_MAXVALUE)
					continue;
				include_default = true;
			}
		}
		if (include_default && boundinfo->default_index >= 0)
			child_keep[boundinfo->default_index] = true;

		std::vector<int> out;
		for (int p = 0; p < partdesc->nparts; ++p)
			if (child_keep[p])
				out.push_back(p);
		return out;
	}

	if (key->strategy == PARTITION_STRATEGY_HASH && key->partnatts >= 1)
	{
		for (int k = 0; k < key->partnatts; ++k)
		{
			if (key_root_col[k] < 0)
				return make_all();
		}

		if (key->partnatts == 1)
		{
			const int col0 = key_root_col[0];
			const Oid typid0 = key->parttypid[0];
			const int32 typmod0 = key->parttypmod[0];
			const Oid coll0 = key->partcollation[0];
			std::vector<bool> child_keep(static_cast<size_t>(partdesc->nparts), true);
			const int greatest_modulus = boundinfo->nindexes;

			for (const RawConstraint &c : constraints)
			{
				if (static_cast<int>(c.col_idx) != col0)
					continue;
				if (c.kind == RawConstraint::Kind::IS_NULL)
				{
					Datum d = (Datum) 0;
					bool isnull = true;
					const uint64 h = InvokePgKernelCall([&]() {
						return compute_partition_hash_value(
							1, key->partsupfunc, key->partcollation, &d, &isnull);
					});
					const int idx = boundinfo->indexes[h % greatest_modulus];
					for (int p = 0; p < partdesc->nparts; ++p)
						child_keep[p] = child_keep[p] && (p == idx);
					continue;
				}
				if (!CollationMatchesKey(coll0, c.collation_id, typid0))
					continue;
				if (c.kind == RawConstraint::Kind::CMP && c.cmp_kind == CmpPredKind::EQ)
				{
					Datum d = (Datum) 0;
					bool isnull = false;
					if (!PgEdgeCodec::ValueToDatum(c.value, typid0, typmod0, reg, d, isnull) || isnull)
						continue;
					const uint64 h = InvokePgKernelCall([&]() {
						return compute_partition_hash_value(
							1, key->partsupfunc, key->partcollation, &d, &isnull);
					});
					const int idx = boundinfo->indexes[h % greatest_modulus];
					for (int p = 0; p < partdesc->nparts; ++p)
						child_keep[p] = child_keep[p] && (p == idx);
				}
				else if (c.kind == RawConstraint::Kind::IN_LIST)
				{
					std::vector<bool> step_keep(static_cast<size_t>(partdesc->nparts), false);
					bool converted_all = true;
					if (c.in_has_null)
					{
						Datum d = (Datum) 0;
						bool isnull = true;
						const uint64 h = InvokePgKernelCall([&]() {
							return compute_partition_hash_value(
								1, key->partsupfunc, key->partcollation, &d, &isnull);
						});
						const int idx = boundinfo->indexes[h % greatest_modulus];
						if (idx >= 0)
							step_keep[idx] = true;
					}
					for (const auto &v : c.in_values)
					{
						Datum d = (Datum) 0;
						bool isnull = false;
						if (!PgEdgeCodec::ValueToDatum(v, typid0, typmod0, reg, d, isnull) || isnull)
						{
							converted_all = false;
							break;
						}
						const uint64 h = InvokePgKernelCall([&]() {
							return compute_partition_hash_value(
								1, key->partsupfunc, key->partcollation, &d, &isnull);
						});
						const int idx = boundinfo->indexes[h % greatest_modulus];
						if (idx >= 0)
							step_keep[idx] = true;
					}
					if (!converted_all)
						continue;
					for (int p = 0; p < partdesc->nparts; ++p)
						child_keep[p] = child_keep[p] && step_keep[p];
				}
			}

			std::vector<int> out;
			for (int p = 0; p < partdesc->nparts; ++p)
				if (child_keep[p])
					out.push_back(p);
			return out;
		}
		else
		{
			/* Multi-column HASH pruning: requires every key column to have an EQ or IS NULL constraint. */
			std::vector<Datum> values(key->partnatts, (Datum) 0);
			std::vector<uint8_t> isnull(key->partnatts, 0);
			bool all_bound = true;
			for (int k = 0; k < key->partnatts; ++k)
			{
				bool found_k = false;
				for (const RawConstraint &c : constraints)
				{
					if (static_cast<int>(c.col_idx) != key_root_col[k])
						continue;
					if (c.kind == RawConstraint::Kind::IS_NULL)
					{
						isnull[k] = 1;
						found_k = true;
						break;
					}
					if (c.kind == RawConstraint::Kind::CMP &&
						c.cmp_kind == CmpPredKind::EQ &&
						CollationMatchesKey(key->partcollation[k], c.collation_id, key->parttypid[k]))
					{
						bool d_null = false;
						if (PgEdgeCodec::ValueToDatum(
								c.value, key->parttypid[k], key->parttypmod[k], reg, values[k], d_null) &&
							!d_null)
						{
							isnull[k] = 0;
							found_k = true;
							break;
						}
					}
				}
				if (!found_k)
				{
					all_bound = false;
					break;
				}
			}
			if (all_bound)
			{
				bool null_flags[PARTITION_MAX_KEYS]{};
				if (key->partnatts <= PARTITION_MAX_KEYS)
				{
					for (int k = 0; k < key->partnatts; ++k)
						null_flags[k] = (isnull[k] != 0);
					const uint64 h = InvokePgKernelCall([&]() {
						return compute_partition_hash_value(
							key->partnatts, key->partsupfunc, key->partcollation, values.data(), null_flags);
					});
					const int idx = boundinfo->indexes[h % boundinfo->nindexes];
					if (idx >= 0)
						return {idx};
					return {};
				}
			}
		}
	}

	return make_all();
}

void
CollectSurvivingLeafOids(Relation cur_rel,
						 TupleDesc root_td,
						 const std::vector<RawConstraint> &constraints,
						 const yaap::core::TypeRegistry &reg,
						 std::unordered_set<Oid> &out_oids)
{
	if (cur_rel == nullptr || cur_rel->rd_rel == nullptr)
		return;
	if (cur_rel->rd_rel->relkind != RELKIND_PARTITIONED_TABLE)
	{
		out_oids.insert(RelationGetRelid(cur_rel));
		return;
	}

	PartitionDesc partdesc = InvokePgKernelCall([&]() {
		return RelationGetPartitionDesc(cur_rel, /*omit_detached=*/true);
	});
	if (partdesc == nullptr || partdesc->nparts <= 0)
		return;

	const std::vector<int> surviving_idx = ComputeSurvivingChildIndices(cur_rel, root_td, constraints, reg);
	for (int idx : surviving_idx)
	{
		if (idx < 0 || idx >= partdesc->nparts)
			continue;
		const Oid child_oid = partdesc->oids[idx];
		ScopedRelation child_guard = ScopedRelation::OpenRetainLock(child_oid, AccessShareLock);
		if (child_guard)
			CollectSurvivingLeafOids(child_guard.get(), root_td, constraints, reg, out_oids);
	}
}

bool
TryPruneExprSurvivingLeafOids(Relation parent,
							  TupleDesc root_td,
							  const yaap::Expression *expr,
							  yaap::TableIndex scan_table_index,
							  const yaap::core::TypeRegistry &reg,
							  const yaap::core::RuntimeValueResolver *runtime_resolver,
							  size_t total_in_partitions,
							  std::unordered_set<Oid> &out_oids,
							  int depth = 0)
{
	if (expr == nullptr || depth > 4)
		return false;

	std::vector<RawConstraint> constraints;
	std::vector<const yaap::BoundConjunctionExpression *> general_ors;
	bool impossible = false;
	CollectConstraintsRecursive(
		expr, scan_table_index, runtime_resolver, constraints, general_ors, impossible);
	if (impossible)
	{
		out_oids.clear();
		return true;
	}

	bool have_set = false;
	std::unordered_set<Oid> cur_oids;
	if (!constraints.empty())
	{
		CollectSurvivingLeafOids(parent, root_td, constraints, reg, cur_oids);
		have_set = true;
	}

	for (const auto *or_conj : general_ors)
	{
		if (or_conj == nullptr || or_conj->children.empty() || or_conj->children.size() > 64)
			continue;
		std::unordered_set<Oid> union_oids;
		bool all_branches_prunable = true;
		for (const auto &branch : or_conj->children)
		{
			std::unordered_set<Oid> branch_oids;
			if (!TryPruneExprSurvivingLeafOids(
					parent, root_td, branch.get(), scan_table_index, reg,
					runtime_resolver, total_in_partitions, branch_oids, depth + 1))
			{
				all_branches_prunable = false;
				break;
			}
			union_oids.insert(branch_oids.begin(), branch_oids.end());
			if (total_in_partitions > 0 && union_oids.size() >= total_in_partitions)
			{
				all_branches_prunable = false;
				break;
			}
		}
		if (!all_branches_prunable)
			continue;
		if (!have_set)
		{
			cur_oids = std::move(union_oids);
			have_set = true;
		}
		else
		{
			for (auto it = cur_oids.begin(); it != cur_oids.end();)
			{
				if (union_oids.count(*it) == 0)
					it = cur_oids.erase(it);
				else
					++it;
			}
		}
		if (cur_oids.empty())
		{
			out_oids.clear();
			return true;
		}
	}

	if (!have_set)
		return false;
	out_oids = std::move(cur_oids);
	return true;
}

}  // namespace

std::vector<yaap::PartitionLeafSpec>
PrunePartitionedTableScan(uint32_t parent_relid,
						  const std::vector<yaap::Expression *> &filters,
						  yaap::TableIndex scan_table_index,
						  const yaap::core::TypeRegistry &type_registry,
						  const std::vector<yaap::PartitionLeafSpec> &in_partitions,
						  const yaap::core::RuntimeValueResolver *runtime_resolver)
{
	if (parent_relid == 0 || in_partitions.empty() || filters.empty())
		return in_partitions;

	ScopedRelation parent_guard = ScopedRelation::OpenRetainLock(static_cast<Oid>(parent_relid), AccessShareLock);
	Relation parent = parent_guard.get();
	if (parent == nullptr || parent->rd_rel == nullptr ||
		parent->rd_rel->relkind != RELKIND_PARTITIONED_TABLE)
		return in_partitions;

	std::vector<RawConstraint> constraints;
	std::vector<const yaap::BoundConjunctionExpression *> general_ors;
	bool impossible = false;
	for (const yaap::Expression *f : filters)
	{
		CollectConstraintsRecursive(
			f, scan_table_index, runtime_resolver, constraints, general_ors, impossible);
		if (impossible)
			return {};
	}
	if (constraints.empty() && general_ors.empty())
		return in_partitions;

	TupleDesc root_td = RelationGetDescr(parent);
	bool have_set = false;
	std::unordered_set<Oid> surviving_oids;
	if (!constraints.empty())
	{
		CollectSurvivingLeafOids(parent, root_td, constraints, type_registry, surviving_oids);
		have_set = true;
	}
	for (const auto *or_conj : general_ors)
	{
		std::unordered_set<Oid> or_oids;
		if (!TryPruneExprSurvivingLeafOids(
				parent, root_td, or_conj, scan_table_index, type_registry,
				runtime_resolver, in_partitions.size(), or_oids, 0))
		{
			continue;
		}
		if (!have_set)
		{
			surviving_oids = std::move(or_oids);
			have_set = true;
		}
		else
		{
			for (auto it = surviving_oids.begin(); it != surviving_oids.end();)
			{
				if (or_oids.count(*it) == 0)
					it = surviving_oids.erase(it);
				else
					++it;
			}
		}
		if (surviving_oids.empty())
			return {};
	}
	if (!have_set)
		return in_partitions;

	std::vector<yaap::PartitionLeafSpec> out;
	out.reserve(in_partitions.size());
	for (const auto &leaf : in_partitions)
	{
		if (surviving_oids.count(static_cast<Oid>(leaf.relid)) > 0)
			out.push_back(leaf);
	}
	return out;
}

std::vector<yaap::PartitionLeafSpec>
PgPartitionPruner::PruneLogicalGet(const yaap::LogicalGet &get) const
{
	if (!get.is_partitioned || get.partitions.empty() || get.filters.empty())
		return get.partitions;

	std::vector<yaap::Expression *> filter_ptrs;
	filter_ptrs.reserve(get.filters.size());
	for (const auto &filter : get.filters)
	{
		if (filter != nullptr)
			filter_ptrs.push_back(filter.get());
	}
	if (filter_ptrs.empty())
		return get.partitions;

	return PrunePartitionedTableScan(
		get.relid,
		filter_ptrs,
		get.table_index,
		type_registry_,
		get.partitions,
		/*runtime_resolver=*/nullptr);
}

}  // namespace yaap::postgres
