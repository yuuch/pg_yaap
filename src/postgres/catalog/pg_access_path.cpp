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

#include "optimizer/physical/access_path_cost_model.hpp"
#include "postgres/compat/pg_compat.h"
#include "postgres/catalog/pg_access_path.hpp"
#include "postgres/catalog/pg_stats_provider.hpp"
#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/functions/function_binder.hpp"
#include "postgres/types/pg_edge_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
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
			InvokePgCleanupNoThrow([r, lm]() { index_close(r, lm); });
		}
	}

	Relation get() const noexcept { return rel_; }
	explicit operator bool() const noexcept { return rel_ != nullptr; }

private:
	Relation rel_ = nullptr;
	LOCKMODE lockmode_ = AccessShareLock;
};

struct PgIndexKeyOpfamilyMeta {
	Oid   opfamily = InvalidOid;
	Oid   opcintype = InvalidOid;
	Oid   collation = InvalidOid;
	int16 indoption = 0;
};

struct PgIndexCatalogEntry {
	yaap::CandidateIndexMeta            meta;
	std::vector<PgIndexKeyOpfamilyMeta> key_opfamilies;
};

bool
ExtractSingleIndexCandidate(Relation idx_rel,
							const std::vector<int32_t> *leaf_to_parent_col,
							size_t num_parent_cols,
							PgIndexCatalogEntry &out)
{
	if (idx_rel == nullptr || idx_rel->rd_rel == nullptr || idx_rel->rd_index == nullptr)
		return false;
	if (idx_rel->rd_rel->relam != BTREE_AM_OID)
		return false;

	Form_pg_index idx_form = idx_rel->rd_index;
	if (!idx_form->indisvalid || !idx_form->indisready || !idx_form->indislive)
		return false;

	const bool has_pred_or_expr = InvokePgKernelCall([&]() {
		if (idx_rel->rd_indextuple == nullptr)
			return true;
		return !heap_attisnull(idx_rel->rd_indextuple, Anum_pg_index_indpred, nullptr) ||
			   !heap_attisnull(idx_rel->rd_indextuple, Anum_pg_index_indexprs, nullptr);
	});
	if (has_pred_or_expr)
		return false;

	const IndexAmRoutine *am = idx_rel->rd_indam;
	if (am == nullptr || (am->amgettuple == nullptr && am->amgetbitmap == nullptr))
		return false;

	const int nkeys = idx_form->indnkeyatts;
	const int natts = idx_form->indnatts;
	if (nkeys <= 0 || natts < nkeys || natts > INDEX_MAX_KEYS)
		return false;

	out = PgIndexCatalogEntry{};
	out.meta.index_id = static_cast<uint32_t>(RelationGetRelid(idx_rel));
	out.meta.index_name = RelationGetRelationName(idx_rel);
	out.meta.is_unique = idx_form->indisunique;
	out.meta.can_order = am->amcanorder;
	out.meta.can_backward = am->amcanbackward;
	out.meta.can_parallel = am->amcanparallel;
	out.meta.has_tuple_scan = (am->amgettuple != nullptr);
	out.meta.has_bitmap_scan = (am->amgetbitmap != nullptr);
	out.meta.supports_array_search = am->amsearcharray;
	out.meta.supports_null_search = am->amsearchnulls;
	out.meta.index_pages = std::max<uint32_t>(
		1u,
		static_cast<uint32_t>(InvokePgKernelCall([&]() { return RelationGetNumberOfBlocks(idx_rel); })));

	out.meta.keys.reserve(static_cast<size_t>(nkeys));
	out.meta.all_attrs.reserve(static_cast<size_t>(natts));
	out.key_opfamilies.reserve(static_cast<size_t>(nkeys));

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
		out.meta.all_attrs.push_back(yaap::CandidateIndexAttrMeta{parent_col_idx, can_ret});

		if (a < nkeys)
		{
			const Oid coll = (idx_rel->rd_indcollation != nullptr)
				? idx_rel->rd_indcollation[a]
				: InvalidOid;
			const int16 indopt = (idx_rel->rd_indoption != nullptr)
				? idx_rel->rd_indoption[a]
				: 0;
			out.meta.keys.push_back(yaap::CandidateIndexKeyMeta{
				parent_col_idx,
				static_cast<uint32_t>(coll),
				(indopt & INDOPTION_DESC) != 0,
				(indopt & INDOPTION_NULLS_FIRST) != 0});
			out.key_opfamilies.push_back(PgIndexKeyOpfamilyMeta{
				idx_rel->rd_opfamily[a],
				idx_rel->rd_opcintype[a],
				coll,
				indopt});
		}
	}
	return true;
}

bool
IndexCandidatesCompatibleAcrossPartitions(
	const PgIndexCatalogEntry &a,
	const PgIndexCatalogEntry &b)
{
	if (a.meta.keys.size() != b.meta.keys.size() ||
		a.meta.all_attrs.size() != b.meta.all_attrs.size() ||
		a.meta.has_tuple_scan != b.meta.has_tuple_scan ||
		a.meta.has_bitmap_scan != b.meta.has_bitmap_scan ||
		a.meta.supports_array_search != b.meta.supports_array_search ||
		a.meta.supports_null_search != b.meta.supports_null_search)
		return false;

	for (size_t k = 0; k < a.meta.keys.size(); ++k)
	{
		if (a.meta.keys[k].table_col_idx != b.meta.keys[k].table_col_idx ||
			a.key_opfamilies[k].opfamily != b.key_opfamilies[k].opfamily ||
			a.key_opfamilies[k].opcintype != b.key_opfamilies[k].opcintype ||
			a.key_opfamilies[k].collation != b.key_opfamilies[k].collation ||
			a.key_opfamilies[k].indoption != b.key_opfamilies[k].indoption)
			return false;
	}
	for (size_t i = 0; i < a.meta.all_attrs.size(); ++i)
	{
		if (a.meta.all_attrs[i].table_col_idx != b.meta.all_attrs[i].table_col_idx ||
			a.meta.all_attrs[i].can_return != b.meta.all_attrs[i].can_return)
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

StrategyNumber
PgBtreeStrategyForCompareStrategy(yaap::AccessCompareStrategy strat) noexcept
{
	switch (strat)
	{
		case yaap::AccessCompareStrategy::LESS:
			return BTLessStrategyNumber;
		case yaap::AccessCompareStrategy::LESS_EQUAL:
			return BTLessEqualStrategyNumber;
		case yaap::AccessCompareStrategy::EQUAL:
			return BTEqualStrategyNumber;
		case yaap::AccessCompareStrategy::GREATER_EQUAL:
			return BTGreaterEqualStrategyNumber;
		case yaap::AccessCompareStrategy::GREATER:
			return BTGreaterStrategyNumber;
		case yaap::AccessCompareStrategy::INVALID:
			return InvalidStrategy;
	}
	return InvalidStrategy;
}

class PgAccessCatalogAdapter final : public yaap::AccessCatalogAdapter {
public:
	PgAccessCatalogAdapter(
		const PgStatsProvider &stats_provider,
		const yaap::BaseRelationStats &rel_stats,
		const std::vector<PgIndexCatalogEntry> &entries,
		const yaap::core::TypeRegistry *type_registry) noexcept
		: stats_provider_(stats_provider),
		  rel_stats_(rel_stats),
		  entries_(entries),
		  type_registry_(type_registry)
	{
	}

	uint32_t ResolveScalarOperandTypeTag(const yaap::Expression *expr) const noexcept override
	{
		if (expr == nullptr)
			return 0;
		if (expr->type == yaap::ExpressionType::BOUND_PARAM)
			return static_cast<const yaap::BoundParamExpression *>(expr)->type_tag;
		if (expr->type == yaap::ExpressionType::BOUND_SQL_VALUE)
			return static_cast<const yaap::BoundSqlValueExpression *>(expr)->type_tag;
		if (type_registry_ != nullptr)
		{
			const PgColumnCodecSpec spec = BuildColumnCodecSpec(expr->return_type, *type_registry_);
			if (OidIsValid(static_cast<Oid>(spec.host_type_tag)))
				return spec.host_type_tag;
		}
		return static_cast<uint32_t>(PgEdgeCodec::PgTypeOidForLogicalType(expr->return_type));
	}

	uint32_t ResolveComparisonCollationTag(
		const yaap::BoundFunctionExpression &fn,
		const yaap::BoundColumnRefExpression &col_ref,
		const yaap::Expression &val_expr) const noexcept override
	{
		if (fn.bound_fn.provider == yaap::core::FunctionProviderKind::HOST_ADAPTER &&
			IsPgScalarFuncPayload(fn.bound_fn.host_payload.data(), fn.bound_fn.host_payload.size()))
		{
			PgFuncBindingPayload payload{};
			std::memcpy(&payload, fn.bound_fn.host_payload.data(), sizeof(payload));
			if (OidIsValid(static_cast<Oid>(payload.input_collid)))
				return payload.input_collid;
		}
		if (col_ref.return_type.collation_tag != 0)
			return col_ref.return_type.collation_tag;
		if (val_expr.return_type.collation_tag != 0)
			return val_expr.return_type.collation_tag;
		return 0;
	}

	bool TryBindIndexKey(
		size_t cand_idx,
		size_t key_pos,
		const yaap::AccessAtomPredicate &atom,
		yaap::IndexScanKeyBound &out_bound) const override
	{
		if (cand_idx >= entries_.size() || key_pos >= entries_[cand_idx].meta.keys.size())
			return false;
		const auto &entry = entries_[cand_idx];
		const auto &km = entry.meta.keys[key_pos];
		const auto &opm = entry.key_opfamilies[key_pos];
		if (atom.table_col_idx != km.table_col_idx)
			return false;

		if (atom.kind == yaap::AccessAtomPredicate::Kind::IS_NULL ||
			atom.kind == yaap::AccessAtomPredicate::Kind::IS_NOT_NULL)
		{
			if (!entry.meta.supports_null_search)
				return false;
			out_bound = yaap::IndexScanKeyBound{};
			out_bound.kind = (atom.kind == yaap::AccessAtomPredicate::Kind::IS_NULL)
				? yaap::IndexKeyBoundKind::IS_NULL
				: yaap::IndexKeyBoundKind::IS_NOT_NULL;
			out_bound.index_attno = static_cast<uint16_t>(key_pos + 1);
			out_bound.table_col_idx = atom.table_col_idx;
			return true;
		}

		if (atom.kind != yaap::AccessAtomPredicate::Kind::SCALAR_CMP &&
			atom.kind != yaap::AccessAtomPredicate::Kind::IN_LIST)
			return false;
		if (atom.kind == yaap::AccessAtomPredicate::Kind::IN_LIST && !entry.meta.supports_array_search)
			return false;

		const StrategyNumber btree_strategy = PgBtreeStrategyForCompareStrategy(atom.strategy);
		if (btree_strategy == InvalidStrategy)
			return false;

		if (OidIsValid(opm.collation))
		{
			const Oid eff_pred_coll = OidIsValid(static_cast<Oid>(atom.pred_collation_tag))
				? static_cast<Oid>(atom.pred_collation_tag)
				: DEFAULT_COLLATION_OID;
			if (eff_pred_coll != opm.collation)
				return false;
		}

		const Oid rhs_type_oid = static_cast<Oid>(atom.rhs_type_tag);
		if (!OidIsValid(rhs_type_oid))
			return false;

		const Oid opno = InvokePgKernelCall([&]() {
			return get_opfamily_member(opm.opfamily, opm.opcintype, rhs_type_oid, btree_strategy);
		});
		if (!OidIsValid(opno))
			return false;
		const RegProcedure opfunc = InvokePgKernelCall([&]() {
			return get_opcode(opno);
		});
		if (!OidIsValid(opfunc))
			return false;

		Oid arr_oid = InvalidOid;
		if (atom.kind == yaap::AccessAtomPredicate::Kind::IN_LIST)
		{
			arr_oid = InvokePgKernelCall([&]() {
				return get_array_type(rhs_type_oid);
			});
			if (!OidIsValid(arr_oid))
				return false;
		}

		int16 rhs_typlen = 0;
		bool rhs_typbyval = false;
		char rhs_typalign = 'i';
		InvokePgKernelCall([&]() {
			get_typlenbyvalalign(rhs_type_oid, &rhs_typlen, &rhs_typbyval, &rhs_typalign);
		});

		auto host_binding = std::make_shared<PgIndexKeyBinding>();
		host_binding->strategy_num = static_cast<int16_t>(btree_strategy);
		host_binding->subtype_oid = (rhs_type_oid == opm.opcintype)
			? 0u
			: static_cast<uint32_t>(rhs_type_oid);
		host_binding->collation_oid = static_cast<uint32_t>(opm.collation);
		host_binding->op_func_oid = static_cast<uint32_t>(opfunc);
		host_binding->rhs_type_oid = static_cast<uint32_t>(rhs_type_oid);
		auto expr_typmod = [](const yaap::Expression *e) noexcept -> int32_t {
			if (e == nullptr)
				return -1;
			if (e->type == yaap::ExpressionType::BOUND_PARAM)
				return static_cast<const yaap::BoundParamExpression *>(e)->typmod;
			if (e->type == yaap::ExpressionType::BOUND_SQL_VALUE)
				return static_cast<const yaap::BoundSqlValueExpression *>(e)->typmod;
			return -1;
		};
		int32_t rhs_typmod = -1;
		if (!atom.args.empty())
		{
			const int32_t first_tm = expr_typmod(atom.args[0]);
			bool uniform_tm = (first_tm >= 0);
			for (size_t i = 1; uniform_tm && i < atom.args.size(); ++i)
				uniform_tm = (expr_typmod(atom.args[i]) == first_tm);
			if (uniform_tm)
				rhs_typmod = first_tm;
		}
		host_binding->rhs_typmod = rhs_typmod;
		host_binding->rhs_typlen = rhs_typlen;
		host_binding->rhs_typbyval = rhs_typbyval;
		host_binding->rhs_typalign = rhs_typalign;
		host_binding->array_type_oid = static_cast<uint32_t>(arr_oid);

		out_bound = yaap::IndexScanKeyBound{};
		out_bound.kind = (atom.kind == yaap::AccessAtomPredicate::Kind::IN_LIST)
			? yaap::IndexKeyBoundKind::IN_LIST
			: yaap::IndexKeyBoundKind::SCALAR_CMP;
		out_bound.index_attno = static_cast<uint16_t>(key_pos + 1);
		out_bound.table_col_idx = atom.table_col_idx;
		out_bound.args = atom.args;
		out_bound.host_key_binding = std::move(host_binding);
		return true;
	}

	double EstimateSingleConstSelectivity(
		uint16_t col_idx,
		const yaap::BoundConstantExpression *constant,
		const std::string &op_name) const override
	{
		const auto it = rel_stats_.column_stats.find(static_cast<size_t>(col_idx));
		if (it == rel_stats_.column_stats.end())
			return -1.0;
		return stats_provider_.EstimateComparisonSelectivity(it->second, constant, op_name);
	}

	double EstimateCombinedConstSelectivity(
		uint16_t col_idx,
		const std::vector<yaap::ColumnFilterConstraint> &constraints) const override
	{
		const auto it = rel_stats_.column_stats.find(static_cast<size_t>(col_idx));
		if (it == rel_stats_.column_stats.end())
			return -1.0;
		return stats_provider_.EstimateCombinedSelectivity(it->second, constraints);
	}

private:
	const PgStatsProvider                  &stats_provider_;
	const yaap::BaseRelationStats          &rel_stats_;
	const std::vector<PgIndexCatalogEntry> &entries_;
	const yaap::core::TypeRegistry         *type_registry_;
};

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
	yaap::RelationAccessCatalogSnapshot snapshot{};
	snapshot.default_collation_tag = static_cast<uint32_t>(DEFAULT_COLLATION_OID);
	snapshot.columns.resize(num_cols);

	std::vector<PgIndexCatalogEntry> entries;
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
			if (attr->attisdropped || pg_yaap_compat_att_is_generated_virtual(attr))
			{
				snapshot.columns[static_cast<size_t>(a)].dropped_or_virtual = true;
				continue;
			}
			snapshot.columns[static_cast<size_t>(a)].not_null =
				pg_yaap_attr_is_notnull(pg_yaap_tupdesc_attr(tupdesc, a));
			snapshot.columns[static_cast<size_t>(a)].correlation = LookupColumnCorrelation(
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
			snapshot.total_heap_pages = static_cast<double>(pages);
			snapshot.total_heap_tuples = std::max(1.0, tuples);
			weighted_vis_pages = snapshot.total_heap_pages * std::clamp(allvis, 0.0, 1.0);

			ScopedPgList idx_oids(InvokePgKernelCall([&]() { return RelationGetIndexList(rel); }));
			ListCell *lc = nullptr;
			foreach(lc, idx_oids.get())
			{
				const Oid idx_oid = lfirst_oid(lc);
				ScopedIndexRelation idx_rel(idx_oid, AccessShareLock);
				PgIndexCatalogEntry entry{};
				if (idx_rel && ExtractSingleIndexCandidate(idx_rel.get(), nullptr, num_cols, entry))
					entries.push_back(std::move(entry));
			}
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
				snapshot.total_heap_pages += static_cast<double>(pages);
				snapshot.total_heap_tuples += std::max(0.0, tuples);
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
					for (size_t pc = 0; pc < parts[0].parent_to_leaf_attno.size() && pc < num_cols; ++pc)
					{
						if (snapshot.columns[pc].correlation == 0.0 && parts[0].parent_to_leaf_attno[pc] > 0)
						{
							snapshot.columns[pc].correlation = LookupColumnCorrelation(
								static_cast<Oid>(parts[0].relid),
								static_cast<AttrNumber>(parts[0].parent_to_leaf_attno[pc]),
								false);
						}
					}
				}

				ScopedPgList leaf_idxs(InvokePgKernelCall([&]() {
					return RelationGetIndexList(leaf_guard.get());
				}));
				std::vector<PgIndexCatalogEntry> leaf_entries;
				ListCell *lc = nullptr;
				foreach(lc, leaf_idxs.get())
				{
					ScopedIndexRelation idx_rel(lfirst_oid(lc), AccessShareLock);
					if (!idx_rel)
						continue;
					if (p > 0 && idx_rel.get()->rd_index != nullptr)
					{
						const int lk = idx_rel.get()->rd_index->indnkeyatts;
						const int la = idx_rel.get()->rd_index->indnatts;
						bool shape_matches_any = false;
						for (const auto &base_e : entries)
						{
							if (static_cast<int>(base_e.meta.keys.size()) == lk &&
								static_cast<int>(base_e.meta.all_attrs.size()) == la)
							{
								shape_matches_any = true;
								break;
							}
						}
						if (!shape_matches_any)
							continue;
					}
					PgIndexCatalogEntry entry{};
					if (ExtractSingleIndexCandidate(idx_rel.get(), &leaf_to_parent, num_cols, entry))
						leaf_entries.push_back(std::move(entry));
				}

				if (p == 0)
				{
					for (auto &e : leaf_entries)
					{
						e.meta.partition_index_ids.reserve(parts.size());
						e.meta.partition_index_ids.push_back(e.meta.index_id);
						entries.push_back(std::move(e));
					}
				}
				else
				{
					std::vector<PgIndexCatalogEntry> surviving;
					surviving.reserve(entries.size());
					for (auto &base_e : entries)
					{
						for (const auto &lc_e : leaf_entries)
						{
							if (IndexCandidatesCompatibleAcrossPartitions(base_e, lc_e))
							{
								base_e.meta.partition_index_ids.push_back(lc_e.meta.index_id);
								base_e.meta.index_pages += lc_e.meta.index_pages;
								base_e.meta.is_unique = base_e.meta.is_unique && lc_e.meta.is_unique;
								surviving.push_back(std::move(base_e));
								break;
							}
						}
					}
					entries = std::move(surviving);
					if (entries.empty())
						return false;
				}
			}
			snapshot.total_heap_tuples = std::max(1.0, snapshot.total_heap_tuples);
		}
	}

	if (entries.empty())
		return false;

	const double min_pages_gate = (req.order_req != nullptr) ? 2.0 : 12.0;
	if (snapshot.total_heap_pages < min_pages_gate)
		return false;

	snapshot.all_visible_fraction = (snapshot.total_heap_pages > 0.0)
		? std::clamp(weighted_vis_pages / snapshot.total_heap_pages, 0.0, 1.0)
		: 0.0;

	/* 2. Populate column MCV/histogram stats and project summary fields into snapshot. */
	const auto &stats_provider = PgStatsProvider::Instance();
	yaap::LogicalGet stub_get(req.table_index, req.relid, "");
	stub_get.output_types = *req.column_types;
	stub_get.is_partitioned = req.is_partitioned;
	if (req.partitions != nullptr)
		stub_get.partitions = *req.partitions;
	stub_get.SetBaseCardinality(static_cast<size_t>(std::ceil(snapshot.total_heap_tuples)));
	yaap::BaseRelationStats rel_stats{};
	(void) stats_provider.PopulateGetStats(stub_get, rel_stats);

	for (const auto &[col_idx, cs] : rel_stats.column_stats)
	{
		if (col_idx < snapshot.columns.size())
		{
			snapshot.columns[col_idx].has_stats = true;
			snapshot.columns[col_idx].null_fraction = cs.null_fraction;
			snapshot.columns[col_idx].distinct_count = cs.distinct.distinct_count;
		}
	}

	snapshot.candidates.reserve(entries.size());
	for (const auto &e : entries)
		snapshot.candidates.push_back(e.meta);

	/* 3. Delegate access-path costing, order satisfaction, and Bitmap AND/OR synthesis
	 *    to the host-neutral optimizer physical cost model. */
	PgAccessCatalogAdapter adapter(stats_provider, rel_stats, entries, req.type_registry);
	yaap::TableAccessPath best_path{};
	if (!yaap::SelectOptimalTableAccessPath(req, snapshot, adapter, best_path) ||
		!best_path.IsIndexOrBitmap())
		return false;

	/* 4. Retain AccessShareLock until EOX on every index chosen for execution so
	 *    concurrent DROP/REINDEX DDL cannot invalidate the plan before ExecutorRun. */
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
