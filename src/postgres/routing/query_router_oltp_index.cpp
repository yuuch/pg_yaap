#include "postgres/routing/query_router_oltp_index.hpp"

extern "C" {
#include "postgres.h"
#include "access/htup_details.h"
#include "access/relation.h"
#include "access/transam.h"
#include "catalog/pg_am_d.h"
#include "catalog/pg_index.h"
#include "nodes/primnodes.h"
#include "parser/parsetree.h"
#include "utils/lsyscache.h"
#include "utils/rel.h"
}

#include <cstring>

#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/compat/pg_compat.h"

namespace yaap::postgres {

namespace {

#define YAAP_AUTO_ROUTING_MIN_INDEXED_OLTP_PAGES 1000
#define YAAP_OLTP_MAX_JOIN_RELS 4
#define YAAP_OLTP_MAX_TRACKED_ATTS 32

struct YaapOltpRelPreds {
	Index		rtindex;
	Oid			relid;
	AttrNumber	eq_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_eq_const;
	AttrNumber	lower_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_lower_const;
	AttrNumber	upper_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_upper_const;
	AttrNumber	eq_join_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	uint8		eq_join_partners[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_eq_join;
};

struct YaapOltpRelIndexSummary {
	bool		is_large;
	bool		selective_driving;
	int			num_unique_reqs;
	uint8		unique_req_masks[YAAP_OLTP_MAX_TRACKED_ATTS];
};

void
RecordAtt(AttrNumber *atts, int *count, AttrNumber attno)
{
	if (attno <= 0)
		return;
	for (int i = 0; i < *count; i++)
	{
		if (atts[i] == attno)
			return;
	}
	if (*count < YAAP_OLTP_MAX_TRACKED_ATTS)
		atts[(*count)++] = attno;
}

void
RecordJoinAtt(YaapOltpRelPreds *rp, AttrNumber attno, int partner_slot)
{
	const uint8 bit = (partner_slot >= 0 && partner_slot < 8)
		? static_cast<uint8>(1u << partner_slot)
		: 0;
	if (attno <= 0 || bit == 0)
		return;
	for (int i = 0; i < rp->num_eq_join; i++)
	{
		if (rp->eq_join_atts[i] == attno)
		{
			rp->eq_join_partners[i] |= bit;
			return;
		}
	}
	if (rp->num_eq_join < YAAP_OLTP_MAX_TRACKED_ATTS)
	{
		rp->eq_join_atts[rp->num_eq_join] = attno;
		rp->eq_join_partners[rp->num_eq_join] = bit;
		rp->num_eq_join++;
	}
}

uint8
JoinAttPartners(const YaapOltpRelPreds *rp, AttrNumber attno)
{
	for (int i = 0; i < rp->num_eq_join; i++)
	{
		if (rp->eq_join_atts[i] == attno)
			return rp->eq_join_partners[i];
	}
	return 0;
}

bool
HasAtt(const AttrNumber *atts, int count, AttrNumber attno)
{
	for (int i = 0; i < count; i++)
	{
		if (atts[i] == attno)
			return true;
	}
	return false;
}

const Node *
UnwrapRelabel(const Node *expr)
{
	while (expr != NULL && IsA(expr, RelabelType))
		expr = reinterpret_cast<const Node *>(reinterpret_cast<const RelabelType *>(expr)->arg);
	return expr;
}

bool
IsConstOrExternParam(const Node *expr)
{
	const Node *unwrapped = UnwrapRelabel(expr);
	if (unwrapped == NULL)
		return false;
	if (IsA(unwrapped, Const))
		return !reinterpret_cast<const Const *>(unwrapped)->constisnull;
	if (IsA(unwrapped, Param))
		return reinterpret_cast<const Param *>(unwrapped)->paramkind == PARAM_EXTERN;
	return false;
}

const Var *
ExtractBaseVar(const Node *expr)
{
	const Node *unwrapped = UnwrapRelabel(expr);
	if (unwrapped != NULL && IsA(unwrapped, Var))
	{
		const Var *v = reinterpret_cast<const Var *>(unwrapped);
		if (v->varlevelsup == 0 && v->varattno > 0)
			return v;
	}
	return NULL;
}

int
FindRelSlot(const YaapOltpRelPreds *rels, int nrels, Index rtindex)
{
	for (int i = 0; i < nrels; i++)
	{
		if (rels[i].rtindex == rtindex)
			return i;
	}
	return -1;
}

void
CollectOltpQuals(const Node *qual, YaapOltpRelPreds *rels, int nrels)
{
	if (qual == NULL)
		return;

	if (IsA(qual, List))
	{
		ListCell *lc;
		foreach(lc, reinterpret_cast<const List *>(qual))
			CollectOltpQuals(reinterpret_cast<const Node *>(lfirst(lc)), rels, nrels);
		return;
	}

	if (IsA(qual, BoolExpr))
	{
		const BoolExpr *be = reinterpret_cast<const BoolExpr *>(qual);
		if (be->boolop == AND_EXPR)
		{
			ListCell *lc;
			foreach(lc, be->args)
				CollectOltpQuals(reinterpret_cast<const Node *>(lfirst(lc)), rels, nrels);
		}
		return;
	}

	if (IsA(qual, OpExpr))
	{
		const OpExpr *op = reinterpret_cast<const OpExpr *>(qual);
		if (list_length(op->args) != 2)
			return;
		const Node *lhs = reinterpret_cast<const Node *>(linitial(op->args));
		const Node *rhs = reinterpret_cast<const Node *>(lsecond(op->args));
		ScopedPallocPtr<char> opname_guard(
			InvokePgKernelCall([&]() { return get_opname(op->opno); }));
		char *opname = opname_guard.get();
		if (opname == NULL)
			return;

		const Var *lvar = ExtractBaseVar(lhs);
		const Var *rvar = ExtractBaseVar(rhs);

		if (std::strcmp(opname, "=") == 0)
		{
			if (lvar != NULL && IsConstOrExternParam(rhs))
			{
				const int slot = FindRelSlot(rels, nrels, lvar->varno);
				if (slot >= 0)
					RecordAtt(rels[slot].eq_const_atts, &rels[slot].num_eq_const, lvar->varattno);
			}
			else if (rvar != NULL && IsConstOrExternParam(lhs))
			{
				const int slot = FindRelSlot(rels, nrels, rvar->varno);
				if (slot >= 0)
					RecordAtt(rels[slot].eq_const_atts, &rels[slot].num_eq_const, rvar->varattno);
			}
			else if (lvar != NULL && rvar != NULL && lvar->varno != rvar->varno)
			{
				const int lslot = FindRelSlot(rels, nrels, lvar->varno);
				const int rslot = FindRelSlot(rels, nrels, rvar->varno);
				if (lslot >= 0 && rslot >= 0)
				{
					RecordJoinAtt(&rels[lslot], lvar->varattno, rslot);
					RecordJoinAtt(&rels[rslot], rvar->varattno, lslot);
				}
			}
		}
		else if (std::strcmp(opname, "<") == 0 || std::strcmp(opname, "<=") == 0)
		{
			if (lvar != NULL && IsConstOrExternParam(rhs))
			{
				const int slot = FindRelSlot(rels, nrels, lvar->varno);
				if (slot >= 0)
					RecordAtt(rels[slot].upper_const_atts, &rels[slot].num_upper_const, lvar->varattno);
			}
			else if (rvar != NULL && IsConstOrExternParam(lhs))
			{
				const int slot = FindRelSlot(rels, nrels, rvar->varno);
				if (slot >= 0)
					RecordAtt(rels[slot].lower_const_atts, &rels[slot].num_lower_const, rvar->varattno);
			}
		}
		else if (std::strcmp(opname, ">") == 0 || std::strcmp(opname, ">=") == 0)
		{
			if (lvar != NULL && IsConstOrExternParam(rhs))
			{
				const int slot = FindRelSlot(rels, nrels, lvar->varno);
				if (slot >= 0)
					RecordAtt(rels[slot].lower_const_atts, &rels[slot].num_lower_const, lvar->varattno);
			}
			else if (rvar != NULL && IsConstOrExternParam(lhs))
			{
				const int slot = FindRelSlot(rels, nrels, rvar->varno);
				if (slot >= 0)
					RecordAtt(rels[slot].upper_const_atts, &rels[slot].num_upper_const, rvar->varattno);
			}
		}
	}
}

bool
CollectFlatInnerRels(const Query *parse,
                     const Node *from_node,
                     YaapOltpRelPreds *rels,
                     int *nrels,
                     const Node **join_quals,
                     int *num_join_quals)
{
	if (from_node == NULL)
		return false;

	if (IsA(from_node, RangeTblRef))
	{
		const Index rtindex = reinterpret_cast<const RangeTblRef *>(from_node)->rtindex;
		if (*nrels >= YAAP_OLTP_MAX_JOIN_RELS ||
		    rtindex == 0 ||
		    rtindex > static_cast<Index>(list_length(parse->rtable)))
			return false;
		const RangeTblEntry *rte = rt_fetch(rtindex, parse->rtable);
		if (rte->rtekind != RTE_RELATION ||
		    rte->relid < FirstNormalObjectId ||
		    rte->tablesample != NULL)
			return false;

		std::memset(&rels[*nrels], 0, sizeof(YaapOltpRelPreds));
		rels[*nrels].rtindex = rtindex;
		rels[*nrels].relid = rte->relid;
		(*nrels)++;
		return true;
	}

	if (IsA(from_node, JoinExpr))
	{
		const JoinExpr *j = reinterpret_cast<const JoinExpr *>(from_node);
		if (j->jointype != JOIN_INNER || j->isNatural)
			return false;
		if (!CollectFlatInnerRels(parse, j->larg, rels, nrels, join_quals, num_join_quals) ||
		    !CollectFlatInnerRels(parse, j->rarg, rels, nrels, join_quals, num_join_quals))
			return false;
		if (j->quals != NULL)
		{
			if (*num_join_quals >= YAAP_OLTP_MAX_JOIN_RELS)
				return false;
			join_quals[(*num_join_quals)++] = j->quals;
		}
		return true;
	}

	return false;
}

void
RecordUniqueReqMasks(YaapOltpRelIndexSummary *sum,
                     const uint8 *key_partner_masks,
                     int num_join_keys,
                     int idx,
                     uint8 acc_mask)
{
	if (sum->num_unique_reqs >= YAAP_OLTP_MAX_TRACKED_ATTS)
		return;
	if (idx == num_join_keys)
	{
		if (acc_mask != 0)
		{
			for (int m = 0; m < sum->num_unique_reqs; m++)
			{
				if (sum->unique_req_masks[m] == acc_mask)
					return;
			}
			sum->unique_req_masks[sum->num_unique_reqs++] = acc_mask;
		}
		return;
	}
	for (int p = 0; p < YAAP_OLTP_MAX_JOIN_RELS; p++)
	{
		if ((key_partner_masks[idx] & (1u << p)) != 0)
		{
			RecordUniqueReqMasks(sum,
			                     key_partner_masks,
			                     num_join_keys,
			                     idx + 1,
			                     static_cast<uint8>(acc_mask | static_cast<uint8>(1u << p)));
		}
	}
}

void
InspectRelIndexes(const YaapOltpRelPreds *rp, YaapOltpRelIndexSummary *out_sum)
{
	ListCell *lc;
	std::memset(out_sum, 0, sizeof(*out_sum));

	/*
	 * The planner already holds AccessShareLock on every RTE_RELATION in the
	 * query, so NoLock avoids redundant lock-table traffic. Inspect unique
	 * B-tree join-lookup indexes even on small dimension/lookup tables (< 1000
	 * pages) so a selective indexed lookup on a large table joined against a
	 * small PK lookup table is also recognized as an OLTP point join.
	 */
	auto rel_guard = ScopedRelation::OpenTable(rp->relid, NoLock);
	Relation rel = rel_guard.get();
	out_sum->is_large = (rel->rd_rel->relpages >= YAAP_AUTO_ROUTING_MIN_INDEXED_OLTP_PAGES);

	ScopedPgList index_oids_guard(
		InvokePgKernelCall([&]() { return RelationGetIndexList(rel); }));
	foreach(lc, index_oids_guard.get())
	{
		const Oid idx_oid = lfirst_oid(lc);
		auto idx_guard = ScopedRelation::Open(idx_oid, AccessShareLock);
		Relation idx_rel = idx_guard.get();
		Form_pg_index idx_form = idx_rel->rd_index;
		int eq_const_prefix = 0;
		bool has_bounded_next = false;
		bool all_covered_by_join_or_const = true;
		uint8 join_key_partners[INDEX_MAX_KEYS];
		int num_join_keys = 0;

		const bool has_pred = InvokePgKernelCall([&]() {
			if (idx_rel->rd_indextuple == NULL)
				return true;
			return !heap_attisnull(idx_rel->rd_indextuple, Anum_pg_index_indpred, NULL);
		});
		if (idx_form == NULL ||
		    idx_rel->rd_rel->relam != BTREE_AM_OID ||
		    !idx_form->indisvalid ||
		    !idx_form->indisready ||
		    !idx_form->indislive ||
		    has_pred)
		{
			continue;
		}

		const int nkeys = idx_form->indnkeyatts;
		if (nkeys <= 0 || nkeys > INDEX_MAX_KEYS)
			continue;

		for (int k = 0; k < nkeys; k++)
		{
			const AttrNumber attno = idx_form->indkey.values[k];
			if (attno <= 0)
			{
				all_covered_by_join_or_const = false;
				break;
			}
			const bool is_const_eq = HasAtt(rp->eq_const_atts, rp->num_eq_const, attno);
			if (k == eq_const_prefix && is_const_eq)
			{
				eq_const_prefix++;
			}
			else if (k == eq_const_prefix && !has_bounded_next &&
			         HasAtt(rp->lower_const_atts, rp->num_lower_const, attno) &&
			         HasAtt(rp->upper_const_atts, rp->num_upper_const, attno))
			{
				has_bounded_next = true;
			}

			if (!is_const_eq)
			{
				const uint8 partners = JoinAttPartners(rp, attno);
				if (partners != 0)
					join_key_partners[num_join_keys++] = partners;
				else
					all_covered_by_join_or_const = false;
			}
		}

		if ((idx_form->indisunique && eq_const_prefix == nkeys) ||
		    eq_const_prefix >= 3 ||
		    (eq_const_prefix >= 2 && (has_bounded_next || eq_const_prefix == nkeys)))
		{
			out_sum->selective_driving = true;
		}

		if (idx_form->indisunique && all_covered_by_join_or_const && num_join_keys > 0)
			RecordUniqueReqMasks(out_sum, join_key_partners, num_join_keys, 0, 0);
	}
}

}  // namespace

/*
 * Detect selective indexed OLTP queries on large tables (e.g. TPC-C Delivery,
 * Payment/OrderStatus customer-by-name, StockLevel) that have a flat 1..4-table
 * shape with an aggregate, ORDER BY, or inner join, where PostgreSQL's B-tree
 * index scan + nested-loop unique lookups touch only tens of rows.
 */
bool
IsSelectiveIndexedOltpQuery(const Query *parse)
{
	YaapOltpRelPreds rels[YAAP_OLTP_MAX_JOIN_RELS];
	YaapOltpRelIndexSummary sums[YAAP_OLTP_MAX_JOIN_RELS];
	int nrels = 0;
	const Node *join_quals[YAAP_OLTP_MAX_JOIN_RELS];
	int num_join_quals = 0;
	ListCell *lc;
	bool any_large = false;

	if (parse == NULL ||
	    parse->commandType != CMD_SELECT ||
	    parse->jointree == NULL ||
	    parse->jointree->fromlist == NIL ||
	    parse->groupClause != NIL ||
	    parse->groupingSets != NIL ||
	    parse->havingQual != NULL ||
	    pg_yaap_compat_query_has_group_rte(parse) ||
	    parse->hasWindowFuncs ||
	    parse->windowClause != NIL ||
	    parse->distinctClause != NIL ||
	    parse->setOperations != NULL ||
	    parse->hasSubLinks ||
	    parse->cteList != NIL)
		return false;

	foreach(lc, parse->jointree->fromlist)
	{
		if (!CollectFlatInnerRels(parse,
		                          reinterpret_cast<const Node *>(lfirst(lc)),
		                          rels,
		                          &nrels,
		                          join_quals,
		                          &num_join_quals))
			return false;
	}

	if (nrels < 1 || nrels > YAAP_OLTP_MAX_JOIN_RELS)
		return false;

	CollectOltpQuals(parse->jointree->quals, rels, nrels);
	for (int i = 0; i < num_join_quals; i++)
		CollectOltpQuals(join_quals[i], rels, nrels);

	if (nrels == 1)
	{
		if (rels[0].num_eq_const == 0)
			return false;
		InspectRelIndexes(&rels[0], &sums[0]);
		return sums[0].is_large && sums[0].selective_driving;
	}

	for (int i = 0; i < nrels; i++)
	{
		if (rels[i].num_eq_join == 0)
			return false;
		InspectRelIndexes(&rels[i], &sums[i]);
		if (sums[i].is_large)
			any_large = true;
	}
	if (!any_large)
		return false;

	const uint8 all_mask = static_cast<uint8>((1u << nrels) - 1u);
	for (int i = 0; i < nrels; i++)
	{
		if (!sums[i].selective_driving)
			continue;
		uint8 resolved = static_cast<uint8>(1u << i);
		bool progressed = true;
		while (progressed && resolved != all_mask)
		{
			progressed = false;
			for (int j = 0; j < nrels; j++)
			{
				if ((resolved & (1u << j)) != 0)
					continue;
				if (sums[j].selective_driving)
				{
					for (int m = 0; m < rels[j].num_eq_join; m++)
					{
						if ((rels[j].eq_join_partners[m] & resolved) != 0)
						{
							resolved |= static_cast<uint8>(1u << j);
							progressed = true;
							break;
						}
					}
					if ((resolved & (1u << j)) != 0)
						continue;
				}
				for (int m = 0; m < sums[j].num_unique_reqs; m++)
				{
					const uint8 req = sums[j].unique_req_masks[m];
					if (req != 0 && (req & resolved) == req)
					{
						resolved |= static_cast<uint8>(1u << j);
						progressed = true;
						break;
					}
				}
			}
		}
		if (resolved == all_mask)
			return true;
	}
	return false;
}

}  // namespace yaap::postgres
