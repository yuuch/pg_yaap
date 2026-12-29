#include "optimizer/rules/common_subplan/subplan_signature.hpp"

#include "optimizer/analysis/expression_identity.hpp"

#include <algorithm>
#include <sstream>
#include <utility>

namespace yaap {

namespace {

void
AppendChildCanonTables(SubtreeSignature &parent, const SubtreeSignature &child)
{
	const size_t offset = parent.canon_to_table.size();
	for (size_t i = 0; i < child.canon_to_table.size(); ++i)
	{
		const size_t actual = child.canon_to_table[i];
		parent.table_to_canon[actual] = offset + i;
		parent.canon_to_table.push_back(actual);
	}
	for (const auto &kv : child.canon_to_get)
		parent.canon_to_get[offset + kv.first] = kv.second;
}

}  // namespace

void
ComputeSubtreeSignatures(LogicalOperator *op,
						 std::map<LogicalOperator *, SubtreeSignature> &sigs)
{
	if (!op)
		return;
	if (op->type == LogicalOperatorType::LOGICAL_PROJECTION &&
		static_cast<const LogicalProjection *>(op)->guards.is_onetime_gate)
	{
		sigs[op] = SubtreeSignature{};
		return;
	}
	for (auto &child : op->children)
		ComputeSubtreeSignatures(child.get(), sigs);

	SubtreeSignature sig;
	auto add_table = [&](size_t actual_tidx, LogicalGet *get_ptr = nullptr) -> size_t {
		const size_t cid = sig.canon_to_table.size();
		sig.table_to_canon[actual_tidx] = cid;
		sig.canon_to_table.push_back(actual_tidx);
		if (get_ptr != nullptr)
			sig.canon_to_get[cid] = get_ptr;
		return cid;
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET: {
			auto *get = static_cast<LogicalGet *>(op);
			if (get->tablesample.method != TableSampleMethod::NONE)
				break;
			add_table(get->table_index.index, get);
			std::vector<std::string> fkeys;
			bool ok = true;
			for (const auto &f : get->filters)
			{
				fkeys.push_back(CanonicalizeExpr(f.get(), sig.table_to_canon, ok));
				if (!ok)
					break;
			}
			if (!ok)
				break;
			std::sort(fkeys.begin(), fkeys.end());
			std::stringstream ss;
			ss << "GET(" << get->relid << ";part=" << (get->is_partitioned ? 1 : 0);
			if (get->is_partitioned)
			{
				std::vector<uint32_t> part_oids;
				part_oids.reserve(get->partitions.size());
				for (const auto &p : get->partitions)
					part_oids.push_back(p.relid);
				std::sort(part_oids.begin(), part_oids.end());
				ss << "[";
				for (size_t i = 0; i < part_oids.size(); ++i)
				{
					if (i > 0)
						ss << ",";
					ss << part_oids[i];
				}
				ss << "]";
			}
			ss << ";";
			for (size_t i = 0; i < fkeys.size(); ++i)
			{
				if (i > 0)
					ss << "&";
				ss << fkeys[i];
			}
			ss << ")";
			sig.eligible = true;
			sig.has_join_or_agg = false;
			sig.sum_base_scan_rows = std::max<size_t>(1, get->estimated_cardinality);
			sig.key = ss.str();
			break;
		}
		case LogicalOperatorType::LOGICAL_FILTER: {
			if (op->children.size() != 1 || !op->children[0])
				break;
			const auto &csig = sigs[op->children[0].get()];
			if (!csig.eligible)
				break;
			AppendChildCanonTables(sig, csig);
			auto *filter = static_cast<LogicalFilter *>(op);
			std::vector<std::string> pkeys;
			bool ok = true;
			for (const auto &p : filter->expressions)
			{
				pkeys.push_back(CanonicalizeExpr(p.get(), sig.table_to_canon, ok));
				if (!ok)
					break;
			}
			if (!ok)
				break;
			std::sort(pkeys.begin(), pkeys.end());
			std::stringstream ss;
			ss << "FILTER(" << csig.key << ";";
			for (size_t i = 0; i < pkeys.size(); ++i)
			{
				if (i > 0)
					ss << "&";
				ss << pkeys[i];
			}
			ss << ")";
			sig.eligible = true;
			sig.has_join_or_agg = csig.has_join_or_agg;
			sig.has_agg = csig.has_agg;
			sig.sum_base_scan_rows = csig.sum_base_scan_rows;
			sig.key = ss.str();
			break;
		}
		case LogicalOperatorType::LOGICAL_PROJECTION: {
			if (op->children.size() != 1 || !op->children[0])
				break;
			auto *proj = static_cast<LogicalProjection *>(op);
			if (proj->guards.is_onetime_gate)
				break;
			const auto &csig = sigs[op->children[0].get()];
			if (!csig.eligible)
				break;
			AppendChildCanonTables(sig, csig);
			std::vector<std::string> ekeys;
			bool ok = true;
			for (const auto &e : proj->expressions)
			{
				ekeys.push_back(CanonicalizeExpr(e.get(), sig.table_to_canon, ok));
				if (!ok)
					break;
			}
			if (!ok)
				break;
			add_table(proj->table_index.index);
			std::stringstream ss;
			ss << "PROJ(" << csig.key << ";preserve="
			   << (proj->guards.preserve_throwing_expressions ? 1 : 0) << ";";
			for (size_t i = 0; i < ekeys.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << ekeys[i];
			}
			ss << ")";
			sig.eligible = true;
			sig.has_join_or_agg = csig.has_join_or_agg;
			sig.has_agg = csig.has_agg;
			sig.sum_base_scan_rows = csig.sum_base_scan_rows;
			sig.key = ss.str();
			break;
		}
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			if (op->children.size() != 1 || !op->children[0])
				break;
			const auto &csig = sigs[op->children[0].get()];
			if (!csig.eligible)
				break;
			AppendChildCanonTables(sig, csig);
			auto *agg = static_cast<LogicalAggregate *>(op);
			bool ok = true;
			std::vector<std::string> gkeys;
			for (const auto &g : agg->groups)
			{
				gkeys.push_back(CanonicalizeExpr(g.get(), sig.table_to_canon, ok));
				if (!ok)
					break;
			}
			std::vector<std::string> akeys;
			if (ok)
			{
				for (const auto &a : agg->expressions)
				{
					akeys.push_back(CanonicalizeExpr(a.get(), sig.table_to_canon, ok));
					if (!ok)
						break;
				}
			}
			if (!ok)
				break;
			add_table(agg->group_index.index);
			add_table(agg->aggregate_index.index);
			std::stringstream ss;
			ss << "AGG(" << csig.key << ";G=[";
			for (size_t i = 0; i < gkeys.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << gkeys[i];
			}
			ss << "];A=[";
			for (size_t i = 0; i < akeys.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << akeys[i];
			}
			ss << "])";
			sig.eligible = true;
			sig.has_join_or_agg = true;
			sig.has_agg = true;
			sig.sum_base_scan_rows = csig.sum_base_scan_rows;
			sig.key = ss.str();
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT: {
			if (op->children.size() != 1 || !op->children[0])
				break;
			const auto &csig = sigs[op->children[0].get()];
			if (!csig.eligible)
				break;
			AppendChildCanonTables(sig, csig);
			auto *dist = static_cast<LogicalDistinct *>(op);
			bool ok = true;
			std::vector<std::string> dkeys;
			for (const auto &e : dist->expressions)
			{
				dkeys.push_back(CanonicalizeExpr(e.get(), sig.table_to_canon, ok));
				if (!ok)
					break;
			}
			if (!ok)
				break;
			std::stringstream ss;
			ss << "DIST(" << csig.key << ";";
			for (size_t i = 0; i < dkeys.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << dkeys[i];
			}
			ss << ")";
			sig.eligible = true;
			sig.has_join_or_agg = true;
			sig.has_agg = true;
			sig.sum_base_scan_rows = csig.sum_base_scan_rows;
			sig.key = ss.str();
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			if (op->children.size() != 2 || !op->children[0] || !op->children[1])
				break;
			auto *join = static_cast<LogicalComparisonJoin *>(op);
			if (join->IsCorrelated() || join->mark_index.has_value())
				break;
			const auto &lsig = sigs[op->children[0].get()];
			const auto &rsig = sigs[op->children[1].get()];
			if (!lsig.eligible || !rsig.eligible)
				break;

			const bool swap_order = (join->join_type == JOIN_INNER) && (rsig.key < lsig.key);
			const auto &first_sig = swap_order ? rsig : lsig;
			const auto &second_sig = swap_order ? lsig : rsig;
			AppendChildCanonTables(sig, first_sig);
			AppendChildCanonTables(sig, second_sig);

			bool ok = true;
			std::vector<std::string> ckeys;
			for (const auto &c : join->conditions)
			{
				ckeys.push_back(CanonicalizeExpr(c.get(), sig.table_to_canon, ok));
				if (!ok)
					break;
			}
			if (!ok)
				break;
			std::sort(ckeys.begin(), ckeys.end());
			std::stringstream ss;
			ss << "JOIN(" << join->join_type << ";" << (join->null_keys_match ? 1 : 0) << ";"
			   << first_sig.key << ";" << second_sig.key << ";";
			for (size_t i = 0; i < ckeys.size(); ++i)
			{
				if (i > 0)
					ss << "&";
				ss << ckeys[i];
			}
			ss << ")";
			sig.eligible = true;
			sig.has_join_or_agg = true;
			sig.has_agg = lsig.has_agg || rsig.has_agg;
			sig.sum_base_scan_rows = lsig.sum_base_scan_rows + rsig.sum_base_scan_rows;
			sig.key = ss.str();
			break;
		}
		case LogicalOperatorType::LOGICAL_CTE_REF: {
			auto *cte_ref = static_cast<LogicalCTERef *>(op);
			add_table(cte_ref->table_index.index);
			sig.eligible = true;
			sig.has_join_or_agg = false;
			sig.sum_base_scan_rows = std::max<size_t>(1, cte_ref->estimated_cardinality);
			sig.key = "CTEREF(" + std::to_string(cte_ref->cte_index.index) + ")";
			break;
		}
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			if (op->children.size() != 2 || !op->children[0] || !op->children[1])
				break;
			auto *setop = static_cast<LogicalSetOperation *>(op);
			if (setop->setop_type != SetOperationType::UNION || !setop->all)
				break;
			const auto &lsig = sigs[op->children[0].get()];
			const auto &rsig = sigs[op->children[1].get()];
			if (!lsig.eligible || !rsig.eligible)
				break;
			AppendChildCanonTables(sig, lsig);
			AppendChildCanonTables(sig, rsig);
			add_table(setop->table_index.index);
			sig.eligible = true;
			sig.has_join_or_agg = true;
			sig.has_agg = lsig.has_agg || rsig.has_agg;
			sig.sum_base_scan_rows = lsig.sum_base_scan_rows + rsig.sum_base_scan_rows;
			sig.key = "UNION_ALL(" + lsig.key + ";" + rsig.key + ")";
			break;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
			if (op->children.size() != 2 || !op->children[0] || !op->children[1])
				break;
			const auto &lsig = sigs[op->children[0].get()];
			const auto &rsig = sigs[op->children[1].get()];
			if (!lsig.eligible || !rsig.eligible)
				break;
			const bool swap_order = rsig.key < lsig.key;
			const auto &first_sig = swap_order ? rsig : lsig;
			const auto &second_sig = swap_order ? lsig : rsig;
			AppendChildCanonTables(sig, first_sig);
			AppendChildCanonTables(sig, second_sig);
			sig.eligible = true;
			sig.has_join_or_agg = true;
			sig.has_agg = lsig.has_agg || rsig.has_agg;
			sig.sum_base_scan_rows = lsig.sum_base_scan_rows + rsig.sum_base_scan_rows;
			sig.key = "CROSS(" + first_sig.key + ";" + second_sig.key + ")";
			break;
		}
		default:
			break;
	}

	sigs[op] = std::move(sig);
}

}  // namespace yaap
