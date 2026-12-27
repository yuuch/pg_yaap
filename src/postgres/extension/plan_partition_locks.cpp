#include "plan_partition_locks.hpp"

extern "C" {
#include "postgres.h"
#include "storage/lmgr.h"
}

#include "postgres/catalog/partition_pruner.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/plan/compiled_plan_header.hpp"

namespace pg_yaap {

bool
PlanHasPartitionedTableScan(const yaap::PhysicalOperator *root) noexcept
{
	if (root == nullptr)
		return false;
	if (root->type == yaap::PhysicalOperatorType::TABLE_SCAN &&
	    static_cast<const yaap::PhysicalTableScan *>(root)->is_partitioned)
		return true;
	for (const auto &ch : root->children)
	{
		if (PlanHasPartitionedTableScan(ch.get()))
			return true;
	}
	return false;
}

namespace {

void
CollectPrunedScanPartitions(const yaap::PhysicalOperator *op,
                            const yaap::core::TypeRegistry &reg,
                            const yaap::core::RuntimeValueResolver *runtime_resolver,
                            PrunedScanPartitionMap &out_map)
{
	if (op == nullptr)
		return;
	if (op->type == yaap::PhysicalOperatorType::TABLE_SCAN)
	{
		const auto *scan = static_cast<const yaap::PhysicalTableScan *>(op);
		if (scan->is_partitioned)
		{
			out_map[scan] = yaap::postgres::PrunePartitionedTableScan(
				scan->relid,
				scan->filters,
				scan->table_index,
				reg,
				scan->partitions,
				runtime_resolver);
		}
	}
	for (const auto &ch : op->children)
		CollectPrunedScanPartitions(ch.get(), reg, runtime_resolver, out_map);
}

}  // namespace

PrunedScanPartitionMap
BuildPrunedScanPartitionMap(const yaap::PhysicalOperator *root,
                            const yaap::core::TypeRegistry &reg,
                            const yaap::core::RuntimeValueResolver *runtime_resolver)
{
	PrunedScanPartitionMap out;
	CollectPrunedScanPartitions(root, reg, runtime_resolver, out);
	return out;
}

void
AcquireCompiledPlanPartitionLocks(const yaap::core::FrozenCompiledPlan &plan)
{
	if (plan.empty())
		return;

	const auto *hdr = plan.Header<pipeline::CompiledPlanHeader>();
	if (hdr == nullptr || hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != pipeline::kCompiledPlanBinaryAbiTag ||
	    hdr->total_bytes != plan.size())
		YAAP_ERROR("pg_yaap: invalid CompiledPlanHeader in AcquireCompiledPlanPartitionLocks");

	const void *plan_data = plan.data();
	const uint32_t plan_bytes = plan.size();
	const pipeline::OpDescriptor *stages = hdr->stages.Resolve(plan_data, plan_bytes);
	if (stages == nullptr)
		return;

	yaap::postgres::InvokePgKernelCall([&]() {
		for (uint32_t s = 0; s < hdr->num_stages; ++s)
		{
			if (stages[s].kind == pipeline::OpKind::SEQ_SCAN)
			{
				const pipeline::SeqScanOpBody &scan = stages[s].body.seq_scan;
				if (OidIsValid(scan.relid))
					LockRelationOid(scan.relid, AccessShareLock);
				if (scan.is_partitioned != 0 && scan.n_partitions > 0 && !scan.partitions.empty())
				{
					const pipeline::SeqScanPartitionDesc *parts =
						scan.partitions.Resolve(plan_data, plan_bytes);
					if (parts != nullptr)
					{
						for (uint32_t i = 0; i < scan.n_partitions; ++i)
						{
							if (OidIsValid(parts[i].relid))
								LockRelationOid(parts[i].relid, AccessShareLock);
						}
					}
				}
			}
			else if (stages[s].kind == pipeline::OpKind::HEAP_FETCH)
			{
				const pipeline::HeapFetchOpBody &hf = stages[s].body.heap_fetch;
				if (OidIsValid(hf.relid))
					LockRelationOid(hf.relid, AccessShareLock);
				if (hf.is_partitioned != 0 && hf.n_partitions > 0 && !hf.partitions.empty())
				{
					const pipeline::SeqScanPartitionDesc *parts =
						hf.partitions.Resolve(plan_data, plan_bytes);
					if (parts != nullptr)
					{
						for (uint32_t i = 0; i < hf.n_partitions; ++i)
						{
							if (OidIsValid(parts[i].relid))
								LockRelationOid(parts[i].relid, AccessShareLock);
						}
					}
				}
			}
			else if (stages[s].kind == pipeline::OpKind::BITMAP_HEAP_SCAN)
			{
				const pipeline::BitmapScanOpBody &scan = stages[s].body.bitmap_scan;
				if (OidIsValid(scan.relid))
					LockRelationOid(scan.relid, AccessShareLock);
				if (scan.is_partitioned != 0 && scan.n_partitions > 0 && !scan.partitions.empty())
				{
					const pipeline::SeqScanPartitionDesc *parts =
						scan.partitions.Resolve(plan_data, plan_bytes);
					if (parts != nullptr)
					{
						for (uint32_t i = 0; i < scan.n_partitions; ++i)
						{
							if (OidIsValid(parts[i].relid))
								LockRelationOid(parts[i].relid, AccessShareLock);
						}
					}
				}
				if (!scan.bitmap_nodes.empty())
				{
					const pipeline::BitmapNodeSpec *nodes =
						scan.bitmap_nodes.Resolve(plan_data, plan_bytes);
					if (nodes != nullptr)
					{
						for (uint32_t n = 0; n < scan.bitmap_nodes.count; ++n)
						{
							if (OidIsValid(nodes[n].index_oid))
								LockRelationOid(nodes[n].index_oid, AccessShareLock);
							if (!nodes[n].partition_index_oids.empty())
							{
								const Oid *poids = nodes[n].partition_index_oids.Resolve(
									plan_data, plan_bytes);
								if (poids != nullptr)
								{
									for (uint32_t p = 0; p < nodes[n].partition_index_oids.count; ++p)
									{
										if (OidIsValid(poids[p]))
											LockRelationOid(poids[p], AccessShareLock);
									}
								}
							}
						}
					}
				}
			}
			else if (stages[s].kind == pipeline::OpKind::INDEX_SCAN ||
			         stages[s].kind == pipeline::OpKind::INDEX_ONLY_SCAN)
			{
				const pipeline::IndexScanOpBody &scan = stages[s].body.index_scan;
				if (OidIsValid(scan.relid))
					LockRelationOid(scan.relid, AccessShareLock);
				if (OidIsValid(scan.index_oid))
					LockRelationOid(scan.index_oid, AccessShareLock);
				if (scan.is_partitioned != 0 && scan.n_partitions > 0 && !scan.partitions.empty())
				{
					const pipeline::IndexScanPartitionDesc *parts =
						scan.partitions.Resolve(plan_data, plan_bytes);
					if (parts != nullptr)
					{
						for (uint32_t i = 0; i < scan.n_partitions; ++i)
						{
							if (OidIsValid(parts[i].relid))
								LockRelationOid(parts[i].relid, AccessShareLock);
							if (OidIsValid(parts[i].index_oid))
								LockRelationOid(parts[i].index_oid, AccessShareLock);
						}
					}
				}
			}
		}
	});
}

}  // namespace pg_yaap
