#include "compiler/pipeline_compiler_internal.hpp"

#include <algorithm>
#include <limits>

extern "C" {
#include "storage/lmgr.h"
}

namespace pg_yaap::compiler_detail {

static bool
TryBuildScanFilterProgram(const std::vector<Expression *> &filters,
						  const std::vector<yaap::PhysicalOperator::OutputColumn> &scan_outputs,
						  const std::vector<ColumnRef> &all_cols,
						  const std::vector<ColumnSchema> &ordered_cols,
						  const yaap::core::RuntimeValueResolver *runtime_resolver,
						  const yaap::core::RuntimeParamBinder *runtime_param_binder,
						  const PreCompiledPlanCache *expr_cache,
						  std::vector<FilterInputDesc> &out_inputs,
						  yaap::core::ExprProgram &out_program)
{
	out_inputs.clear();
	out_program = yaap::core::ExprProgram{};
	if (filters.empty())
		return true;

	std::vector<const BoundColumnRefExpression *> col_refs;
	for (Expression *filter : filters)
		CollectBoundColumnRefs(filter, col_refs);

	std::vector<ColumnRef> filter_cols;
	std::vector<ColumnSchema> filter_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> filter_outputs;
	std::vector<FilterInputDesc> inputs;

	auto has_binding = [&](const yaap::ColumnBinding &b) -> bool {
		for (const auto &existing : filter_outputs)
		{
			if (existing.binding.table_index.index == b.table_index.index &&
				existing.binding.column_index.index == b.column_index.index)
				return true;
		}
		return false;
	};

	for (const BoundColumnRefExpression *bref : col_refs)
	{
		if (bref == nullptr)
			continue;
		if (has_binding(bref->binding))
			continue;

		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if ((!LookupNamedExprInputColumn(bref, &scan_outputs, all_cols, ordered_cols, ref, col) || col == nullptr) &&
			(!LookupBindingColumn(bref->binding, all_cols, ordered_cols, ref, col) || col == nullptr))
			return false;

		uint16_t dst_slot = 0;
		if (!LookupOrAddScanFilterInput(*col, inputs, dst_slot))
			return false;

		ColumnSchema filter_cs = *col;
		filter_cs.chunk_slot = dst_slot;
		filter_cols.push_back(ref);
		filter_schema.push_back(filter_cs);
		filter_outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			bref->binding,
			"",
			"",
			SchemaLogicalType(*col)});
	}

	yaap::core::ExprProgram program;
	if (!CompileOptimizerFilterProgram(filters, &filter_outputs, filter_cols, filter_schema, program, runtime_resolver, runtime_param_binder, expr_cache))
		return false;

	out_inputs = std::move(inputs);
	out_program = std::move(program);
	return true;
}

static bool
PackConstValueToKeyArg(const yaap::core::Value &val,
					   Oid rhs_oid,
					   int32_t rhs_typmod,
					   int16_t typlen,
					   bool typbyval,
					   const yaap::core::TypeRegistry &reg,
					   yaap::core::CompiledPlanArenaBuilder &arena,
					   pipeline::IndexKeyArgSpec &out_arg)
{
	out_arg = pipeline::IndexKeyArgSpec{};
	out_arg.param_slot = UINT16_MAX;
	Datum d = 0;
	bool isnull = false;
	std::vector<uint8_t> raw_bytes;
	const bool ok = yaap::postgres::InvokePgKernelCall([&]() -> bool {
		if (!yaap::postgres::PgEdgeCodec::ValueToDatum(val, rhs_oid, rhs_typmod, reg, d, isnull))
			return false;
		if (isnull)
			return true;
		if (typbyval)
			return true;
		const char *ptr = reinterpret_cast<const char *>(DatumGetPointer(d));
		if (ptr == nullptr)
			return false;
		if (typlen > 0)
		{
			raw_bytes.assign(reinterpret_cast<const uint8_t *>(ptr),
							 reinterpret_cast<const uint8_t *>(ptr) + typlen);
			return true;
		}
		if (typlen == -1)
		{
			const struct varlena *vl = reinterpret_cast<const struct varlena *>(ptr);
			struct varlena *detoasted = VARATT_IS_EXTERNAL(vl)
				? pg_detoast_datum(const_cast<struct varlena *>(vl))
				: const_cast<struct varlena *>(vl);
			const size_t vlen = VARSIZE_ANY(detoasted);
			raw_bytes.assign(reinterpret_cast<const uint8_t *>(detoasted),
							 reinterpret_cast<const uint8_t *>(detoasted) + vlen);
			if (detoasted != vl)
				pfree(detoasted);
			return true;
		}
		if (typlen == -2)
		{
			const size_t slen = std::strlen(ptr) + 1;
			raw_bytes.assign(reinterpret_cast<const uint8_t *>(ptr),
							 reinterpret_cast<const uint8_t *>(ptr) + slen);
			return true;
		}
		return false;
	});
	if (!ok)
		return false;
	if (isnull)
	{
		out_arg.is_const_null = 1;
		return true;
	}
	if (typbyval)
	{
		out_arg.is_byval = 1;
		out_arg.inline_datum = static_cast<uint64_t>(d);
		return true;
	}
	const uint32_t blen = static_cast<uint32_t>(raw_bytes.size());
	const yaap::core::RelOffset doff = arena.AllocateRawBytes(blen, 8);
	if (doff.empty() && blen > 0)
		return false;
	if (blen > 0)
		std::memcpy(arena.MutableRawPtr(doff, blen), raw_bytes.data(), blen);
	out_arg.is_byval = 0;
	out_arg.datum_bytes = doff;
	out_arg.datum_len = blen;
	return true;
}

static bool
PackIndexScanKeyBounds(const std::vector<yaap::IndexScanKeyBound> &bounds,
					   LoweringContext &lctx,
					   yaap::core::RelSlice<pipeline::IndexScanKeySpec> &out_slice)
{
	out_slice = {};
	if (bounds.empty())
		return true;

	auto &arena = lctx.builder->arena();
	std::vector<pipeline::IndexScanKeySpec> specs;
	specs.reserve(bounds.size());

	for (const auto &b : bounds)
	{
		pipeline::IndexScanKeySpec ks{};
		switch (b.kind)
		{
			case yaap::IndexKeyBoundKind::SCALAR_CMP:
				ks.kind = pipeline::IndexKeyBoundKindDesc::SCALAR_CMP;
				break;
			case yaap::IndexKeyBoundKind::IN_LIST:
				ks.kind = pipeline::IndexKeyBoundKindDesc::IN_LIST;
				break;
			case yaap::IndexKeyBoundKind::IS_NULL:
				ks.kind = pipeline::IndexKeyBoundKindDesc::IS_NULL;
				break;
			case yaap::IndexKeyBoundKind::IS_NOT_NULL:
				ks.kind = pipeline::IndexKeyBoundKindDesc::IS_NOT_NULL;
				break;
		}
		ks.index_attno = b.index_attno;
		ks.strategy_num = b.strategy_num;
		ks.subtype_oid = static_cast<Oid>(b.subtype_tag);
		ks.collation_oid = static_cast<Oid>(b.collation_tag);
		ks.op_func_oid = static_cast<RegProcedure>(b.op_func_id);
		ks.rhs_type_oid = static_cast<Oid>(b.rhs_type_tag);
		ks.array_type_oid = static_cast<Oid>(b.array_type_tag);
		ks.rhs_typlen = b.rhs_typlen;
		ks.rhs_typbyval = b.rhs_typbyval ? 1u : 0u;
		ks.rhs_typalign = b.rhs_typalign;

		if (b.kind == yaap::IndexKeyBoundKind::SCALAR_CMP ||
			b.kind == yaap::IndexKeyBoundKind::IN_LIST)
		{
			if (b.args.empty() || !OidIsValid(ks.op_func_oid) || !OidIsValid(ks.rhs_type_oid))
				return false;
			if (b.kind == yaap::IndexKeyBoundKind::IN_LIST && !OidIsValid(ks.array_type_oid))
				return false;

			std::vector<pipeline::IndexKeyArgSpec> arg_specs;
			arg_specs.reserve(b.args.size());
			for (const yaap::Expression *arg_expr : b.args)
			{
				if (arg_expr == nullptr)
					return false;
				pipeline::IndexKeyArgSpec as{};
				as.param_slot = UINT16_MAX;
				if (arg_expr->type == ExpressionType::BOUND_CONSTANT)
				{
					const auto *ce = static_cast<const BoundConstantExpression *>(arg_expr);
					if (!PackConstValueToKeyArg(
							ce->val, ks.rhs_type_oid, b.rhs_typmod, b.rhs_typlen, b.rhs_typbyval, lctx.type_registry, arena, as))
						return false;
				}
				else if (arg_expr->type == ExpressionType::BOUND_PARAM ||
						 arg_expr->type == ExpressionType::BOUND_SQL_VALUE)
				{
					if (lctx.runtime_param_binder != nullptr && (*lctx.runtime_param_binder))
					{
						uint32_t slot = 0;
						yaap::core::LogicalType bound_lt{};
						if (!(*lctx.runtime_param_binder)(*arg_expr, slot, bound_lt) || slot >= UINT16_MAX)
							return false;
						as.param_slot = static_cast<uint16_t>(slot);
						as.is_decimal = (bound_lt.id == yaap::core::LogicalTypeId::DECIMAL) ? 1 : 0;
						as.decimal_scale = bound_lt.scale;
						as.codec = yaap::postgres::BuildColumnCodecSpec(bound_lt, lctx.type_registry);
						as.codec.pg_type_oid = static_cast<uint32_t>(ks.rhs_type_oid);
						if (b.rhs_typmod >= 0)
							as.codec.pg_typmod = b.rhs_typmod;
					}
					else if (lctx.runtime_resolver != nullptr && (*lctx.runtime_resolver))
					{
						yaap::core::Value rval;
						if (!(*lctx.runtime_resolver)(*arg_expr, rval) ||
							!PackConstValueToKeyArg(
								rval, ks.rhs_type_oid, b.rhs_typmod, b.rhs_typlen, b.rhs_typbyval, lctx.type_registry, arena, as))
							return false;
					}
					else
					{
						return false;
					}
				}
				else
				{
					return false;
				}
				arg_specs.push_back(as);
			}
			ks.args = arena.AppendSlice(arg_specs.data(), arg_specs.size());
		}

		specs.push_back(ks);
	}

	out_slice = arena.AppendSlice(specs.data(), specs.size());
	return true;
}

static bool
FindOriginalPartitionIndex(const std::vector<yaap::PartitionLeafSpec> &orig_parts,
						   uint32_t leaf_relid,
						   size_t &out_idx) noexcept
{
	for (size_t i = 0; i < orig_parts.size(); ++i)
	{
		if (orig_parts[i].relid == leaf_relid)
		{
			out_idx = i;
			return true;
		}
	}
	return false;
}

bool
CompileTableScanNode(const PhysicalTableScan &scan,
					 LoweringContext &lctx,
					 CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;

	std::vector<ColumnRef> projected_cols;
	if (!BuildProjectedTableColumnRefs(scan.column_types,
									   scan.table_index,
									   scan.projected_columns,
									   projected_cols))
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: failed to enumerate projected table columns relid=%u projected=%zu",
				 scan.relid,
				 scan.projected_columns.size());
		return false;
	}

	std::vector<ColumnRef> all_cols = projected_cols;
	for (Expression *filter_expr : scan.filters)
		CollectReferencedColumns(filter_expr, all_cols);

	std::vector<ColumnSchema> ordered_cols;
	if (!BuildOrderedSeqScanColumnsFromTypes(scan.column_types,
											 lctx.type_registry,
											 all_cols,
											 scan.table_index.index,
											 ordered_cols))
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			elog(LOG, "pg_yaap: optimizer scan rejected: BuildOrderedSeqScanColumnsFromTypes failed relid=%u", scan.relid);
		return false;
	}
	std::vector<Expression *> filters = scan.filters;

	std::vector<ColumnRef> visible_cols;
	std::vector<ColumnSchema> visible_schema;
	visible_cols.reserve(projected_cols.size());
	visible_schema.reserve(projected_cols.size());
	for (const ColumnRef &pref : projected_cols)
	{
		for (size_t i = 0; i < all_cols.size() && i < ordered_cols.size(); ++i)
		{
			if (all_cols[i] == pref)
			{
				const size_t before = visible_cols.size();
				AppendUniqueColumnRef(pref, visible_cols);
				if (visible_cols.size() != before)
					visible_schema.push_back(ordered_cols[i]);
				break;
			}
		}
	}

	std::vector<FilterInputDesc> filter_inputs;
	yaap::core::ExprProgram scan_filter_program;
	std::vector<Expression *> pushable_filters;
	std::vector<Expression *> deferred_scan_filters;
	pushable_filters.reserve(filters.size());
	for (Expression *f : filters)
	{
		std::vector<FilterInputDesc> tmp_in;
		yaap::core::ExprProgram tmp_prog;
		if (TryBuildScanFilterProgram({f}, scan.outputs, all_cols, ordered_cols, lctx.runtime_resolver, lctx.runtime_param_binder, lctx.expr_cache, tmp_in, tmp_prog))
			pushable_filters.push_back(f);
		else
			deferred_scan_filters.push_back(f);
	}
	bool all_pushable_compiled = true;
	if (!pushable_filters.empty() &&
		!TryBuildScanFilterProgram(pushable_filters, scan.outputs, all_cols, ordered_cols,
								   lctx.runtime_resolver, lctx.runtime_param_binder, lctx.expr_cache, filter_inputs, scan_filter_program))
	{
		all_pushable_compiled = false;
		filter_inputs.clear();
		scan_filter_program = yaap::core::ExprProgram{};
		deferred_scan_filters = filters;
	}
	if (!deferred_scan_filters.empty())
	{
		/* Ensure all columns referenced by deferred filters are emitted by the scan. */
		std::vector<ColumnRef> filter_refs;
		for (Expression *filter_expr : deferred_scan_filters)
			CollectReferencedColumns(filter_expr, filter_refs);
		for (const ColumnRef &fref : filter_refs)
		{
			bool present = false;
			for (const ColumnRef &vc : visible_cols)
				if (vc == fref) { present = true; break; }
			if (present)
				continue;
			for (size_t i = 0; i < all_cols.size() && i < ordered_cols.size(); ++i)
			{
				if (all_cols[i] == fref)
				{
					visible_cols.push_back(all_cols[i]);
					visible_schema.push_back(ordered_cols[i]);
					break;
				}
			}
		}
	}

	auto &arena = lctx.builder->arena();
	const yaap::core::RelOffset output_schema_off = PackSchemaDescriptor(arena, visible_schema);
	if (output_schema_off.empty())
		return false;

	std::vector<yaap::PartitionLeafSpec> pruned_parts;
	if (scan.is_partitioned)
	{
		if (lctx.runtime_partition_prune_fn != nullptr)
		{
			pruned_parts = lctx.runtime_partition_prune_fn(
				scan.relid,
				scan.filters,
				scan.table_index,
				lctx.type_registry,
				scan.partitions,
				lctx.runtime_resolver);
		}
		else
		{
			pruned_parts = scan.partitions;
		}
	}
	const uint32_t n_partitions = static_cast<uint32_t>(pruned_parts.size());

	pipeline::OpDescriptor scan_desc{};
	if (!scan.access_path.IsIndexOrBitmap())
	{
		const auto filter_inputs_slice = arena.AppendSlice(filter_inputs.data(), filter_inputs.size());
		yaap::core::RelSlice<pg_yaap::pipeline::SeqScanPartitionDesc> partitions_slice{};
		if (scan.is_partitioned && n_partitions > 0)
		{
			partitions_slice = arena.AllocateSlice<pg_yaap::pipeline::SeqScanPartitionDesc>(n_partitions);
			for (uint32_t i = 0; i < n_partitions; ++i)
			{
				const yaap::PartitionLeafSpec &leaf = pruned_parts[i];
				const Oid leaf_relid = static_cast<Oid>(leaf.relid);
				const uint16_t n_map = static_cast<uint16_t>(leaf.parent_to_leaf_attno.size());
				uint32_t byte_delta = 0;
				if (n_map > 0)
				{
					const auto map_slice = arena.AppendSlice(leaf.parent_to_leaf_attno.data(), n_map);
					const uint32_t part_elem_off =
						partitions_slice.byte_offset +
						i * static_cast<uint32_t>(sizeof(pg_yaap::pipeline::SeqScanPartitionDesc));
					byte_delta = map_slice.byte_offset - part_elem_off;
				}
				auto *descs = arena.MutableSlicePtr(partitions_slice);
				descs[i].relid = leaf_relid;
				descs[i].n_attno_map = n_map;
				descs[i]._pad0 = 0;
				descs[i].attno_map_byte_delta = byte_delta;
			}
		}

		scan_desc.kind = pipeline::OpKind::SEQ_SCAN;
		scan_desc.body.seq_scan.relid = scan.relid;
		scan_desc.body.seq_scan.n_partitions = n_partitions;
		scan_desc.body.seq_scan.output_schema = output_schema_off;
		scan_desc.body.seq_scan.filter_inputs = filter_inputs_slice;
		scan_desc.body.seq_scan.partitions = partitions_slice;
		scan_desc.body.seq_scan.filter_program = arena.PackExprProgram(scan_filter_program);
		scan_desc.body.seq_scan.n_filter_inputs = static_cast<uint16_t>(filter_inputs.size());
		scan_desc.body.seq_scan.n_runtime_filters = 0;
		scan_desc.body.seq_scan.is_partitioned = scan.is_partitioned ? 1 : 0;
		if (scan.tablesample.method != yaap::TableSampleMethod::NONE)
		{
			const auto smode = (scan.tablesample.method == yaap::TableSampleMethod::SYSTEM)
				? pg_yaap::pipeline::TableSampleModeDesc::SYSTEM
				: pg_yaap::pipeline::TableSampleModeDesc::BERNOULLI;
			scan_desc.body.seq_scan.sample_mode = static_cast<uint8_t>(smode);
			scan_desc.body.seq_scan.sample_has_seed = scan.tablesample.has_repeat_seed ? 1 : 0;
			scan_desc.body.seq_scan.sample_seed = scan.tablesample.repeat_seed;
			scan_desc.body.seq_scan.sample_cutoff = scan.tablesample.sample_cutoff;
		}
	}
	else
	{
		/* Build residual filter program (for exact index/bitmap matches) and
		 * full recheck filter program (for lossy bitmap pages or xs_recheck). */
		std::vector<FilterInputDesc> residual_inputs;
		yaap::core::ExprProgram residual_program;
		if (all_pushable_compiled && !scan.access_path.residual_filters.empty())
		{
			std::vector<Expression *> pushable_residuals;
			pushable_residuals.reserve(scan.access_path.residual_filters.size());
			for (Expression *rf : scan.access_path.residual_filters)
			{
				if (std::find(pushable_filters.begin(), pushable_filters.end(), rf) != pushable_filters.end())
					pushable_residuals.push_back(rf);
			}
			if (!pushable_residuals.empty() &&
				!TryBuildScanFilterProgram(pushable_residuals, scan.outputs, all_cols, ordered_cols,
										   lctx.runtime_resolver, lctx.runtime_param_binder, lctx.expr_cache,
										   residual_inputs, residual_program))
			{
				residual_inputs = filter_inputs;
				residual_program.CopyOwnedFrom(scan_filter_program);
			}
		}

		const auto residual_inputs_slice = arena.AppendSlice(residual_inputs.data(), residual_inputs.size());
		const auto recheck_inputs_slice = arena.AppendSlice(filter_inputs.data(), filter_inputs.size());
		const auto packed_residual_prog = arena.PackExprProgram(residual_program);
		const auto packed_recheck_prog = arena.PackExprProgram(scan_filter_program);

		if (scan.access_path.method == yaap::TableAccessMethod::BITMAP_HEAP_SCAN)
		{
			if (scan.access_path.bitmap_nodes.empty() ||
				scan.access_path.bitmap_root >= scan.access_path.bitmap_nodes.size())
				return false;

			yaap::core::RelSlice<pg_yaap::pipeline::SeqScanPartitionDesc> partitions_slice{};
			std::vector<size_t> orig_part_indices(n_partitions, 0);
			if (scan.is_partitioned && n_partitions > 0)
			{
				partitions_slice = arena.AllocateSlice<pg_yaap::pipeline::SeqScanPartitionDesc>(n_partitions);
				for (uint32_t i = 0; i < n_partitions; ++i)
				{
					const yaap::PartitionLeafSpec &leaf = pruned_parts[i];
					if (!FindOriginalPartitionIndex(scan.partitions, leaf.relid, orig_part_indices[i]))
						return false;
					const Oid leaf_relid = static_cast<Oid>(leaf.relid);
					const uint16_t n_map = static_cast<uint16_t>(leaf.parent_to_leaf_attno.size());
					uint32_t byte_delta = 0;
					if (n_map > 0)
					{
						const auto map_slice = arena.AppendSlice(leaf.parent_to_leaf_attno.data(), n_map);
						const uint32_t part_elem_off =
							partitions_slice.byte_offset +
							i * static_cast<uint32_t>(sizeof(pg_yaap::pipeline::SeqScanPartitionDesc));
						byte_delta = map_slice.byte_offset - part_elem_off;
					}
					auto *descs = arena.MutableSlicePtr(partitions_slice);
					descs[i].relid = leaf_relid;
					descs[i].n_attno_map = n_map;
					descs[i]._pad0 = 0;
					descs[i].attno_map_byte_delta = byte_delta;
				}
			}

			std::vector<pipeline::BitmapNodeSpec> node_specs;
			node_specs.reserve(scan.access_path.bitmap_nodes.size());
			for (const auto &bn : scan.access_path.bitmap_nodes)
			{
				pipeline::BitmapNodeSpec ns{};
				switch (bn.kind)
				{
					case yaap::BitmapNodeKind::INDEX_LEAF:
						ns.kind = pipeline::BitmapNodeKindDesc::INDEX_LEAF;
						break;
					case yaap::BitmapNodeKind::BITMAP_AND:
						ns.kind = pipeline::BitmapNodeKindDesc::BITMAP_AND;
						break;
					case yaap::BitmapNodeKind::BITMAP_OR:
						ns.kind = pipeline::BitmapNodeKindDesc::BITMAP_OR;
						break;
				}
				if (bn.kind == yaap::BitmapNodeKind::INDEX_LEAF)
				{
					ns.index_oid = static_cast<Oid>(bn.index_id);
					if (scan.is_partitioned)
					{
						std::vector<Oid> leaf_idx_oids(n_partitions, InvalidOid);
						for (uint32_t i = 0; i < n_partitions; ++i)
						{
							const size_t orig_idx = orig_part_indices[i];
							if (orig_idx >= bn.partition_index_ids.size() ||
								bn.partition_index_ids[orig_idx] == 0)
								return false;
							leaf_idx_oids[i] = static_cast<Oid>(bn.partition_index_ids[orig_idx]);
						}
						ns.partition_index_oids = arena.AppendSlice(leaf_idx_oids.data(), leaf_idx_oids.size());
					}
					else if (!OidIsValid(ns.index_oid))
					{
						return false;
					}
					if (!PackIndexScanKeyBounds(bn.keys, lctx, ns.keys))
						return false;
				}
				else
				{
					if (bn.children.empty())
						return false;
					ns.children = arena.AppendSlice(bn.children.data(), bn.children.size());
				}
				node_specs.push_back(ns);
			}

			scan_desc.kind = pipeline::OpKind::BITMAP_HEAP_SCAN;
			scan_desc.body.bitmap_scan.relid = scan.relid;
			scan_desc.body.bitmap_scan.n_partitions = n_partitions;
			scan_desc.body.bitmap_scan.bitmap_root = scan.access_path.bitmap_root;
			scan_desc.body.bitmap_scan.estimated_heap_pages = scan.access_path.estimated_heap_pages;
			scan_desc.body.bitmap_scan.output_schema = output_schema_off;
			scan_desc.body.bitmap_scan.residual_filter_inputs = residual_inputs_slice;
			scan_desc.body.bitmap_scan.recheck_filter_inputs = recheck_inputs_slice;
			scan_desc.body.bitmap_scan.partitions = partitions_slice;
			scan_desc.body.bitmap_scan.bitmap_nodes = arena.AppendSlice(node_specs.data(), node_specs.size());
			scan_desc.body.bitmap_scan.residual_filter_program = packed_residual_prog;
			scan_desc.body.bitmap_scan.recheck_filter_program = packed_recheck_prog;
			scan_desc.body.bitmap_scan.n_residual_filter_inputs = static_cast<uint16_t>(residual_inputs.size());
			scan_desc.body.bitmap_scan.n_recheck_filter_inputs = static_cast<uint16_t>(filter_inputs.size());
			scan_desc.body.bitmap_scan.n_runtime_filters = 0;
			scan_desc.body.bitmap_scan.is_partitioned = scan.is_partitioned ? 1 : 0;
		}
		else
		{
			/* INDEX_SCAN or INDEX_ONLY_SCAN */
			yaap::core::RelSlice<pipeline::IndexScanPartitionDesc> partitions_slice{};
			if (scan.is_partitioned)
			{
				if (scan.access_path.preserves_order && n_partitions > 1)
					return false;
				if (n_partitions > 0)
				{
					partitions_slice = arena.AllocateSlice<pipeline::IndexScanPartitionDesc>(n_partitions);
					for (uint32_t i = 0; i < n_partitions; ++i)
					{
						const yaap::PartitionLeafSpec &leaf = pruned_parts[i];
						size_t orig_idx = 0;
						if (!FindOriginalPartitionIndex(scan.partitions, leaf.relid, orig_idx) ||
							orig_idx >= scan.access_path.partition_index_ids.size() ||
							scan.access_path.partition_index_ids[orig_idx] == 0)
							return false;
						const uint16_t n_map = static_cast<uint16_t>(leaf.parent_to_leaf_attno.size());
						uint32_t byte_delta = 0;
						if (n_map > 0)
						{
							const auto map_slice = arena.AppendSlice(leaf.parent_to_leaf_attno.data(), n_map);
							const uint32_t part_elem_off =
								partitions_slice.byte_offset +
								i * static_cast<uint32_t>(sizeof(pipeline::IndexScanPartitionDesc));
							byte_delta = map_slice.byte_offset - part_elem_off;
						}
						auto *descs = arena.MutableSlicePtr(partitions_slice);
						descs[i].relid = static_cast<Oid>(leaf.relid);
						descs[i].index_oid = static_cast<Oid>(scan.access_path.partition_index_ids[orig_idx]);
						descs[i].n_attno_map = n_map;
						descs[i]._pad0 = 0;
						descs[i].attno_map_byte_delta = byte_delta;
					}
				}
			}
			else if (!OidIsValid(static_cast<Oid>(scan.access_path.index_id)))
			{
				return false;
			}

			yaap::core::RelSlice<pipeline::IndexScanKeySpec> keys_slice{};
			if (!PackIndexScanKeyBounds(scan.access_path.index_keys, lctx, keys_slice))
				return false;

			bool use_index_only = (scan.access_path.method == yaap::TableAccessMethod::INDEX_ONLY_SCAN);
			yaap::core::RelSlice<pipeline::IndexOnlyColMapSpec> ios_cols_slice{};
			if (use_index_only)
			{
				auto has_ios_attno = [&](int16_t parent_attno) -> bool {
					if (parent_attno <= 0)
						return false;
					const uint16_t want_col = static_cast<uint16_t>(parent_attno - 1);
					for (const auto &kv : scan.access_path.index_only_col_map)
					{
						if (kv.first == want_col && kv.second > 0)
							return true;
					}
					return false;
				};
				for (const ColumnSchema &cs : visible_schema)
				{
					if (!has_ios_attno(cs.src_attno))
					{
						use_index_only = false;
						break;
					}
				}
				for (const FilterInputDesc &fi : residual_inputs)
				{
					if (!has_ios_attno(static_cast<int16_t>(fi.attno)))
					{
						use_index_only = false;
						break;
					}
				}
				if (use_index_only && !scan.access_path.index_only_col_map.empty())
				{
					std::vector<pipeline::IndexOnlyColMapSpec> cmap;
					cmap.reserve(scan.access_path.index_only_col_map.size());
					for (const auto &kv : scan.access_path.index_only_col_map)
						cmap.push_back(pipeline::IndexOnlyColMapSpec{
							static_cast<uint16_t>(kv.first + 1),
							kv.second});
					ios_cols_slice = arena.AppendSlice(cmap.data(), cmap.size());
				}
			}

			scan_desc.kind = use_index_only
				? pipeline::OpKind::INDEX_ONLY_SCAN
				: pipeline::OpKind::INDEX_SCAN;
			scan_desc.body.index_scan.relid = scan.relid;
			scan_desc.body.index_scan.index_oid = static_cast<Oid>(scan.access_path.index_id);
			scan_desc.body.index_scan.n_partitions = n_partitions;
			scan_desc.body.index_scan.estimated_heap_pages = scan.access_path.estimated_heap_pages;
			scan_desc.body.index_scan.estimated_index_rows = scan.access_path.estimated_index_rows;
			scan_desc.body.index_scan.output_schema = output_schema_off;
			scan_desc.body.index_scan.residual_filter_inputs = residual_inputs_slice;
			scan_desc.body.index_scan.recheck_filter_inputs = recheck_inputs_slice;
			scan_desc.body.index_scan.partitions = partitions_slice;
			scan_desc.body.index_scan.index_keys = keys_slice;
			scan_desc.body.index_scan.index_only_cols = ios_cols_slice;
			scan_desc.body.index_scan.residual_filter_program = packed_residual_prog;
			scan_desc.body.index_scan.recheck_filter_program = packed_recheck_prog;
			scan_desc.body.index_scan.n_residual_filter_inputs = static_cast<uint16_t>(residual_inputs.size());
			scan_desc.body.index_scan.n_recheck_filter_inputs = static_cast<uint16_t>(filter_inputs.size());
			scan_desc.body.index_scan.is_partitioned = scan.is_partitioned ? 1 : 0;
			scan_desc.body.index_scan.is_index_only = use_index_only ? 1 : 0;
			scan_desc.body.index_scan.is_backward =
				(scan.access_path.direction == yaap::IndexScanDirection::BACKWARD) ? 1 : 0;
			scan_desc.body.index_scan.preserves_order = scan.access_path.preserves_order ? 1 : 0;
			scan_desc.body.index_scan.n_runtime_filters = 0;
		}
	}

	out.pipeline_id = lctx.builder->EmitLeafSource(scan_desc);
	out.cols = std::move(visible_cols);
	out.schema = std::move(visible_schema);
	out.outputs.clear();
	out.outputs.reserve(out.cols.size());
	for (const ColumnRef &ref : out.cols)
	{
		bool matched = false;
		for (const auto &output : scan.outputs)
		{
			if (ref == output.binding)
			{
				out.outputs.push_back(output);
				matched = true;
				break;
			}
		}
		if (matched)
			continue;
		if (ref.table_index != scan.table_index || !ref.IsValid())
			continue;
		const size_t column_idx = ref.column_index.index;
		const AttrNumber pg_attno = static_cast<AttrNumber>(column_idx + 1);
		std::string col_name;
		yaap::postgres::InvokePgKernelCall([&]() {
			char *attname = get_attname(scan.relid, pg_attno, true);
			if (attname != nullptr)
			{
				col_name.assign(attname);
				pfree(attname);
			}
		});
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			ref,
			scan.table_name,
			!col_name.empty() ? std::move(col_name) : ("col" + std::to_string(pg_attno)),
			column_idx < scan.column_types.size()
				? scan.column_types[column_idx].logical_type
				: yaap::core::LogicalType::Invalid()});
	}
	out.estimated_groups = 0;
	if (!deferred_scan_filters.empty())
	{
		if (!ApplyCompiledFilters(std::move(out), deferred_scan_filters, lctx, out))
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				elog(LOG, "pg_yaap: optimizer scan rejected: compiled filter lowering failed n_filters=%zu", deferred_scan_filters.size());
			return false;
		}
	}
	return true;
}

bool
CompileDummyScanNode(const PhysicalDummyScan &scan,
					 LoweringContext &lctx,
					 CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;

	ColumnSchema col{};
	if (!MapProjectedExprSchema(yaap::core::LogicalType::Boolean(), lctx.type_registry, 0, col))
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			elog(LOG, "pg_yaap: optimizer dummy scan rejected: schema mapping failed");
		return false;
	}

	std::vector<ColumnSchema> schema{col};

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::DUMMY_SCAN;
	out.pipeline_id = lctx.builder->EmitLeafSource(desc);
	out.cols.clear();
	out.cols.push_back(ColumnRef{scan.table_index, yaap::ProjectionIndex{0}});
	out.schema = std::move(schema);
	out.outputs = scan.outputs;
	if (out.outputs.empty())
	{
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			ColumnRef{scan.table_index, yaap::ProjectionIndex{0}},
			"dummy",
			"__yaap_dummy",
			yaap::core::LogicalType::Boolean()});
	}
	out.estimated_groups = 1;
	return true;
}

bool
CompileValuesScanNode(const PhysicalValuesScan &scan,
					  LoweringContext &lctx,
					  CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;
	if (scan.column_types.empty())
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			elog(LOG, "pg_yaap: optimizer values scan rejected: empty column_types");
		return false;
	}

	std::vector<size_t> active_cols;
	if (scan.projected_columns.empty())
	{
		active_cols.reserve(scan.column_types.size());
		for (size_t i = 0; i < scan.column_types.size(); ++i)
			active_cols.push_back(i);
	}
	else
	{
		for (const auto &proj_idx : scan.projected_columns)
		{
			if (proj_idx.index >= scan.column_types.size())
				return false;
			if (std::find(active_cols.begin(), active_cols.end(), proj_idx.index) == active_cols.end())
				active_cols.push_back(proj_idx.index);
		}
	}
	if (active_cols.empty())
		return false;

	if (active_cols.size() > kDataChunkMaxSlots)
	{
		if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
			elog(LOG, "pg_yaap: optimizer values scan rejected: too many columns (%zu)", active_cols.size());
		return false;
	}

	std::vector<ColumnSchema> schema;
	std::vector<ColumnRef> cols;
	std::vector<yaap::PhysicalOperator::OutputColumn> outputs;
	schema.reserve(active_cols.size());
	cols.reserve(active_cols.size());
	outputs.reserve(active_cols.size());

	for (size_t c = 0; c < active_cols.size(); ++c)
	{
		const size_t orig_col = active_cols[c];
		const auto &lt = scan.column_types[orig_col].logical_type;
		ColumnSchema cs{};
		if (!MapProjectedExprSchema(lt, lctx.type_registry, static_cast<uint16_t>(c), cs))
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				elog(LOG, "pg_yaap: optimizer values scan rejected: MapProjectedExprSchema failed col=%zu", orig_col);
			return false;
		}
		schema.push_back(cs);
		const ColumnRef ref{scan.table_index, yaap::ProjectionIndex{orig_col}};
		cols.push_back(ref);
		std::string cname = orig_col < scan.output_names.size()
			? scan.output_names[orig_col]
			: ("column" + std::to_string(orig_col + 1));
		outputs.push_back(yaap::PhysicalOperator::OutputColumn{ref, "values", std::move(cname), lt});
	}

	if (scan.rows.size() > std::numeric_limits<uint32_t>::max())
		return false;
	const uint32_t total_rows = static_cast<uint32_t>(scan.rows.size());
	const size_t n_cols = active_cols.size();

	std::vector<yaap::core::ExprProgram> row_programs;
	row_programs.reserve(scan.rows.size());
	for (size_t r = 0; r < scan.rows.size(); ++r)
	{
		const auto &row_exprs = scan.rows[r];
		yaap::core::ExprProgram row_prog;
		uint16_t next_slot = 0;
		for (size_t c = 0; c < n_cols; ++c)
		{
			const size_t orig_col = active_cols[c];
			if (orig_col >= row_exprs.size() || row_exprs[orig_col] == nullptr)
				return false;
			ExprCompileResult comp_res{};
			if (!CompileOptimizerExpr(row_exprs[orig_col], row_prog, next_slot,
									  nullptr, {}, {}, nullptr, comp_res, true,
									  lctx.runtime_resolver, lctx.runtime_param_binder))
				return false;
		}
		row_programs.push_back(std::move(row_prog));
	}

	const yaap::core::RelOffset output_schema_off = PackSchemaDescriptor(lctx.builder->arena(), schema);
	if (output_schema_off.empty())
		return false;

	std::vector<yaap::core::FlatExprProgramDesc> packed_rows;
	packed_rows.reserve(row_programs.size());
	for (const auto &prog : row_programs)
		packed_rows.push_back(lctx.builder->arena().PackExprProgram(prog));
	pipeline::OpDescriptor val_desc{};
	val_desc.kind = pipeline::OpKind::VALUES_SCAN;
	val_desc.body.values_scan.output_schema = output_schema_off;
	val_desc.body.values_scan.row_programs = lctx.builder->arena().AppendSlice(packed_rows.data(), packed_rows.size());
	out.pipeline_id = lctx.builder->EmitLeafSource(val_desc);
	out.cols = std::move(cols);
	out.schema = std::move(schema);
	out.outputs = std::move(outputs);
	out.estimated_groups = total_rows;
	return true;
}

}  // namespace pg_yaap::compiler_detail
