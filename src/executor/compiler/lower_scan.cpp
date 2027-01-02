#include "compiler/pipeline_compiler_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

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
					   uint32_t rhs_oid,
					   int32_t rhs_typmod,
					   int16_t typlen,
					   bool typbyval,
					   const yaap::core::TypeRegistry &reg,
					   yaap::core::CompiledPlanArenaBuilder &arena,
					   pipeline::IndexKeyArgSpec &out_arg)
{
	out_arg = pipeline::IndexKeyArgSpec{};
	out_arg.param_slot = UINT16_MAX;
	bool isnull = false;
	uint64_t inline_datum = 0;
	yaap::core::CoreHostVector<uint8_t> raw_bytes;
	if (!pg_yaap::host_ops::EncodeIndexKeyConst(
			val, rhs_oid, rhs_typmod, typlen, typbyval,
			reg, isnull, inline_datum, raw_bytes))
		return false;
	if (isnull)
	{
		out_arg.is_const_null = 1;
		return true;
	}
	if (typbyval)
	{
		out_arg.is_byval = 1;
		out_arg.inline_datum = inline_datum;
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

		if (b.kind == yaap::IndexKeyBoundKind::SCALAR_CMP ||
			b.kind == yaap::IndexKeyBoundKind::IN_LIST)
		{
			pg_yaap::HostIndexKeyBindingInfo hinfo{};
			if (!pg_yaap::host_ops::UnpackIndexKeyBinding(b.host_key_binding.get(), hinfo))
				return false;
			ks.strategy_num = hinfo.strategy_num;
			ks.subtype_oid = hinfo.subtype_oid;
			ks.collation_oid = hinfo.collation_oid;
			ks.op_func_oid = hinfo.op_func_oid;
			ks.rhs_type_oid = hinfo.rhs_type_oid;
			ks.array_type_oid = hinfo.array_type_oid;
			ks.rhs_typlen = hinfo.rhs_typlen;
			ks.rhs_typbyval = hinfo.rhs_typbyval ? 1u : 0u;
			ks.rhs_typalign = hinfo.rhs_typalign;

			if (b.args.empty() || ks.op_func_oid == 0 || ks.rhs_type_oid == 0)
				return false;
			if (b.kind == yaap::IndexKeyBoundKind::IN_LIST && ks.array_type_oid == 0)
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
							ce->val, ks.rhs_type_oid, hinfo.rhs_typmod, hinfo.rhs_typlen, hinfo.rhs_typbyval, lctx.type_registry, arena, as))
						return false;
				}
				else if (arg_expr->type == ExpressionType::BOUND_PARAM ||
						 arg_expr->type == ExpressionType::BOUND_SQL_VALUE)
				{
					const int32_t arg_tm = (arg_expr->type == ExpressionType::BOUND_PARAM)
						? static_cast<const yaap::BoundParamExpression *>(arg_expr)->typmod
						: static_cast<const yaap::BoundSqlValueExpression *>(arg_expr)->typmod;
					const int32_t eff_tm = (arg_tm >= 0) ? arg_tm : hinfo.rhs_typmod;
					if (lctx.runtime_param_binder != nullptr && (*lctx.runtime_param_binder))
					{
						uint32_t slot = 0;
						yaap::core::LogicalType bound_lt{};
						if (!(*lctx.runtime_param_binder)(*arg_expr, slot, bound_lt) || slot >= UINT16_MAX)
							return false;
						as.param_slot = static_cast<uint16_t>(slot);
						as.is_decimal = (bound_lt.id == yaap::core::LogicalTypeId::DECIMAL) ? 1 : 0;
						as.decimal_scale = bound_lt.scale;
						as.codec = pg_yaap::host_ops::BuildColumnCodecSpec(bound_lt, lctx.type_registry);
						as.codec.host_type_tag = static_cast<uint32_t>(ks.rhs_type_oid);
						if (eff_tm >= 0)
							as.codec.host_type_mod = eff_tm;
					}
					else if (lctx.runtime_resolver != nullptr && (*lctx.runtime_resolver))
					{
						yaap::core::Value rval;
						if (!(*lctx.runtime_resolver)(*arg_expr, rval) ||
							!PackConstValueToKeyArg(
								rval, ks.rhs_type_oid, eff_tm, hinfo.rhs_typlen, hinfo.rhs_typbyval, lctx.type_registry, arena, as))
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
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer scan rejected: failed to enumerate projected table columns relid=%u projected=%zu",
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
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer scan rejected: BuildOrderedSeqScanColumnsFromTypes failed relid=%u", scan.relid);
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
		if (lctx.pruned_scan_partitions != nullptr)
		{
			auto it = lctx.pruned_scan_partitions->find(&scan);
			if (it != lctx.pruned_scan_partitions->end())
				pruned_parts = it->second;
			else
				pruned_parts = scan.partitions;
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
				const uint32_t leaf_relid = leaf.relid;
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
			const double pct = scan.tablesample.sample_percent;
			uint64_t cutoff = 0;
			if (pct >= 100.0)
				cutoff = static_cast<uint64_t>(UINT32_MAX) + 1ULL;
			else if (pct > 0.0)
				cutoff = static_cast<uint64_t>(
					std::rint((static_cast<double>(UINT32_MAX) + 1.0) * pct / 100.0));
			scan_desc.body.seq_scan.sample_mode = static_cast<uint8_t>(smode);
			scan_desc.body.seq_scan.sample_has_seed = scan.tablesample.has_repeat_seed ? 1 : 0;
			scan_desc.body.seq_scan.sample_seed = scan.tablesample.repeat_seed;
			scan_desc.body.seq_scan.sample_cutoff = cutoff;
		}
		if (scan.emit_rowref)
		{
			const uint16_t rr_slot = NextFreeSlot(visible_schema);
			ColumnSchema rr_cs{};
			if (rr_slot >= kDataChunkMaxSlots ||
			    !MapProjectedExprSchema(yaap::core::LogicalType::Bigint(), lctx.type_registry, rr_slot, rr_cs))
				return false;
			rr_cs.src_attno = 0;
			scan_desc.body.seq_scan.emit_rowref = 1;
			scan_desc.body.seq_scan.rowref_chunk_slot = rr_slot;
			visible_cols.push_back(scan.rowref_binding);
			visible_schema.push_back(rr_cs);
			lctx.rowref_scan_sources[{scan.rowref_binding.table_index.index,
			                          scan.rowref_binding.column_index.index}] =
				RowRefScanSourceInfo{
					scan.relid,
					scan_desc.body.seq_scan.is_partitioned,
					n_partitions,
					partitions_slice};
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
					const uint32_t leaf_relid = leaf.relid;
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
					ns.index_oid = bn.index_id;
					if (scan.is_partitioned)
					{
						std::vector<uint32_t> leaf_idx_oids(n_partitions, 0u);
						for (uint32_t i = 0; i < n_partitions; ++i)
						{
							const size_t orig_idx = orig_part_indices[i];
							if (orig_idx >= bn.partition_index_ids.size() ||
								bn.partition_index_ids[orig_idx] == 0)
								return false;
							leaf_idx_oids[i] = bn.partition_index_ids[orig_idx];
						}
						ns.partition_index_oids = arena.AppendSlice(leaf_idx_oids.data(), leaf_idx_oids.size());
					}
					else if (ns.index_oid == 0)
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
						descs[i].relid = leaf.relid;
						descs[i].index_oid = scan.access_path.partition_index_ids[orig_idx];
						descs[i].n_attno_map = n_map;
						descs[i]._pad0 = 0;
						descs[i].attno_map_byte_delta = byte_delta;
					}
				}
			}
			else if (scan.access_path.index_id == 0)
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
			scan_desc.body.index_scan.index_oid = scan.access_path.index_id;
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
	{
		DraftPipeline &scan_pipe = lctx.builder->Pipeline(out.pipeline_id);
		scan_pipe.has_source_table = true;
		scan_pipe.source_table_index = scan.table_index;
	}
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
		std::string col_name =
			(column_idx < scan.column_names.size() && !scan.column_names[column_idx].empty())
				? scan.column_names[column_idx]
				: ("col" + std::to_string(column_idx + 1));
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			ref,
			scan.table_name,
			std::move(col_name),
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
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer scan rejected: compiled filter lowering failed n_filters=%zu", deferred_scan_filters.size());
			return false;
		}
	}
	return true;
}

bool
CompileHeapFetchNode(const PhysicalHeapFetch &hf,
                     LoweringContext &lctx,
                     CompiledStream &out)
{
	if (hf.children.size() != 1 || hf.children[0] == nullptr || lctx.builder == nullptr)
		return false;

	CompiledStream child;
	if (!CompileOptimizerNode(*hf.children[0], lctx, child) || !child.valid())
		return false;

	const ColumnSchema *rowref_col = nullptr;
	if (!LookupRawColumn(hf.rowref_binding, child.cols, child.schema, rowref_col) ||
	    rowref_col == nullptr)
		return false;
	const uint16_t rowref_slot = rowref_col->chunk_slot;

	std::vector<ColumnRef> fetched_refs;
	std::vector<ColumnSchema> fetch_schema;
	fetched_refs.reserve(hf.fetch_columns.size());
	fetch_schema.reserve(hf.fetch_columns.size());
	uint16_t next_slot = NextFreeSlot(child.schema);
	for (const auto &fc : hf.fetch_columns)
	{
		if (fc.index >= hf.column_types.size() || next_slot >= kDataChunkMaxSlots)
			return false;
		ColumnSchema cs{};
		if (!MapLogicalTypeToColumnSchema(
				hf.column_types[fc.index].logical_type,
				lctx.type_registry,
				next_slot++,
				static_cast<int16_t>(fc.index + 1),
				cs))
			return false;
		fetched_refs.push_back(ColumnRef{hf.table_index, fc});
		fetch_schema.push_back(cs);
	}

	auto &arena = lctx.builder->arena();
	const yaap::core::RelOffset fetch_schema_off = PackSchemaDescriptor(arena, fetch_schema);
	if (fetch_schema_off.empty())
		return false;

	uint32_t relid = hf.relid;
	uint8_t is_partitioned = hf.is_partitioned ? 1 : 0;
	uint32_t n_partitions = static_cast<uint32_t>(hf.partitions.size());
	yaap::core::RelSlice<pg_yaap::pipeline::SeqScanPartitionDesc> partitions_slice{};

	auto src_it = lctx.rowref_scan_sources.find(
		{hf.rowref_binding.table_index.index, hf.rowref_binding.column_index.index});
	if (src_it != lctx.rowref_scan_sources.end())
	{
		relid = src_it->second.relid;
		is_partitioned = src_it->second.is_partitioned;
		n_partitions = src_it->second.n_partitions;
		partitions_slice = src_it->second.partitions;
	}
	else if (hf.is_partitioned && n_partitions > 0)
	{
		partitions_slice = arena.AllocateSlice<pg_yaap::pipeline::SeqScanPartitionDesc>(n_partitions);
		for (uint32_t i = 0; i < n_partitions; ++i)
		{
			const yaap::PartitionLeafSpec &leaf = hf.partitions[i];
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
			descs[i].relid = leaf.relid;
			descs[i].n_attno_map = n_map;
			descs[i]._pad0 = 0;
			descs[i].attno_map_byte_delta = byte_delta;
		}
	}

	pipeline::OpDescriptor fetch_desc{};
	fetch_desc.kind = pipeline::OpKind::HEAP_FETCH;
	fetch_desc.body.heap_fetch.relid = relid;
	fetch_desc.body.heap_fetch.n_partitions = n_partitions;
	fetch_desc.body.heap_fetch.fetch_schema = fetch_schema_off;
	fetch_desc.body.heap_fetch.partitions = partitions_slice;
	fetch_desc.body.heap_fetch.rowref_chunk_slot = rowref_slot;
	fetch_desc.body.heap_fetch.is_partitioned = is_partitioned;
	lctx.builder->AppendMidOp(child.pipeline_id, fetch_desc, false);

	/* Combine eager columns from child (excluding rowref) + fetched deferred columns,
	 * ordered according to hf.outputs. */
	std::vector<ColumnRef> avail_cols;
	std::vector<ColumnSchema> avail_schema;
	avail_cols.reserve(child.cols.size() + fetched_refs.size());
	avail_schema.reserve(child.schema.size() + fetch_schema.size());
	for (size_t i = 0; i < child.cols.size() && i < child.schema.size(); ++i)
	{
		if (child.cols[i] == hf.rowref_binding)
			continue;
		avail_cols.push_back(child.cols[i]);
		avail_schema.push_back(child.schema[i]);
	}
	for (size_t i = 0; i < fetched_refs.size() && i < fetch_schema.size(); ++i)
	{
		avail_cols.push_back(fetched_refs[i]);
		avail_schema.push_back(fetch_schema[i]);
	}

	out.pipeline_id = child.pipeline_id;
	out.cols.clear();
	out.schema.clear();
	out.outputs.clear();
	for (const auto &oc : hf.outputs)
	{
		const ColumnSchema *cs = nullptr;
		if (!LookupRawColumn(oc.binding, avail_cols, avail_schema, cs) || cs == nullptr)
			return false;
		out.cols.push_back(oc.binding);
		out.schema.push_back(*cs);
		out.outputs.push_back(oc);
	}
	out.estimated_groups = child.estimated_groups;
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
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer dummy scan rejected: schema mapping failed");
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
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer values scan rejected: empty column_types");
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
			pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer values scan rejected: too many columns (%zu)", active_cols.size());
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
				pg_yaap::host_ops::TraceLogf("pg_yaap: optimizer values scan rejected: MapProjectedExprSchema failed col=%zu", orig_col);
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
