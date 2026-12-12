#include "compiler/pipeline_compiler_internal.hpp"
#include "postgres/binding/partition_pruner.hpp"

#include <algorithm>
#include <limits>

extern "C" {
#include "storage/lmgr.h"
}

namespace pg_yaap::compiler_detail {

static bool
LookupProjectionInputColumn(const BoundColumnRefExpression *expr,
							const std::vector<yaap::PhysicalOperator::OutputColumn> *outputs,
							const std::vector<ColumnRef> &cols,
							const std::vector<ColumnSchema> &schema,
							ColumnRef &out_ref,
							const ColumnSchema *&out_col)
{
	if (expr == nullptr)
		return false;

	return LookupNamedExprInputColumn(expr, outputs, cols, schema, out_ref, out_col);
}

static bool
TryBuildPureProjection(const PhysicalProjection &projection,
					   CompiledStream &child,
					   CompiledStream &out)
{
	if (projection.select_list.size() != child.cols.size() ||
	    projection.outputs.size() != projection.select_list.size() ||
	    child.cols.size() != child.schema.size())
		return false;

	std::vector<ColumnRef> output_cols;
	std::vector<ColumnSchema> new_schema;
	output_cols.reserve(projection.select_list.size());
	new_schema.reserve(projection.select_list.size());
	for (size_t idx = 0; idx < projection.select_list.size(); ++idx)
	{
		Expression *expr = projection.select_list[idx];
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr);
		if (col_expr == nullptr)
			return false;
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupProjectionInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, col) || col == nullptr)
			return false;
		if (ref != child.cols[idx] ||
			col->chunk_slot != child.schema[idx].chunk_slot ||
			col->storage_phys != child.schema[idx].storage_phys ||
			pg_yaap::pipeline::ColumnSchemaIsDecimal(*col) !=
				pg_yaap::pipeline::ColumnSchemaIsDecimal(child.schema[idx]) ||
			pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(*col) !=
				pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(child.schema[idx]) ||
			!col->logical_type.ExactEquals(child.schema[idx].logical_type) ||
			col->typmod != child.schema[idx].typmod)
			return false;
		output_cols.push_back(projection.outputs[idx].binding);
		new_schema.push_back(*col);
	}
	out.pipeline_id = child.pipeline_id;
	out.cols = std::move(output_cols);
	out.schema = std::move(new_schema);
	out.outputs = projection.outputs;
	out.estimated_groups = child.estimated_groups;
	return true;
}

bool
CompileProjectionNode(const PhysicalProjection &projection,
					  LoweringContext &lctx,
					  CompiledStream &out)
{
	if (projection.children.size() != 1 || projection.children[0] == nullptr ||
	    lctx.builder == nullptr || projection.select_list.size() != projection.outputs.size())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer projection rejected: invalid child/output shape");
		return false;
	}
	CompiledStream child;
	if (!CompileOptimizerNode(*projection.children[0], lctx, child) || !child.valid())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer projection rejected: child translation failed");
		return false;
	}

	if (TryBuildPureProjection(projection, child, out))
		return true;

	yaap::core::ExprProgram program;
	std::vector<ColumnSchema> out_schema;
	out_schema.reserve(projection.select_list.size());
	uint16_t next_slot = NextFreeSlot(child.schema);
	const auto &reg = lctx.type_registry;
	for (Expression *expr : projection.select_list)
	{
		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(expr, program, next_slot, &child.outputs,
								  child.cols, child.schema, nullptr,
								  comp_res, false, lctx.runtime_resolver, lctx.runtime_param_binder))
		{
			if (pg_yaap_trace_hooks)
			{
				if (expr->type == ExpressionType::BOUND_COLUMN_REF)
				{
					const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
					elog(LOG,
						 "pg_yaap: optimizer projection missing bound col=(%zu,%zu) child_cols=%zu",
						 col_expr->binding.table_index.index,
						 col_expr->binding.column_index.index,
						 child.cols.size());
				}
				else if (expr->type == ExpressionType::BOUND_FUNCTION)
				{
					elog(LOG, "pg_yaap: optimizer projection rejected: expr compile failed fn=%s children=%zu",
						 static_cast<const BoundFunctionExpression *>(expr)->function_name.c_str(),
						 static_cast<const BoundFunctionExpression *>(expr)->children.size());
				}
				else if (expr->type == ExpressionType::BOUND_AGGREGATE)
				{
					elog(LOG, "pg_yaap: optimizer projection rejected: expr compile failed agg=%s",
						 static_cast<const BoundAggregateExpression *>(expr)->function_name.c_str());
				}
				else
				{
					elog(LOG, "pg_yaap: optimizer projection rejected: expr compile failed type=%d",
						 static_cast<int>(expr->type));
				}
			}
			return false;
		}
		ColumnSchema mapped{};
		if (expr->type == ExpressionType::BOUND_COLUMN_REF)
		{
			ColumnRef ref{};
			const ColumnSchema *source_col = nullptr;
			const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
			if (!LookupProjectionInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, source_col) ||
				source_col == nullptr)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG,
						 "pg_yaap: optimizer projection rejected: missing source schema for bound col=(%zu,%zu)",
						 col_expr->binding.table_index.index,
						 col_expr->binding.column_index.index);
				return false;
			}
			mapped = *source_col;
			mapped.chunk_slot = comp_res.slot;
		}
		else if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer projection rejected: schema mapping failed type=%s slot=%u scale=%d",
					 comp_res.type.ToString().c_str(), comp_res.slot, comp_res.numeric_scale);
			return false;
		}
		out_schema.push_back(mapped);
	}

	pipeline::OpDescriptor proj_desc{};
	proj_desc.kind = pipeline::OpKind::PROJECTION;
	proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(program);
	lctx.builder->AppendMidOp(child.pipeline_id, proj_desc, false);

	out.pipeline_id = child.pipeline_id;
	out.schema = std::move(out_schema);
	out.outputs = projection.outputs;
	out.cols.clear();
	out.cols.reserve(projection.outputs.size());
	for (const auto &oc : projection.outputs)
		out.cols.push_back(oc.binding);
	out.estimated_groups = child.estimated_groups;
	return true;
}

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
					   const yaap::core::TypeRegistry &reg,
					   yaap::core::CompiledPlanArenaBuilder &arena,
					   pipeline::IndexKeyArgSpec &out_arg)
{
	out_arg = pipeline::IndexKeyArgSpec{};
	out_arg.param_slot = UINT16_MAX;
	Datum d = 0;
	bool isnull = false;
	int16 typlen = 0;
	bool typbyval = false;
	std::vector<uint8_t> raw_bytes;
	const bool ok = yaap::postgres::InvokePgKernelCall([&]() -> bool {
		if (!yaap::postgres::PgEdgeCodec::ValueToDatum(val, rhs_oid, rhs_typmod, reg, d, isnull))
			return false;
		if (isnull)
			return true;
		get_typlenbyval(rhs_oid, &typlen, &typbyval);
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
							ce->val, ks.rhs_type_oid, b.rhs_typmod, lctx.type_registry, arena, as))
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
								rval, ks.rhs_type_oid, b.rhs_typmod, lctx.type_registry, arena, as))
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
	if (!BuildProjectedTableColumnRefs(scan.relid,
									   scan.table_index,
									   scan.projected_columns,
									   projected_cols))
	{
		if (pg_yaap_trace_hooks)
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
		if (pg_yaap_trace_hooks)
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
		pruned_parts = yaap::postgres::PrunePartitionedTableScan(
			scan.relid,
			scan.filters,
			scan.table_index,
			lctx.type_registry,
			scan.partitions,
			lctx.runtime_resolver);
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
		const char *attname = get_attname(scan.relid, pg_attno, true);
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			ref,
			scan.table_name,
			attname != nullptr ? std::string(attname) : ("col" + std::to_string(pg_attno)),
			column_idx < scan.column_types.size()
				? scan.column_types[column_idx].logical_type
				: yaap::core::LogicalType::Invalid()});
	}
	out.estimated_groups = 0;
	if (!deferred_scan_filters.empty())
	{
		if (!ApplyCompiledFilters(std::move(out), deferred_scan_filters, lctx, out))
		{
			if (pg_yaap_trace_hooks)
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
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer dummy scan rejected: schema mapping failed");
		return false;
	}

	std::vector<ColumnSchema> schema{col};

	pipeline::OpDescriptor desc{};
	desc.kind = pipeline::OpKind::DUMMY_SCAN;
	out.pipeline_id = lctx.builder->EmitLeafSource(desc);
	out.cols = {ColumnRef{scan.table_index, yaap::ProjectionIndex{0}}};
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
		if (pg_yaap_trace_hooks)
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
		if (pg_yaap_trace_hooks)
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
			if (pg_yaap_trace_hooks)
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

bool
CompileHashAggregateNode(const PhysicalHashAggregate &agg,
						 LoweringContext &lctx,
						 CompiledStream &out)
{
	if (agg.children.size() != 1 || agg.children[0] == nullptr || lctx.builder == nullptr)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: invalid child/builder");
		return false;
	}
	CompiledStream child;
	if (!CompileOptimizerNode(*agg.children[0], lctx, child) || !child.valid())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: child translation failed");
		return false;
	}
	AggBuildState agg_state;
	TupleDataLayoutInit(&agg_state.hash_layout);
	uint16_t next_slot = NextFreeSlot(child.schema);
	const auto &reg = lctx.type_registry;
	std::vector<ColumnRef> effective_cols = child.cols;
	std::vector<ColumnSchema> effective_schema = child.schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> effective_outputs = child.outputs;

	for (const auto &pp : agg.pre_projections)
	{
		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(pp.expr,
								  agg_state.expr_program,
								  next_slot,
								  &child.outputs,
								  child.cols,
								  child.schema,
								  &agg_state.materialized_exprs,
								  comp_res,
								  false,
								  lctx.runtime_resolver,
								  lctx.runtime_param_binder))
			return false;
		if (pp.expr != nullptr && pp.expr->type != ExpressionType::BOUND_COLUMN_REF)
		{
			agg_state.materialized_exprs.push_back(MaterializedOptExpr{
				pp.expr, comp_res.type, comp_res.phys, comp_res.numeric_scale, comp_res.slot});
		}
		ColumnSchema mapped{};
		if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
			return false;
		effective_cols.push_back(pp.binding);
		effective_schema.push_back(mapped);
		effective_outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			pp.binding, "agg_pre", "in", comp_res.type});
	}

	for (Expression *expr : agg.expressions)
	{
		const auto *bound_agg = dynamic_cast<const BoundAggregateExpression *>(expr);
		if (bound_agg == nullptr)
			return false;
		ClassifiedOptimizerAgg classified{};
		if (!ClassifyOptimizerAggregate(bound_agg,
										&effective_outputs,
										effective_cols,
										effective_schema,
										reg,
										agg_state.expr_program,
										agg_state.materialized_exprs,
										next_slot,
										classified,
										lctx.runtime_resolver,
										lctx.runtime_param_binder))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: aggregate classify failed fn=%s",
					 bound_agg != nullptr ? bound_agg->function_name.c_str() : "<null>");
			return false;
		}
		agg_state.agg_input_cols.push_back(classified.input_col_idx);
		agg_state.agg_kinds.push_back(classified.kind);
		agg_state.agg_numeric_scales.push_back(classified.numeric_scale);
		agg_state.agg_out_types.push_back(classified.out_type);
		agg_state.agg_input_phys.push_back(classified.input_phys);
		agg_state.agg_output_phys.push_back(classified.output_phys);
		agg_state.agg_input_is_string.push_back(classified.input_is_string ? 1 : 0);
		agg_state.agg_input_flags.push_back(classified.input_flags);
		agg_state.agg_state_widths.push_back(classified.state_width);
		agg_state.agg_state_aligns.push_back(classified.state_align);
		agg_state.agg_hashes.push_back(classified.agg_hash);
		agg_state.agg_collations.push_back(classified.collation_oid);
		agg_state.classified_aggs.push_back(std::move(classified));
	}
	size_t distinct_agg_count = 0;
	for (const auto &c : agg_state.classified_aggs)
	{
		if ((c.agg_flags & pg_yaap::pipeline::kTdcAggFlagDistinct) != 0 ||
			c.kind == TdcAggKind::COUNT_DISTINCT_NONNULL)
			++distinct_agg_count;
	}

	std::vector<ColumnRef> group_cols;
	group_cols.reserve(agg.groups.size());
	agg_state.group_schemas.reserve(agg.groups.size());
	for (size_t group_idx = 0; group_idx < agg.groups.size(); ++group_idx)
	{
		const auto *group_col = dynamic_cast<const BoundColumnRefExpression *>(agg.groups[group_idx]);
		if (group_col == nullptr)
			return false;
		ColumnRef input_ref{};
		const ColumnSchema *input_col = nullptr;
		if ((!LookupNamedExprInputColumn(group_col,
										 &effective_outputs,
										 effective_cols,
										 effective_schema,
										 input_ref,
										 input_col) ||
			 input_col == nullptr) &&
			(!LookupBindingColumn(group_col->binding,
								  effective_cols,
								  effective_schema,
								  input_ref,
								  input_col) ||
			 input_col == nullptr))
		{
			return false;
		}
		group_cols.push_back(input_ref);
		agg_state.group_schemas.push_back(*input_col);
	}

	if (!BuildHashGroupLayout(group_cols,
							  effective_cols,
							  effective_schema,
							  agg_state.agg_input_cols,
							  agg_state.agg_kinds,
							  agg_state.agg_numeric_scales,
							  agg_state.hash_layout,
							  &agg_state.agg_state_widths,
							  &agg_state.agg_state_aligns,
							  &agg_state.agg_hashes))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer agg rejected: BuildHashGroupLayout failed groups=%zu aggs=%zu",
				 group_cols.size(), agg_state.agg_input_cols.size());
		return false;
	}
	for (size_t i = 0; i < agg_state.classified_aggs.size() && i < agg_state.hash_layout.aggregates.size(); ++i)
	{
		const auto &c = agg_state.classified_aggs[i];
		pg_yaap::pipeline::TdcAggregateDesc &d = agg_state.hash_layout.aggregates[i];
		d.input_is_string = c.input_is_string ? 1 : 0;
		d.input_phys = yaap::core::CanonicalBankType(c.input_phys);
		d.input2_phys = yaap::core::CanonicalBankType(c.input2_phys);
		d.output_phys = yaap::core::CanonicalBankType(c.output_phys);
		d.input_flags = c.input_flags;
		d.input2_flags = c.input2_flags;
		d.collation_oid = c.collation_oid;
		d.src_col2_idx = c.src_col2_idx;
		d.filter_col_idx = c.filter_col_idx;
		d.direct_col_idx = c.direct_col_idx;
		d.direct_param_slot = c.direct_param_slot;
		d.agg_flags = c.agg_flags;
		d.list_subkind = c.list_subkind;
		d.input_numeric_scale = c.input_numeric_scale;
		d.elem_type_oid = c.elem_type_oid;
		d.elem_typmod = c.elem_typmod;
		d.const_direct_f64 = c.const_direct_f64;
		if (!c.order_keys.empty())
		{
			if (agg_state.hash_layout.agg_order_keys.size() + c.order_keys.size() > UINT16_MAX)
				return false;
			d.order_key_offset = static_cast<uint16_t>(agg_state.hash_layout.agg_order_keys.size());
			d.order_key_count = static_cast<uint16_t>(c.order_keys.size());
			for (const auto &ok : c.order_keys)
				agg_state.hash_layout.agg_order_keys.push_back(ok);
		}
		if (!c.distinct_cols.empty())
		{
			if (agg_state.hash_layout.agg_distinct_cols.size() + c.distinct_cols.size() > UINT16_MAX)
				return false;
			d.distinct_col_offset = static_cast<uint16_t>(agg_state.hash_layout.agg_distinct_cols.size());
			d.distinct_col_count = static_cast<uint16_t>(c.distinct_cols.size());
			for (const auto &dc : c.distinct_cols)
				agg_state.hash_layout.agg_distinct_cols.push_back(dc);
		}
	}
	bool allow_perfect_hash = (distinct_agg_count == 0);
	for (const auto &a : agg_state.hash_layout.aggregates)
	{
		if (!allow_perfect_hash)
			break;
		if (a.filter_col_idx != UINT16_MAX ||
			a.kind == TdcAggKind::MIN_STRING ||
			a.kind == TdcAggKind::MAX_STRING ||
			a.kind == TdcAggKind::LIST_AGG ||
			a.kind == TdcAggKind::STDDEV_POP ||
			a.kind == TdcAggKind::VAR_SAMP ||
			a.kind == TdcAggKind::VAR_POP)
			allow_perfect_hash = false;
	}
	if (allow_perfect_hash)
		(void) pg_yaap::pipeline::compiler_layout::TryBuildPerfectHashSpec(group_cols, effective_cols, effective_schema, agg_state.perfect_hash_capacity);

	if (!agg_state.expr_program.exprs.empty())
	{
		pipeline::OpDescriptor proj_desc{};
		proj_desc.kind = pipeline::OpKind::PROJECTION;
		proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(agg_state.expr_program);
		lctx.builder->AppendMidOp(child.pipeline_id, proj_desc, false);
	}

	const yaap::core::RelOffset hash_layout_off = PackTupleDataLayout(lctx.builder->arena(), agg_state.hash_layout);
	if (hash_layout_off.empty())
		return false;
	for (const ColumnRef &ref : group_cols)
	{
		const ColumnSchema *col = nullptr;
		if (!LookupRawColumn(ref, effective_cols, effective_schema, col) || col == nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer agg rejected: missing group key column");
			return false;
		}
	}
	pipeline::OpDescriptor agg_desc{};
	agg_desc.kind = (agg_state.perfect_hash_capacity > 0)
		? pipeline::OpKind::PERFECT_HASH_AGGREGATE
		: pipeline::OpKind::HASH_AGGREGATE;
	pipeline::HashAggOpBody &agg_body = (agg_desc.kind == pipeline::OpKind::PERFECT_HASH_AGGREGATE)
		? agg_desc.body.perfect_hash_agg
		: agg_desc.body.hash_agg;
	agg_body.layout = hash_layout_off;
	agg_body.max_groups = std::max<uint32_t>(1024u, static_cast<uint32_t>(agg.estimated_cardinality));
	agg_body.perfect_hash_capacity = agg_state.perfect_hash_capacity;

	out.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, agg_desc);
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, agg.estimated_cardinality));
	if (!BuildOptimizerAggOutput(agg, &effective_outputs, effective_cols, effective_schema, agg_state, reg, out.cols, out.schema))
		return false;
	std::vector<ColumnRef> raw_output_cols;
	raw_output_cols.reserve(agg.outputs.size());
	for (const auto &output : agg.outputs)
		raw_output_cols.push_back(output.binding);
	if (!BuildOrderedOutputBindingsForRefs(out.cols, raw_output_cols, agg.outputs, out.outputs))
		return false;
	return true;
}

bool
CompileDelimScanNode(const PhysicalDelimScan &scan,
					 LoweringContext &lctx,
					 CompiledStream &out)
{
	if (lctx.builder == nullptr || scan.delim_outer_child == nullptr)
		return false;
	if (!scan.children.empty() || scan.correlated_columns.empty())
		return false;

	std::vector<ColumnRef> required_cols;
	required_cols.reserve(scan.correlated_columns.size());
	const auto *outer_bindings =
		(scan.delim_outer_bindings.size() == scan.correlated_columns.size())
			? &scan.delim_outer_bindings
			: &scan.correlated_columns;
	for (const auto &binding : *outer_bindings)
		AppendUniqueColumnRef(binding, required_cols);

	const DelimScopeEntry *matched_ctx = nullptr;
	CompiledStream producer_child;
	std::vector<ColumnRef> selected_cols;
	std::vector<ColumnSchema> selected_schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> selected_outputs;
	auto try_extract_correlated_outputs =
		[&](const std::vector<ColumnRef> *required_ptr) -> bool
	{
		auto *context = lctx.delim_head;
		while (context != nullptr && (context->outer != scan.delim_outer_child ||
									  context->producer_pipeline_id == kInvalidDraftPipeline))
			context = context->previous;
		if (context == nullptr)
			return lctx.Fail("DELIM_SCAN has no materialized outer input");
		CompiledStream candidate;
		candidate.cols = context->stream->cols;
		candidate.schema = context->stream->schema;
		candidate.outputs = context->stream->outputs;
		candidate.estimated_groups = context->stream->estimated_groups;
		if (candidate.cols.empty() || candidate.cols.size() != candidate.schema.size())
			return false;

		std::vector<ColumnRef> candidate_cols;
		std::vector<ColumnSchema> candidate_schema;
		std::vector<yaap::PhysicalOperator::OutputColumn> candidate_outputs;
		candidate_cols.reserve(outer_bindings->size());
		candidate_schema.reserve(outer_bindings->size());
		candidate_outputs.reserve(outer_bindings->size());
		for (size_t i = 0; i < outer_bindings->size(); ++i)
		{
			const yaap::ColumnBinding &binding = (*outer_bindings)[i];
			BoundColumnRefExpression bound_expr(binding, std::string{}, std::string{});
			ColumnRef selected_ref{};
			const ColumnSchema *selected_col = nullptr;
			if (!LookupNamedExprInputColumn(&bound_expr,
											&candidate.outputs,
											candidate.cols,
											candidate.schema,
											selected_ref,
											selected_col) ||
				selected_col == nullptr)
				return false;
			candidate_cols.push_back(selected_ref);
			candidate_schema.push_back(*selected_col);
			if (i < scan.outputs.size())
				candidate_outputs.push_back(scan.outputs[i]);
		}
		if (candidate_cols.empty())
			return false;
		matched_ctx = context;
		producer_child = std::move(candidate);
		selected_cols = std::move(candidate_cols);
		selected_schema = std::move(candidate_schema);
		selected_outputs = std::move(candidate_outputs);
		if (pg_yaap_trace_hooks)
		{
			elog(LOG,
				 "pg_yaap: delim producer selected via required=%d candidate_cols=%zu candidate_outputs=%zu",
				 required_ptr != nullptr ? 1 : 0,
				 producer_child.cols.size(),
				 producer_child.outputs.size());
			for (size_t i = 0; i < producer_child.cols.size(); ++i)
				elog(LOG,
					 "pg_yaap: delim producer col[%zu]=(%zu,%zu) phys=%d",
					 i,
					 producer_child.cols[i].table_index.index,
					 producer_child.cols[i].column_index.index,
					 static_cast<int>(producer_child.schema[i].storage_phys));
			for (size_t i = 0; i < producer_child.outputs.size(); ++i)
				elog(LOG,
					 "pg_yaap: delim producer output[%zu] binding=(%zu,%zu) name=%s.%s",
					 i,
					 producer_child.outputs[i].binding.table_index.index,
					 producer_child.outputs[i].binding.column_index.index,
					 producer_child.outputs[i].table_name.c_str(),
					 producer_child.outputs[i].column_name.c_str());
		}
		return true;
	};

	if (!try_extract_correlated_outputs(nullptr) &&
		!try_extract_correlated_outputs(&required_cols))
		return false;

	TupleDataLayoutSpec group_layout{};
	if (!BuildHashGroupLayout(selected_cols,
			producer_child.cols,
			producer_child.schema,
			{},
			{},
			{},
			group_layout))
		return false;

	const yaap::core::RelOffset layout_off = PackTupleDataLayout(lctx.builder->arena(), group_layout);
	if (layout_off.empty())
		return false;

	for (const ColumnRef &ref : selected_cols)
	{
		const ColumnSchema *selected_col = nullptr;
		if (!LookupRawColumn(ref, producer_child.cols, producer_child.schema, selected_col) || selected_col == nullptr)
			return false;
	}

	pipeline::OpDescriptor mat_src{};
	mat_src.kind = pipeline::OpKind::MATERIALIZE;
	mat_src.operator_id = lctx.builder->AllocOperatorId();
	mat_src.shared_channel_id = matched_ctx->channel_id;
	mat_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_src.body.materialize.layout = matched_ctx->layout_off;
	const uint32_t read_pid = lctx.builder->EmitSourcePrebuilt(mat_src);
	lctx.builder->AddDependency(read_pid, matched_ctx->producer_pipeline_id);

	pipeline::OpDescriptor agg_sink{};
	agg_sink.kind = pipeline::OpKind::HASH_AGGREGATE;
	agg_sink.body.hash_agg.layout = layout_off;
	agg_sink.body.hash_agg.max_groups = std::max<uint32_t>(static_cast<uint32_t>(producer_child.estimated_groups), 1024u);
	agg_sink.body.hash_agg.perfect_hash_capacity = 0;
	const pipeline::OperatorId agg_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId agg_ch_id = lctx.builder->AllocChannel(agg_op_id);
	agg_sink.operator_id = agg_op_id;
	agg_sink.shared_channel_id = agg_ch_id;
	agg_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
	lctx.builder->SetSinkPrebuilt(read_pid, agg_sink);

	pipeline::OpDescriptor delim_src{};
	delim_src.kind = pipeline::OpKind::DELIM_SCAN;
	delim_src.operator_id = lctx.builder->AllocOperatorId();
	delim_src.shared_channel_id = agg_ch_id;
	delim_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
	out.pipeline_id = lctx.builder->EmitSourcePrebuilt(delim_src);
	lctx.builder->AddDependency(out.pipeline_id, read_pid);
	out.cols.clear();
	for (size_t i = 0; i < selected_schema.size(); ++i)
	{
		out.cols.push_back(ColumnRef{
			scan.table_index,
			yaap::ProjectionIndex{i}});
	}
	out.schema = std::move(selected_schema);
	out.outputs = std::move(selected_outputs);
	if (pg_yaap_trace_hooks)
	{
		elog(LOG,
			 "pg_yaap: delim scan table_index=%zu corr=%zu producer_cols=%zu out_cols=%zu out_outputs=%zu",
			 scan.table_index.index,
			 scan.correlated_columns.size(),
			 producer_child.cols.size(),
			 out.cols.size(),
			 out.outputs.size());
		for (size_t i = 0; i < out.cols.size(); ++i)
			elog(LOG,
				 "pg_yaap: delim scan out_col[%zu]=(%zu,%zu)",
				 i,
				 out.cols[i].table_index.index,
				 out.cols[i].column_index.index);
		for (size_t i = 0; i < out.outputs.size(); ++i)
			elog(LOG,
				 "pg_yaap: delim scan out_output[%zu] binding=(%zu,%zu) name=%s.%s",
				 i,
				 out.outputs[i].binding.table_index.index,
				 out.outputs[i].binding.column_index.index,
				 out.outputs[i].table_name.c_str(),
				 out.outputs[i].column_name.c_str());
	}
	out.estimated_groups = 0;
	return true;
}

bool
CompileMaterializedCteNode(const PhysicalMaterializedCTE &cte,
						   LoweringContext &lctx,
						   CompiledStream &out)
{
	if (cte.children.size() != 2 || cte.children[0] == nullptr || cte.children[1] == nullptr ||
		lctx.builder == nullptr || cte.output_bindings.empty())
		return false;

	if (lctx.external_ctes != nullptr &&
		lctx.external_ctes->count(cte.table_index.index) != 0)
	{
		return CompileOptimizerNode(*cte.children[1], lctx, out) &&
			   out.valid();
	}

	CompiledStream producer_out;
	if (!CompileOptimizerNode(*cte.children[0], lctx, producer_out) ||
		!producer_out.valid())
		return false;

	std::vector<ColumnRef> materialize_cols;
	std::vector<ColumnSchema> cte_output_schema;
	materialize_cols.reserve(cte.output_bindings.size());
	cte_output_schema.reserve(cte.output_bindings.size());

	for (const auto &binding : cte.output_bindings)
	{
		BoundColumnRefExpression bound_expr(binding, std::string{}, std::string{});
		ColumnRef src_ref{};
		const ColumnSchema *src_col = nullptr;
		if (!LookupNamedExprInputColumn(&bound_expr,
										&producer_out.outputs,
										producer_out.cols,
										producer_out.schema,
										src_ref,
										src_col) ||
			src_col == nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: MATERIALIZED_CTE failed to resolve output binding (%zu,%zu)",
					 binding.table_index.index, binding.column_index.index);
			return false;
		}
		cte_output_schema.push_back(*src_col);
		AppendUniqueColumnRef(src_ref, materialize_cols);
	}

	TupleDataLayoutSpec layout{};
	if (!BuildHashGroupLayout(materialize_cols,
							  producer_out.cols,
							  producer_out.schema,
							  {}, {}, {},
							  layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&layout);
	const yaap::core::RelOffset layout_off = PackTupleDataLayout(lctx.builder->arena(), layout);
	if (layout_off.empty())
		return false;

	const pipeline::OperatorId mat_sink_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId cte_ch_id = lctx.builder->AllocChannel(
		mat_sink_op_id, pipeline::SharedPayloadKind::MATERIALIZE);
	pipeline::OpDescriptor mat_sink{};
	mat_sink.kind = pipeline::OpKind::MATERIALIZE;
	mat_sink.operator_id = mat_sink_op_id;
	mat_sink.shared_channel_id = cte_ch_id;
	mat_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_sink.body.materialize.layout = layout_off;
	lctx.builder->SetSinkPrebuilt(producer_out.pipeline_id, mat_sink);

	ScopedCteScope cte_ctx(
		lctx,
		cte.table_index.index,
		std::move(cte_output_schema),
		producer_out.estimated_groups,
		producer_out.pipeline_id,
		layout_off,
		cte_ch_id);

	if (!CompileOptimizerNode(*cte.children[1], lctx, out) || !out.valid())
		return false;

	return true;
}

bool
CompileCteScanNode(const PhysicalCTEScan &scan,
				   LoweringContext &lctx,
				   CompiledStream &out)
{
	if (lctx.builder == nullptr)
		return false;

	auto *context = lctx.cte_head;
	while (context != nullptr && context->cte_index != scan.cte_index.index)
		context = context->previous;
	if (context == nullptr || context->producer_pipeline_id == kInvalidDraftPipeline)
	{
		if (lctx.external_ctes != nullptr)
		{
			auto it = lctx.external_ctes->find(scan.cte_index.index);
			if (it != lctx.external_ctes->end())
			{
				const auto &ext = it->second;
				if (ext.output_schema.size() != scan.outputs.size())
				{
					if (pg_yaap_trace_hooks)
						elog(LOG, "pg_yaap: CTE_SCAN '%s' external schema size mismatch (%zu vs %zu)",
							 scan.cte_name.c_str(), ext.output_schema.size(), scan.outputs.size());
					return false;
				}
				const yaap::core::RelOffset ext_layout_off = PackTupleDataLayout(lctx.builder->arena(), ext.layout);
				if (ext_layout_off.empty())
					return false;
				const pipeline::OperatorId op_id = lctx.builder->AllocOperatorId();
				const pipeline::SharedChannelId ch_id = lctx.builder->AllocChannel(
					op_id,
					pipeline::SharedPayloadKind::EXTERNAL_MATERIALIZE,
					ext.external_key);
				pipeline::OpDescriptor mat_src{};
				mat_src.kind = pipeline::OpKind::MATERIALIZE;
				mat_src.operator_id = op_id;
				mat_src.shared_channel_id = ch_id;
				mat_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
				mat_src.body.materialize.layout = ext_layout_off;
				out.pipeline_id = lctx.builder->EmitSourcePrebuilt(mat_src);
				out.cols.clear();
				out.cols.reserve(scan.outputs.size());
				for (const auto &output : scan.outputs)
					out.cols.push_back(output.binding);
				out.schema = ext.output_schema;
				out.outputs = scan.outputs;
				out.estimated_groups = ext.estimated_groups;
				return true;
			}
		}
		return lctx.Fail("CTE_SCAN '" + scan.cte_name + "' has no materialized producer");
	}

	if (context->output_schema.size() != scan.outputs.size())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: CTE_SCAN '%s' schema size mismatch (%zu vs %zu)",
				 scan.cte_name.c_str(), context->output_schema.size(), scan.outputs.size());
		return false;
	}

	pipeline::OpDescriptor mat_src{};
	mat_src.kind = pipeline::OpKind::MATERIALIZE;
	mat_src.operator_id = lctx.builder->AllocOperatorId();
	mat_src.shared_channel_id = context->channel_id;
	mat_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
	mat_src.body.materialize.layout = context->layout_off;
	out.pipeline_id = lctx.builder->EmitSourcePrebuilt(mat_src);
	lctx.builder->AddDependency(out.pipeline_id, context->producer_pipeline_id);

	out.cols.clear();
	out.cols.reserve(scan.outputs.size());
	for (const auto &output : scan.outputs)
		out.cols.push_back(output.binding);
	out.schema = context->output_schema;
	out.outputs = scan.outputs;
	out.estimated_groups = context->estimated_groups;
	return true;
}

bool
CompileDistinctNode(const PhysicalDistinct &distinct,
					LoweringContext &lctx,
					CompiledStream &out)
{
	if (distinct.children.size() != 1 || distinct.children[0] == nullptr ||
		lctx.builder == nullptr)
		return false;

	CompiledStream child;
	if (!CompileOptimizerNode(*distinct.children[0], lctx, child) ||
		!child.valid())
		return false;

	std::vector<ColumnRef> group_cols;
	std::vector<ColumnSchema> group_schemas;
	std::vector<yaap::PhysicalOperator::OutputColumn> group_outputs;

	auto append_group_ref = [&](const ColumnRef &ref, const ColumnSchema &col_schema,
								const yaap::PhysicalOperator::OutputColumn *out_col) {
		for (const auto &existing : group_cols)
		{
			if (existing == ref)
				return;
		}
		group_cols.push_back(ref);
		group_schemas.push_back(col_schema);
		if (out_col != nullptr)
			group_outputs.push_back(*out_col);
	};

	if (distinct.expressions.empty())
	{
		for (size_t i = 0; i < child.cols.size() && i < child.schema.size(); ++i)
		{
			const yaap::PhysicalOperator::OutputColumn *oc =
				i < child.outputs.size() ? &child.outputs[i] : nullptr;
			append_group_ref(child.cols[i], child.schema[i], oc);
		}
	}
	else
	{
		struct ResolvedDistinctExpr {
			ColumnRef ref{};
			const ColumnSchema *col = nullptr;
			const yaap::PhysicalOperator::OutputColumn *output = nullptr;
		};
		std::vector<ResolvedDistinctExpr> resolved_exprs;
		resolved_exprs.reserve(distinct.expressions.size());
		for (Expression *expr : distinct.expressions)
		{
			const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr);
			ColumnRef ref{};
			const ColumnSchema *col = nullptr;
			if (col_expr == nullptr ||
				!LookupNamedExprInputColumn(col_expr, &child.outputs, child.cols, child.schema, ref, col) ||
				col == nullptr)
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer distinct rejected: group expr not found in child");
				return false;
			}
			const yaap::PhysicalOperator::OutputColumn *matched_output = nullptr;
			for (const auto &oc : distinct.outputs)
			{
				if (oc.binding == ref)
				{
					matched_output = &oc;
					break;
				}
			}
			if (matched_output == nullptr)
			{
				for (const auto &oc : child.outputs)
				{
					if (oc.binding == ref)
					{
						matched_output = &oc;
						break;
					}
				}
			}
			resolved_exprs.push_back(ResolvedDistinctExpr{ref, col, matched_output});
		}
		for (const auto &oc : distinct.outputs)
		{
			bool matched = false;
			for (size_t i = 0; i < child.outputs.size() && i < child.cols.size() && i < child.schema.size(); ++i)
			{
				if (child.outputs[i].binding == oc.binding)
				{
					append_group_ref(child.cols[i], child.schema[i], &oc);
					matched = true;
					break;
				}
			}
			if (!matched)
			{
				const ColumnRef ref = oc.binding;
				const ColumnSchema *col = nullptr;
				if (LookupRawColumn(ref, child.cols, child.schema, col) && col != nullptr)
					append_group_ref(ref, *col, &oc);
			}
		}
		for (const auto &resolved : resolved_exprs)
			append_group_ref(resolved.ref, *resolved.col, resolved.output);
	}

	if (group_cols.empty())
		return false;

	TupleDataLayoutSpec hash_layout{};
	if (!BuildHashGroupLayout(group_cols,
							  child.cols,
							  child.schema,
							  {}, {}, {},
							  hash_layout))
		return false;

	const yaap::core::RelOffset hash_layout_off = PackTupleDataLayout(lctx.builder->arena(), hash_layout);
	if (hash_layout_off.empty())
		return false;

	pipeline::OpDescriptor agg_desc{};
	agg_desc.kind = pipeline::OpKind::HASH_AGGREGATE;
	agg_desc.body.hash_agg.layout = hash_layout_off;
	agg_desc.body.hash_agg.max_groups = std::max<uint32_t>(1024u, static_cast<uint32_t>(distinct.estimated_cardinality));
	agg_desc.body.hash_agg.perfect_hash_capacity = 0;

	out.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, agg_desc);
	out.cols = group_cols;
	out.schema = group_schemas;
	for (size_t i = 0; i < out.schema.size(); ++i)
		out.schema[i].chunk_slot = static_cast<uint16_t>(i);
	if (group_outputs.size() == out.cols.size())
		out.outputs = std::move(group_outputs);
	else
		out.outputs = distinct.outputs;
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, distinct.estimated_cardinality));
	return true;
}

static void
CollectUnionAllBranches(const PhysicalOperator *op, std::vector<const PhysicalOperator *> &branches)
{
	if (op == nullptr)
		return;
	if (op->type == PhysicalOperatorType::SET_OPERATION)
	{
		const auto &setop = static_cast<const PhysicalSetOperation &>(*op);
		if (setop.setop_type == yaap::SetOperationType::UNION && setop.all && setop.children.size() == 2)
		{
			CollectUnionAllBranches(setop.children[0].get(), branches);
			CollectUnionAllBranches(setop.children[1].get(), branches);
			return;
		}
	}
	branches.push_back(op);
}

bool
CompileSetOperationNode(const PhysicalSetOperation &setop,
						LoweringContext &lctx,
						CompiledStream &out)
{
	if (setop.setop_type != yaap::SetOperationType::UNION || !setop.all ||
		setop.children.size() != 2 || setop.outputs.empty() ||
		lctx.builder == nullptr)
		return false;

	std::vector<const PhysicalOperator *> branch_nodes;
	CollectUnionAllBranches(&setop, branch_nodes);
	if (branch_nodes.size() < 2)
		return false;

	std::vector<CompiledStream> branch_outs;
	branch_outs.resize(branch_nodes.size());
	const size_t ncols = setop.outputs.size();
	for (size_t b = 0; b < branch_nodes.size(); ++b)
	{
		if (!CompileOptimizerNode(*branch_nodes[b], lctx, branch_outs[b]) ||
			!branch_outs[b].valid() ||
			branch_outs[b].schema.size() != ncols ||
			branch_outs[b].cols.size() != ncols)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer union rejected: branch %zu translation/width mismatch (got %zu expected %zu)",
					 b, branch_outs[b].schema.size(), ncols);
			return false;
		}
	}

	auto schema_numeric_scale = [](const ColumnSchema &s) -> int8_t {
		if (!pg_yaap::pipeline::ColumnSchemaIsDecimal(s))
			return 0;
		if (s.logical_type.IsValid() && s.logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
			return s.logical_type.scale;
		return static_cast<int8_t>(yaap::postgres::PgGetNumericScaleFromTypmod(s.typmod));
	};

	const auto &reg = lctx.type_registry;
	std::vector<ColumnSchema> target_schema(ncols);
	for (size_t c = 0; c < ncols; ++c)
	{
		const yaap::core::LogicalType &out_lt = setop.outputs[c].logical_type;
		if (!out_lt.IsValid() ||
			!MapProjectedExprSchema(out_lt, reg, static_cast<uint16_t>(c), target_schema[c]))
			return false;
	}

	std::vector<ColumnRef> target_cols;
	target_cols.reserve(ncols);
	for (size_t c = 0; c < ncols; ++c)
		target_cols.push_back(setop.outputs[c].binding);

	auto column_needs_cast = [&](const ColumnSchema &src, const ColumnSchema &dst) -> bool {
		const int8_t src_scale = schema_numeric_scale(src);
		const int8_t dst_scale = schema_numeric_scale(dst);
		const bool src_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(src);
		const bool dst_is_dec = pg_yaap::pipeline::ColumnSchemaIsDecimal(dst);
		const bool src_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(src);
		const bool dst_is_char1 = pg_yaap::pipeline::ColumnSchemaIsSingleByteChar(dst);
		return !(src.storage_phys == dst.storage_phys &&
		         src_is_dec == dst_is_dec &&
		         src_is_char1 == dst_is_char1 &&
		         src_scale == dst_scale);
	};

	/* DuckDB-style direct UNION ALL fusion: normalize every branch's output
	 * columns into canonical chunk slots 0..ncols-1 and merge all branches into
	 * one MetaPipeline so downstream operators/sinks consume them directly with
	 * zero intermediate MATERIALIZE breaker. Fall back to MATERIALIZE only if a
	 * wide branch lacks enough staging slots in DataChunk. */
	bool can_direct_fuse = (ncols <= kDataChunkMaxSlots);
	for (size_t b = 0; b < branch_outs.size() && can_direct_fuse; ++b)
	{
		const auto &bo = branch_outs[b];
		size_t needed_temp_slots = 0;
		for (size_t c = 0; c < ncols; ++c)
		{
			const ColumnSchema &src = bo.schema[c];
			const ColumnSchema &dst = target_schema[c];
			if (column_needs_cast(src, dst) || src.chunk_slot != static_cast<uint16_t>(c))
				++needed_temp_slots;
		}
		const size_t temp_base = std::max<size_t>(NextFreeSlot(bo.schema), ncols);
		if (temp_base + needed_temp_slots > kDataChunkMaxSlots)
			can_direct_fuse = false;
	}

	if (can_direct_fuse)
	{
		for (size_t b = 0; b < branch_outs.size(); ++b)
		{
			auto &bo = branch_outs[b];
			yaap::core::ExprProgram norm_prog;
			std::vector<uint16_t> stage_slots(ncols, UINT16_MAX);
			uint16_t temp_slot = static_cast<uint16_t>(
				std::max<size_t>(NextFreeSlot(bo.schema), ncols));

			auto emit_copy_slot = [&](uint16_t from_slot,
			                          const yaap::core::LogicalType &from_lt,
			                          uint16_t to_slot,
			                          const yaap::core::LogicalType &to_lt,
			                          int8_t to_scale) {
				const uint16_t first_step = static_cast<uint16_t>(norm_prog.steps.size());
				yaap::core::SerializedExprStep step{};
				step.kind = yaap::core::StepKind::COPY_SLOT;
				step.out = yaap::core::MakeStepOperand(to_slot, to_lt);
				std::vector<yaap::core::StepOperand> args{
					yaap::core::MakeStepOperand(from_slot, from_lt)};
				norm_prog.AppendStep(step, &args);
				norm_prog.exprs.push_back(yaap::core::BoundExprDesc{
					first_step, 1, to_slot, to_scale, 0});
			};

			/* Pass 1: stage any cast or relocated column into non-overlapping temp slots. */
			for (size_t c = 0; c < ncols; ++c)
			{
				const ColumnSchema &src = bo.schema[c];
				const ColumnSchema &dst = target_schema[c];
				const bool needs_cast = column_needs_cast(src, dst);
				const bool needs_move = (src.chunk_slot != static_cast<uint16_t>(c));
				if (!needs_cast && !needs_move)
					continue;

				const uint16_t stg = temp_slot++;
				stage_slots[c] = stg;
				if (needs_cast)
				{
					if (!AppendColumnCastStep(src, dst, stg, norm_prog))
					{
						if (pg_yaap_trace_hooks)
							elog(LOG, "pg_yaap: optimizer union rejected: unsupported column cast phys %d -> %d on col %zu",
								 static_cast<int>(src.storage_phys), static_cast<int>(dst.storage_phys), c);
						return false;
					}
				}
				else
				{
					emit_copy_slot(src.chunk_slot, SchemaLogicalType(src),
					               stg, SchemaLogicalType(dst),
					               schema_numeric_scale(dst));
				}
			}

			/* Pass 2: move staged columns into canonical slots 0..ncols-1. */
			for (size_t c = 0; c < ncols; ++c)
			{
				if (stage_slots[c] == UINT16_MAX)
					continue;
				const ColumnSchema &dst = target_schema[c];
				const yaap::core::LogicalType dst_lt = SchemaLogicalType(dst);
				emit_copy_slot(stage_slots[c], dst_lt,
				               static_cast<uint16_t>(c), dst_lt,
				               schema_numeric_scale(dst));
			}

			if (!norm_prog.exprs.empty())
			{
				pipeline::OpDescriptor proj_desc{};
				proj_desc.kind = pipeline::OpKind::PROJECTION;
				proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(norm_prog);
				lctx.builder->AppendMidOp(bo.pipeline_id, proj_desc, false);
			}
		}

		std::vector<uint32_t> union_branch_pids;
		union_branch_pids.reserve(branch_outs.size());
		for (const auto &bo : branch_outs)
			union_branch_pids.push_back(bo.pipeline_id);
		lctx.builder->MergeMetaPipelinesIntoFirst(union_branch_pids);

		out.pipeline_id = union_branch_pids.front();
		out.cols = std::move(target_cols);
		out.schema = std::move(target_schema);
		out.outputs = setop.outputs;
		out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, setop.estimated_cardinality));
		return true;
	}

	/* Wide-table fallback when staging slots would exceed kDataChunkMaxSlots. */
	TupleDataLayoutSpec output_layout{};
	if (!BuildHashGroupLayout(target_cols, target_cols, target_schema, {}, {}, {}, output_layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&output_layout);
	const yaap::core::RelOffset output_layout_off = PackTupleDataLayout(lctx.builder->arena(), output_layout);
	if (output_layout_off.empty())
		return false;

	const pipeline::OperatorId union_src_op_id = lctx.builder->AllocOperatorId();
	const pipeline::SharedChannelId union_ch_id = lctx.builder->AllocChannel(
		union_src_op_id, pipeline::SharedPayloadKind::MATERIALIZE);
	pipeline::OpDescriptor union_src{};
	union_src.kind = pipeline::OpKind::MATERIALIZE;
	union_src.operator_id = union_src_op_id;
	union_src.shared_channel_id = union_ch_id;
	union_src.secondary_channel_id = pipeline::kInvalidRuntimeId;
	union_src.body.materialize.layout = output_layout_off;
	const uint32_t consumer_pid = lctx.builder->EmitSourcePrebuilt(union_src);

	for (size_t b = 0; b < branch_outs.size(); ++b)
	{
		auto &bo = branch_outs[b];
		yaap::core::ExprProgram cast_prog;
		std::vector<ColumnSchema> effective_schema = bo.schema;
		uint16_t next_slot = NextFreeSlot(bo.schema);

		for (size_t c = 0; c < ncols; ++c)
		{
			const ColumnSchema &src = bo.schema[c];
			const ColumnSchema &dst = target_schema[c];
			if (!column_needs_cast(src, dst))
			{
				effective_schema[c].typmod = dst.typmod;
				effective_schema[c].codec.pg_typmod = dst.typmod;
				effective_schema[c].logical_type.precision = dst.logical_type.precision;
				continue;
			}

			if (next_slot >= kDataChunkMaxSlots)
				return false;
			const uint16_t dst_slot = next_slot++;
			if (!AppendColumnCastStep(src, dst, dst_slot, cast_prog))
			{
				if (pg_yaap_trace_hooks)
					elog(LOG, "pg_yaap: optimizer union rejected: unsupported column cast phys %d -> %d on col %zu",
						 static_cast<int>(src.storage_phys), static_cast<int>(dst.storage_phys), c);
				return false;
			}

			effective_schema[c] = dst;
			effective_schema[c].chunk_slot = dst_slot;
		}

		if (!cast_prog.exprs.empty())
		{
			pipeline::OpDescriptor proj_desc{};
			proj_desc.kind = pipeline::OpKind::PROJECTION;
			proj_desc.body.project.program = lctx.builder->arena().PackExprProgram(cast_prog);
			lctx.builder->AppendMidOp(bo.pipeline_id, proj_desc, false);
		}

		TupleDataLayoutSpec branch_layout{};
		if (!BuildHashGroupLayout(bo.cols, bo.cols, effective_schema, {}, {}, {}, branch_layout))
			return false;
		pipeline::TupleDataLayoutEnableValidity(&branch_layout);
		const yaap::core::RelOffset branch_layout_off = PackTupleDataLayout(lctx.builder->arena(), branch_layout);
		if (branch_layout_off.empty())
			return false;

		pipeline::OpDescriptor branch_sink{};
		branch_sink.kind = pipeline::OpKind::MATERIALIZE;
		branch_sink.operator_id = lctx.builder->AllocOperatorId();
		branch_sink.shared_channel_id = union_ch_id;
		branch_sink.secondary_channel_id = pipeline::kInvalidRuntimeId;
		branch_sink.body.materialize.layout = branch_layout_off;
		lctx.builder->SetSinkPrebuilt(bo.pipeline_id, branch_sink);
	}

	std::vector<uint32_t> union_branch_pids;
	union_branch_pids.reserve(branch_outs.size());
	for (const auto &bo : branch_outs)
		union_branch_pids.push_back(bo.pipeline_id);
	lctx.builder->MergeMetaPipelinesIntoFirst(union_branch_pids);
	lctx.builder->AddDependency(consumer_pid, union_branch_pids.front());

	out.pipeline_id = consumer_pid;
	out.cols = std::move(target_cols);
	out.schema = std::move(target_schema);
	out.outputs = setop.outputs;
	out.estimated_groups = static_cast<uint32_t>(std::max<size_t>(1, setop.estimated_cardinality));
	return true;
}

static bool
MapWindowFuncKind(const std::string &name, pg_yaap::pipeline::WindowFuncKind &out_kind)
{
	if (name == "row_number") { out_kind = pg_yaap::pipeline::WindowFuncKind::ROW_NUMBER; return true; }
	if (name == "rank") { out_kind = pg_yaap::pipeline::WindowFuncKind::RANK; return true; }
	if (name == "dense_rank") { out_kind = pg_yaap::pipeline::WindowFuncKind::DENSE_RANK; return true; }
	if (name == "lag") { out_kind = pg_yaap::pipeline::WindowFuncKind::LAG; return true; }
	if (name == "lead") { out_kind = pg_yaap::pipeline::WindowFuncKind::LEAD; return true; }
	if (name == "sum") { out_kind = pg_yaap::pipeline::WindowFuncKind::SUM; return true; }
	if (name == "count") { out_kind = pg_yaap::pipeline::WindowFuncKind::COUNT; return true; }
	if (name == "avg") { out_kind = pg_yaap::pipeline::WindowFuncKind::AVG; return true; }
	if (name == "min") { out_kind = pg_yaap::pipeline::WindowFuncKind::MIN; return true; }
	if (name == "max") { out_kind = pg_yaap::pipeline::WindowFuncKind::MAX; return true; }
	if (name == "first_value") { out_kind = pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE; return true; }
	if (name == "last_value") { out_kind = pg_yaap::pipeline::WindowFuncKind::LAST_VALUE; return true; }
	if (name == "nth_value") { out_kind = pg_yaap::pipeline::WindowFuncKind::NTH_VALUE; return true; }
	if (name == "ntile") { out_kind = pg_yaap::pipeline::WindowFuncKind::NTILE; return true; }
	if (name == "percent_rank") { out_kind = pg_yaap::pipeline::WindowFuncKind::PERCENT_RANK; return true; }
	if (name == "cume_dist") { out_kind = pg_yaap::pipeline::WindowFuncKind::CUME_DIST; return true; }
	return false;
}

static bool
ExtractWindowIntConstant(const Expression *expr, int64_t &out_val)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const BoundConstantExpression *>(expr);
		if (c->IsNull())
			return false;
		if (c->val.HasInt64())
		{
			out_val = c->val.GetInt64();
			return true;
		}
		char *endptr = nullptr;
		long long v = std::strtoll(c->Text().c_str(), &endptr, 10);
		if (endptr == c->Text().c_str() || *endptr != '\0')
			return false;
		out_val = static_cast<int64_t>(v);
		return true;
	}
	if (expr->type == ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const BoundCastExpression *>(expr);
		if (cast->child != nullptr && cast->return_type.IsIntegral())
			return ExtractWindowIntConstant(cast->child.get(), out_val);
	}
	if (expr->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
		if (fn->children.size() == 1 &&
			(fn->function_name == "int4" || fn->function_name == "int8" || fn->function_name == "int2" ||
			 (fn->function_name == "cast" && fn->return_type.IsIntegral())))
			return ExtractWindowIntConstant(fn->children[0].get(), out_val);
	}
	return false;
}

bool
CompileWindowNode(const PhysicalWindow &window,
				  LoweringContext &lctx,
				  CompiledStream &out)
{
	if (window.children.size() != 1 || window.children[0] == nullptr ||
		lctx.builder == nullptr)
		return false;

	const size_t n_wfuncs = !window.window_exprs.empty()
		? window.window_exprs.size()
		: window.function_names.size();
	if (n_wfuncs == 0)
		return false;

	CompiledStream child;
	if (!CompileOptimizerNode(*window.children[0], lctx, child) || !child.valid())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer window rejected: child translation failed");
		return false;
	}

	std::vector<ColumnRef> effective_cols = child.cols;
	std::vector<ColumnSchema> effective_schema = child.schema;
	std::vector<yaap::PhysicalOperator::OutputColumn> effective_outputs = child.outputs;
	yaap::core::ExprProgram project_prog;
	std::vector<MaterializedOptExpr> materialized_exprs;
	uint16_t next_slot = NextFreeSlot(child.schema);
	const auto &reg = lctx.type_registry;

	for (const auto &pp : window.pre_projections)
	{
		ExprCompileResult comp_res{};
		if (!CompileOptimizerExpr(pp.expr,
								  project_prog,
								  next_slot,
								  &child.outputs,
								  child.cols,
								  child.schema,
								  &materialized_exprs,
								  comp_res,
								  false,
								  lctx.runtime_resolver,
								  lctx.runtime_param_binder))
			return false;
		if (pp.expr != nullptr && pp.expr->type != ExpressionType::BOUND_COLUMN_REF)
		{
			materialized_exprs.push_back(MaterializedOptExpr{
				pp.expr, comp_res.type, comp_res.phys, comp_res.numeric_scale, comp_res.slot});
		}
		ColumnSchema mapped{};
		if (!MapProjectedExprSchema(comp_res.type, reg, comp_res.slot, mapped))
			return false;
		effective_cols.push_back(pp.binding);
		effective_schema.push_back(mapped);
		effective_outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			pp.binding, "win_pre", "in", comp_res.type});
	}

	auto ensure_expr_in_layout = [&](Expression *expr, uint16_t &out_layout_idx) -> bool
	{
		const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(expr);
		if (col_expr == nullptr)
			return false;
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if ((LookupNamedExprInputColumn(col_expr, &effective_outputs, effective_cols, effective_schema, ref, col) && col != nullptr) ||
			(LookupBindingColumn(col_expr->binding, effective_cols, effective_schema, ref, col) && col != nullptr))
		{
			for (size_t i = 0; i < effective_cols.size(); ++i)
			{
				if (effective_cols[i] == ref)
				{
					out_layout_idx = static_cast<uint16_t>(i);
					return true;
				}
			}
		}
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: optimizer window rejected: missing column binding (%zu,%zu)",
				 col_expr->binding.table_index.index, col_expr->binding.column_index.index);
		return false;
	};

	std::vector<uint16_t> part_key_indices;
	part_key_indices.reserve(window.partitions.size());
	for (Expression *p : window.partitions)
	{
		uint16_t idx = 0;
		if (!ensure_expr_in_layout(p, idx))
			return false;
		part_key_indices.push_back(idx);
	}

	std::vector<SortKeyDesc> order_key_descs;
	order_key_descs.reserve(window.orders.size());
	for (size_t i = 0; i < window.orders.size(); ++i)
	{
		uint16_t idx = 0;
		if (!ensure_expr_in_layout(window.orders[i], idx))
			return false;
		SortKeyDesc sk{};
		sk.collation_oid = NormalizeSortCollationOid(
			window.orders[i] ? window.orders[i]->return_type : yaap::core::LogicalType::Invalid(),
			idx < effective_schema.size() ? effective_schema[idx].logical_type : yaap::core::LogicalType::Invalid());
		sk.col_idx = idx;
		sk.asc = i < window.order_ascending.size() ? window.order_ascending[i] : true;
		sk.nulls_first = i < window.order_nulls_first.size() ? window.order_nulls_first[i] : !sk.asc;
		order_key_descs.push_back(sk);
	}

	std::vector<pg_yaap::pipeline::WindowFuncDesc> wf_descs;
	std::vector<ColumnSchema> wf_out_schemas;
	wf_descs.reserve(n_wfuncs);
	wf_out_schemas.reserve(n_wfuncs);

	for (size_t w = 0; w < n_wfuncs; ++w)
	{
		const std::string &fname = w < window.window_exprs.size()
			? window.window_exprs[w].function_name
			: window.function_names[w];
		pg_yaap::pipeline::WindowFuncKind kind{};
		if (!MapWindowFuncKind(fname, kind))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG, "pg_yaap: optimizer window rejected: unsupported function %s", fname.c_str());
			return false;
		}
		pg_yaap::pipeline::WindowFuncDesc desc{};
		desc.kind = kind;
		desc.frame_exclude = pg_yaap::pipeline::WindowFrameExcludeDesc::NO_OTHERS;
		desc.arg_col_idx = UINT16_MAX;
		desc.default_col_idx = UINT16_MAX;
		desc.arg2_col_idx = UINT16_MAX;
		desc.filter_col_idx = UINT16_MAX;
		desc.lag_offset = 1;
		if (!order_key_descs.empty() && order_key_descs[0].col_idx < effective_schema.size())
		{
			const ColumnSchema &ok_cs = effective_schema[order_key_descs[0].col_idx];
			Oid resolved_oid = yaap::postgres::PgEdgeCodec::PgTypeOidForLogicalType(ok_cs.logical_type);
			if (!OidIsValid(resolved_oid))
				resolved_oid = ok_cs.type_oid;
			desc.order_key_type_oid = resolved_oid;
			desc.order_key_is_decimal = pg_yaap::pipeline::ColumnSchemaIsDecimal(ok_cs) ? 1 : 0;
			if (desc.order_key_is_decimal != 0)
				(void) ColumnNumericScale(ok_cs, desc.order_key_scale);
		}
		if (w < window.window_exprs.size())
		{
			const auto &we = window.window_exprs[w];
			desc.frame_mode = static_cast<pg_yaap::pipeline::WindowFrameModeDesc>(we.frame_mode);
			desc.frame_start = static_cast<pg_yaap::pipeline::WindowFrameBoundDesc>(we.frame_start);
			desc.frame_end = static_cast<pg_yaap::pipeline::WindowFrameBoundDesc>(we.frame_end);
			desc.frame_exclude = static_cast<pg_yaap::pipeline::WindowFrameExcludeDesc>(we.frame_exclude);
			desc.start_offset = we.start_offset;
			desc.end_offset = we.end_offset;
			desc.start_range_offset = we.start_range_offset;
			desc.end_range_offset = we.end_range_offset;

			if (kind == pg_yaap::pipeline::WindowFuncKind::LAG ||
				kind == pg_yaap::pipeline::WindowFuncKind::LEAD)
			{
				if (we.args.empty() || !ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
					return false;
				if (we.args.size() >= 2)
				{
					int64_t off = 1;
					if (!ExtractWindowIntConstant(we.args[1], off) || off < 0)
						return false;
					desc.lag_offset = off;
				}
				if (we.args.size() >= 3)
				{
					if (!ensure_expr_in_layout(we.args[2], desc.default_col_idx))
						return false;
				}
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::NTH_VALUE)
			{
				if (we.args.size() < 2 ||
					!ensure_expr_in_layout(we.args[0], desc.arg_col_idx) ||
					!ensure_expr_in_layout(we.args[1], desc.arg2_col_idx))
					return false;
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE ||
					 kind == pg_yaap::pipeline::WindowFuncKind::LAST_VALUE ||
					 kind == pg_yaap::pipeline::WindowFuncKind::NTILE)
			{
				if (we.args.empty() || !ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
					return false;
			}
			else if (kind == pg_yaap::pipeline::WindowFuncKind::SUM ||
					 kind == pg_yaap::pipeline::WindowFuncKind::COUNT ||
					 kind == pg_yaap::pipeline::WindowFuncKind::AVG ||
					 kind == pg_yaap::pipeline::WindowFuncKind::MIN ||
					 kind == pg_yaap::pipeline::WindowFuncKind::MAX)
			{
				if (!we.args.empty())
				{
					if (!ensure_expr_in_layout(we.args[0], desc.arg_col_idx))
						return false;
				}
				else if (kind != pg_yaap::pipeline::WindowFuncKind::COUNT)
				{
					return false;
				}
			}
			if (we.filter_expr != nullptr)
			{
				if (!ensure_expr_in_layout(we.filter_expr, desc.filter_col_idx))
					return false;
			}
		}
		else
		{
			desc.frame_mode = pg_yaap::pipeline::WindowFrameModeDesc::RANGE;
			desc.frame_start = pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_PRECEDING;
			desc.frame_end = window.orders.empty()
				? pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_FOLLOWING
				: pg_yaap::pipeline::WindowFrameBoundDesc::CURRENT_ROW;
		}

		if (next_slot >= kDataChunkMaxSlots)
			return false;
		const uint16_t out_slot = next_slot++;
		ColumnSchema out_cs{};

		if (kind == pg_yaap::pipeline::WindowFuncKind::ROW_NUMBER ||
			kind == pg_yaap::pipeline::WindowFuncKind::RANK ||
			kind == pg_yaap::pipeline::WindowFuncKind::DENSE_RANK ||
			kind == pg_yaap::pipeline::WindowFuncKind::COUNT)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Bigint(), reg, out_slot, 0, out_cs))
				return false;
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::NTILE)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Integer(), reg, out_slot, 0, out_cs))
				return false;
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::PERCENT_RANK ||
				 kind == pg_yaap::pipeline::WindowFuncKind::CUME_DIST)
		{
			if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Double(), reg, out_slot, 0, out_cs))
				return false;
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::AVG)
		{
			const ColumnSchema &arg_cs = effective_schema[desc.arg_col_idx];
			if (arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT32 ||
				arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT64)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Double(), reg, out_slot, 0, out_cs))
					return false;
			}
			else
			{
				int8_t in_scale = 0;
				const bool is_dec_in = pg_yaap::pipeline::ColumnSchemaIsDecimal(arg_cs);
				if (is_dec_in)
					(void) ColumnNumericScale(arg_cs, in_scale);
				int in_prec = is_dec_in ? static_cast<int>(arg_cs.logical_type.precision) : 0;
				if (is_dec_in && in_prec <= 0)
					in_prec = yaap::postgres::PgGetNumericPrecisionFromTypmod(arg_cs.typmod);
				const int32 out_scale = static_cast<int32>(
					yaap::core::ComputeAvgDecimalScale(in_prec, static_cast<int>(in_scale), is_dec_in));
				const uint8_t extra_scale = static_cast<uint8_t>(
					std::max<int32>(0, out_scale - static_cast<int32>(in_scale)));
				desc.avg_extra_scale = extra_scale;
				const yaap::core::LogicalType avg_lt =
					yaap::core::LogicalType::Decimal(38, static_cast<int8_t>(out_scale));
				if (!MapLogicalTypeToColumnSchema(avg_lt, reg, out_slot, 0, out_cs))
					return false;
				out_cs.typmod = MakeNumericTypmod(38, out_scale);
				out_cs.codec.pg_typmod = out_cs.typmod;
			}
		}
		else if (kind == pg_yaap::pipeline::WindowFuncKind::SUM)
		{
			const ColumnSchema &arg_cs = effective_schema[desc.arg_col_idx];
			if (arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT64)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Double(), reg, out_slot, 0, out_cs))
					return false;
			}
			else if (arg_cs.storage_phys == yaap::core::PhysicalType::FLOAT32)
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Real(), reg, out_slot, 0, out_cs))
					return false;
			}
			else if (pg_yaap::pipeline::ColumnSchemaIsDecimal(arg_cs))
			{
				int8_t in_scale = 0;
				(void) ColumnNumericScale(arg_cs, in_scale);
				const yaap::core::LogicalType sum_lt =
					yaap::core::LogicalType::Decimal(38, in_scale);
				if (!MapLogicalTypeToColumnSchema(sum_lt, reg, out_slot, 0, out_cs))
					return false;
				out_cs.typmod = MakeNumericTypmod(38, in_scale);
				out_cs.codec.pg_typmod = out_cs.typmod;
			}
			else if (arg_cs.storage_phys == yaap::core::PhysicalType::INT64)
			{
				const yaap::core::LogicalType sum_lt =
					yaap::core::LogicalType::Decimal(38, 0);
				if (!MapLogicalTypeToColumnSchema(sum_lt, reg, out_slot, 0, out_cs))
					return false;
				out_cs.typmod = MakeNumericTypmod(38, 0);
				out_cs.codec.pg_typmod = out_cs.typmod;
			}
			else
			{
				if (!MapLogicalTypeToColumnSchema(yaap::core::LogicalType::Bigint(), reg, out_slot, 0, out_cs))
					return false;
			}
		}
		else
		{
			/* LAG, LEAD, MIN, MAX inherit argument schema */
			out_cs = effective_schema[desc.arg_col_idx];
			out_cs.chunk_slot = out_slot;
			out_cs.src_attno = 0;
		}
		desc.out_chunk_slot = out_slot;
		desc.out_storage_phys = out_cs.storage_phys;
		desc.out_is_decimal = pg_yaap::pipeline::ColumnSchemaIsDecimal(out_cs) ? 1 : 0;
		if (kind == pg_yaap::pipeline::WindowFuncKind::MIN ||
			kind == pg_yaap::pipeline::WindowFuncKind::MAX)
		{
			/* MIN/MAX over strings order the partition rows with the argument's
			 * collation; comparing bytes answered with the wrong row wherever
			 * the database locale does not sort by bytes. */
			const yaap::core::LogicalType arg_lt =
				(w < window.window_exprs.size() && !window.window_exprs[w].args.empty() &&
				 window.window_exprs[w].args[0] != nullptr)
					? window.window_exprs[w].args[0]->return_type
					: yaap::core::LogicalType::Invalid();
			desc.arg_collation_oid = NormalizeSortCollationOid(
				arg_lt, desc.arg_col_idx < effective_schema.size()
					? effective_schema[desc.arg_col_idx].logical_type
					: yaap::core::LogicalType::Invalid());
		}
		wf_descs.push_back(desc);
		wf_out_schemas.push_back(out_cs);
	}

	auto &arena = lctx.builder->arena();
	const bool has_win_proj = !project_prog.exprs.empty();
	if (has_win_proj)
	{
		pipeline::OpDescriptor proj_desc{};
		proj_desc.kind = pipeline::OpKind::PROJECTION;
		proj_desc.body.project.program = arena.PackExprProgram(project_prog);
		lctx.builder->AppendMidOp(child.pipeline_id, proj_desc, false);
	}

	TupleDataLayoutSpec input_layout{};
	if (!BuildHashGroupLayout(effective_cols, effective_cols, effective_schema, {}, {}, {}, input_layout))
		return false;
	pipeline::TupleDataLayoutEnableValidity(&input_layout);
	const yaap::core::RelOffset input_layout_off = PackTupleDataLayout(arena, input_layout);
	const auto part_keys_slice = arena.AppendSlice(part_key_indices.data(), part_key_indices.size());
	const auto order_keys_slice = arena.AppendSlice(order_key_descs.data(), order_key_descs.size());
	const auto wf_descs_slice = arena.AppendSlice(wf_descs.data(), wf_descs.size());
	if (input_layout_off.empty() || wf_descs_slice.empty())
		return false;

	auto is_streaming_window_eligible = [&]() -> bool {
		if (!part_key_indices.empty() || order_key_descs.empty() || window.rank_limit > 0)
			return false;
		for (const auto &wf : wf_descs)
		{
			if (wf.frame_exclude != pg_yaap::pipeline::WindowFrameExcludeDesc::NO_OTHERS)
				return false;
			switch (wf.kind)
			{
				case pg_yaap::pipeline::WindowFuncKind::ROW_NUMBER:
				case pg_yaap::pipeline::WindowFuncKind::RANK:
				case pg_yaap::pipeline::WindowFuncKind::DENSE_RANK:
					if (wf.filter_col_idx != UINT16_MAX)
						return false;
					break;
				case pg_yaap::pipeline::WindowFuncKind::FIRST_VALUE:
					if (wf.filter_col_idx != UINT16_MAX)
						return false;
					if (wf.frame_start != pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_PRECEDING)
						return false;
					if (wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::CURRENT_ROW &&
					    wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::OFFSET_FOLLOWING &&
					    wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_FOLLOWING)
						return false;
					if (wf.frame_end == pg_yaap::pipeline::WindowFrameBoundDesc::OFFSET_FOLLOWING &&
					    wf.end_offset > (std::numeric_limits<int64_t>::max() / 2))
						return false;
					break;
				case pg_yaap::pipeline::WindowFuncKind::LAG:
					if (wf.filter_col_idx != UINT16_MAX || wf.lag_offset < 0 || wf.lag_offset > 1024)
						return false;
					break;
				case pg_yaap::pipeline::WindowFuncKind::SUM:
				case pg_yaap::pipeline::WindowFuncKind::COUNT:
				case pg_yaap::pipeline::WindowFuncKind::AVG:
				case pg_yaap::pipeline::WindowFuncKind::MIN:
				case pg_yaap::pipeline::WindowFuncKind::MAX:
					if (wf.frame_mode != pg_yaap::pipeline::WindowFrameModeDesc::ROWS ||
					    wf.frame_start != pg_yaap::pipeline::WindowFrameBoundDesc::UNBOUNDED_PRECEDING ||
					    wf.frame_end != pg_yaap::pipeline::WindowFrameBoundDesc::CURRENT_ROW)
						return false;
					break;
				default:
					return false;
			}
		}
		return true;
	};

	if (is_streaming_window_eligible())
	{
		pipeline::OpDescriptor order_desc{};
		order_desc.kind = pipeline::OpKind::ORDER;
		order_desc.body.order.sort_keys = order_keys_slice;
		order_desc.body.order.key_layout = input_layout_off;
		order_desc.body.order.payload_layout = input_layout_off;
		order_desc.body.order.n_sort_keys = static_cast<uint16_t>(order_key_descs.size());
		order_desc.body.order.has_limit = false;
		order_desc.body.order.limit_count = 0;
		order_desc.body.order.limit_offset = 0;
		order_desc.body.order.limit_with_ties = false;
		order_desc.body.order.limit_param_slot = UINT16_MAX;
		order_desc.body.order.offset_param_slot = UINT16_MAX;
		order_desc.body.order.max_rows = std::max<uint32_t>(
			256u, static_cast<uint32_t>(std::min<size_t>(
				window.estimated_cardinality, std::numeric_limits<uint32_t>::max())));
		const uint32_t ordered_pid = lctx.builder->EmitPipelineBreaker(child.pipeline_id, order_desc);

		pipeline::OpDescriptor swin_desc{};
		swin_desc.kind = pipeline::OpKind::STREAMING_WINDOW;
		swin_desc.body.window.layout = input_layout_off;
		swin_desc.body.window.partition_keys = part_keys_slice;
		swin_desc.body.window.order_keys = order_keys_slice;
		swin_desc.body.window.window_funcs = wf_descs_slice;
		swin_desc.body.window.n_partition_keys = 0;
		swin_desc.body.window.n_order_keys = static_cast<uint16_t>(order_key_descs.size());
		swin_desc.body.window.n_window_funcs = static_cast<uint16_t>(wf_descs.size());
		swin_desc.body.window.rank_limit = 0;
		lctx.builder->AppendMidOp(ordered_pid, swin_desc, false);
		out.pipeline_id = ordered_pid;
	}
	else
	{
		/* When a window breaker consumes a multi-branch MetaPipeline
		 * (such as UNION ALL), serialize branch completion order so ties
		 * (unordered windows or constant/non-unique ORDER BY keys) preserve
		 * branch sequence deterministically like PostgreSQL's Append -> WindowAgg. */
		{
			const std::vector<uint32_t> members =
				lctx.builder->MetaPipelineMembers(child.pipeline_id);
			for (size_t i = 1; i < members.size(); ++i)
				lctx.builder->AddDependency(members[i], members[i - 1]);
		}
		pipeline::OpDescriptor win_desc{};
		win_desc.kind = pipeline::OpKind::WINDOW;
		win_desc.body.window.layout = input_layout_off;
		win_desc.body.window.partition_keys = part_keys_slice;
		win_desc.body.window.order_keys = order_keys_slice;
		win_desc.body.window.window_funcs = wf_descs_slice;
		win_desc.body.window.n_partition_keys = static_cast<uint16_t>(part_key_indices.size());
		win_desc.body.window.n_order_keys = static_cast<uint16_t>(order_key_descs.size());
		win_desc.body.window.n_window_funcs = static_cast<uint16_t>(wf_descs.size());
		win_desc.body.window.rank_limit = window.rank_limit;
		out.pipeline_id = lctx.builder->EmitPipelineBreaker(child.pipeline_id, win_desc);
	}
	out.cols = child.cols;
	out.schema = child.schema;
	out.outputs = child.outputs;
	for (size_t w = 0; w < n_wfuncs; ++w)
	{
		const yaap::ColumnBinding wb{window.table_index, yaap::ProjectionIndex{w}};
		out.cols.push_back(wb);
		out.schema.push_back(wf_out_schemas[w]);
		std::string col_name = w < window.output_names.size()
			? window.output_names[w]
			: ("window" + std::to_string(w + 1));
		out.outputs.push_back(yaap::PhysicalOperator::OutputColumn{
			wb, "window", std::move(col_name), wf_out_schemas[w].logical_type});
	}
	out.estimated_groups = 0;
	return true;
}

}  // namespace pg_yaap::compiler_detail
