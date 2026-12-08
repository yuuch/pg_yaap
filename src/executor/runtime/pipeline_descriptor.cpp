/*-------------------------------------------------------------------------
 *
 * pipeline_descriptor.cpp
 *	  Cross-process pipeline & operator descriptor serialization and worker
 *	  reconstruction helpers.
 *
 *-------------------------------------------------------------------------
 */

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cstring>
#include <unordered_set>

#include "runtime/dsm_control.hpp"
#include "runtime/meta_pipeline.hpp"
#include "operators/sink/output_sink.hpp"
#include "operators/join/physical_cross_product.hpp"
#include "operators/scan/physical_delim_scan.hpp"
#include "operators/scan/physical_dummy_scan.hpp"
#include "operators/filter_proj/physical_expand_rows.hpp"
#include "operators/filter_proj/physical_filter.hpp"
#include "operators/filter_proj/physical_limit.hpp"
#include "operators/aggregate/physical_hash_aggregate.hpp"
#include "operators/join/physical_hash_join.hpp"
#include "operators/join/physical_hash_join_probe.hpp"
#include "runtime/physical_operator.hpp"
#include "operators/sort_window/physical_order.hpp"
#include "operators/aggregate/physical_perfect_hash_aggregate.hpp"
#include "operators/filter_proj/physical_projection.hpp"
#include "operators/scan/physical_seq_scan.hpp"
#include "operators/sort_window/physical_top_n.hpp"
#include "operators/sort_window/physical_window.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

template <typename T, typename Alloc, typename CountT>
static void
SerializePodVector(const std::vector<T, Alloc> &values,
				   dsa_area *dsa,
				   dsa_pointer *out_dp,
				   CountT *out_count)
{
	static_assert(std::is_trivially_copyable_v<T>);
	*out_count = static_cast<CountT>(values.size());
	if (values.empty())
	{
		*out_dp = InvalidDsaPointer;
		return;
	}

	*out_dp = dsa_allocate0(dsa, sizeof(T) * values.size());
	std::memcpy(dsa_get_address(dsa, *out_dp), values.data(), sizeof(T) * values.size());
}

SerializedExprProgramDesc
SerializeExprProgram(const yaap::core::ExprProgram &program, dsa_area *dsa)
{
	SerializedExprProgramDesc desc{};
	if (dsa == nullptr)
		return desc;
	SerializePodVector(program.exprs, dsa, &desc.expr_descs, &desc.n_exprs);
	SerializePodVector(program.steps, dsa, &desc.steps, &desc.n_steps);
	SerializePodVector(program.extra_args, dsa, &desc.extra_args, &desc.n_extra_args);
	SerializePodVector(program.const_bytes, dsa, &desc.const_bytes, &desc.const_bytes_len);
	SerializePodVector(program.func_bindings, dsa, &desc.func_bindings, &desc.n_func_bindings);
	SerializePodVector(program.host_func_blob, dsa, &desc.host_func_blob, &desc.host_func_blob_len);
	return desc;
}

yaap::core::ExprProgram
DeserializeExprProgram(dsa_area *dsa, const SerializedExprProgramDesc &desc)
{
	yaap::core::ExprProgram prog;
	if (dsa == nullptr)
		return prog;
	auto load_vec = [&](dsa_pointer dp, auto &vec, uint32_t count) {
		using ElemT = typename std::decay_t<decltype(vec)>::value_type;
		if (count > 0 && DsaPointerIsValid(dp))
		{
			const auto *ptr = static_cast<const ElemT *>(dsa_get_address(dsa, dp));
			vec.assign(ptr, ptr + count);
		}
	};
	load_vec(desc.expr_descs, prog.exprs, desc.n_exprs);
	load_vec(desc.steps, prog.steps, desc.n_steps);
	load_vec(desc.extra_args, prog.extra_args, desc.n_extra_args);
	load_vec(desc.const_bytes, prog.const_bytes, desc.const_bytes_len);
	load_vec(desc.func_bindings, prog.func_bindings, desc.n_func_bindings);
	load_vec(desc.host_func_blob, prog.host_func_blob, desc.host_func_blob_len);
	return prog;
}

namespace {

static void
SerializeUInt16Vector(const PgVector<uint16_t> &values,
					   dsa_area *dsa,
					   dsa_pointer *out_dp,
					   uint16_t *out_count)
{
	*out_count = static_cast<uint16_t>(values.size());
	if (values.empty())
	{
		*out_dp = InvalidDsaPointer;
		return;
	}

	*out_dp = dsa_allocate0(dsa, sizeof(uint16_t) * values.size());
	std::memcpy(dsa_get_address(dsa, *out_dp), values.data(), sizeof(uint16_t) * values.size());
}

static void
SerializeAggFuncVector(const PgVector<AggFuncDesc> &values,
					 dsa_area *dsa,
					 dsa_pointer *out_dp,
					 uint16_t *out_count)
{
	*out_count = static_cast<uint16_t>(values.size());
	if (values.empty())
	{
		*out_dp = InvalidDsaPointer;
		return;
	}

	*out_dp = dsa_allocate0(dsa, sizeof(AggFuncDesc) * values.size());
	std::memcpy(dsa_get_address(dsa, *out_dp), values.data(), sizeof(AggFuncDesc) * values.size());
}

static void
EmitSeqScan(const PhysicalSeqScan &op, OpDescriptor &out)
{
	out.kind = OpKind::SEQ_SCAN;
	out.n_children = 0;
	out.body.seq_scan.relid = op.relid();
	out.body.seq_scan.n_partitions = op.n_partitions();
	out.body.seq_scan.input_schema = op.input_schema_dp();
	out.body.seq_scan.output_schema = op.output_schema_dp();
	out.body.seq_scan.filter_inputs = op.filter_inputs_dp();
	out.body.seq_scan.shared_payload = op.shared_payload_dp();
	out.body.seq_scan.partitions = op.partitions_dp();
	out.body.seq_scan.filter_program = op.filter_program_desc();
	out.body.seq_scan.n_filter_inputs = op.n_filter_inputs();
	out.body.seq_scan.n_runtime_filters = op.n_runtime_filters();
	out.body.seq_scan.is_partitioned = op.is_partitioned() ? 1 : 0;
	out.body.seq_scan.sample_mode = static_cast<uint8_t>(op.sample_mode());
	out.body.seq_scan.sample_has_seed = op.sample_has_seed() ? 1 : 0;
	std::memset(out.body.seq_scan._sample_pad, 0, sizeof(out.body.seq_scan._sample_pad));
	out.body.seq_scan.sample_seed = op.sample_seed();
	out.body.seq_scan.sample_cutoff = op.sample_cutoff();
	for (uint8_t i = 0; i < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++i)
		out.body.seq_scan.runtime_filters[i] = op.runtime_filter(i);
}

static void
EmitMaterialize(const PhysicalMaterialize &op, OpDescriptor &out)
{
 out.kind = OpKind::MATERIALIZE;
 out.n_children = 0;
 out.body.materialize.layout = op.layout_dp;
 out.body.materialize.shared_payload = op.payload_dp;
 out.body.materialize.scan = op.scan_dp;
}

static void
EmitDelimScan(const PhysicalDelimScan &op, OpDescriptor &out)
{
	out.kind = OpKind::DELIM_SCAN;
	out.n_children = 0;
	out.body.delim_scan.input_schema = op.input_schema_dp();
	out.body.delim_scan.shared_payload = op.shared_payload_dp();
}

static void
EmitDummyScan(const PhysicalDummyScan &op, OpDescriptor &out)
{
	out.kind = OpKind::DUMMY_SCAN;
	out.n_children = 0;
	out.body.dummy_scan.output_schema = op.output_schema_dp();
	out.body.dummy_scan.shared_payload = op.shared_payload_dp();
}

static void
EmitValuesScan(const PhysicalValuesScan &op, OpDescriptor &out)
{
	out.kind = OpKind::VALUES_SCAN;
	out.n_children = 0;
	out.body.values_scan.output_schema = op.output_schema_dp();
	out.body.values_scan.layout = op.layout_dp();
	out.body.values_scan.tdc = op.tdc_dp();
	out.body.values_scan.shared_payload = op.shared_payload_dp();
}

static void
EmitHashAgg(const PhysicalHashAggregate &op, OpDescriptor &out, dsa_area *dsa)
{
	out.kind = op.type() == PhysicalOperatorType::PERFECT_HASH_AGGREGATE
		? OpKind::PERFECT_HASH_AGGREGATE
		: OpKind::HASH_AGGREGATE;
	out.n_children = 0;
	HashAggOpBody &body = out.kind == OpKind::PERFECT_HASH_AGGREGATE
		? out.body.perfect_hash_agg
		: out.body.hash_agg;
	body.input_schema = InvalidDsaPointer;
	body.output_schema = InvalidDsaPointer;
	body.layout = op.layout_dp();
	body.shared_payload = op.shared_payload_dp();
	body.max_groups = op.max_groups();
	body.perfect_hash_capacity = op.perfect_hash_capacity();
	SerializeUInt16Vector(op.group_keys(), dsa, &body.group_keys, &body.n_group_keys);
	SerializeAggFuncVector(op.agg_funcs(), dsa, &body.agg_funcs, &body.n_agg_funcs);
}

static void
EmitOrder(const PhysicalOrder &op, OpDescriptor &out, dsa_area *dsa)
{
	(void) dsa;
	out.kind = OpKind::ORDER;
	out.n_children = 0;
	out.body.order.input_schema = InvalidDsaPointer;
	out.body.order.sort_keys = op.sort_keys_dp();
	out.body.order.n_sort_keys = op.n_sort_keys();
	out.body.order.key_layout = op.key_layout_dp();
	out.body.order.payload_layout = op.payload_layout_dp();
	out.body.order.shared_payload = op.shared_payload_dp();
	out.body.order.limit_count = op.limit_count();
	out.body.order.limit_offset = op.limit_offset();
	out.body.order.limit_with_ties = op.limit_with_ties();
	out.body.order.has_limit = op.has_limit();
	out.body.order.max_rows = op.max_rows();
}

static void
EmitTopN(const PhysicalTopN &op, OpDescriptor &out)
{
	out.kind = OpKind::TOP_N;
	out.n_children = 0;
	out.body.top_n.input_schema = op.input_schema_dp();
	out.body.top_n.layout = op.layout_dp();
	out.body.top_n.sort_keys = op.sort_keys_dp();
	out.body.top_n.shared_payload = op.shared_payload_dp();
	out.body.top_n.sort_indices = InvalidDsaPointer;
	out.body.top_n.n_sort_keys = op.n_sort_keys();
	out.body.top_n._pad0 = 0;
	out.body.top_n.max_rows = op.max_rows();
}

static void
EmitWindow(const PhysicalWindow &op, OpDescriptor &out)
{
	out.kind = OpKind::WINDOW;
	out.n_children = 0;
	out.body.window.layout = op.layout_dp();
	out.body.window.partition_keys = op.partition_keys_dp();
	out.body.window.order_keys = op.order_keys_dp();
	out.body.window.window_funcs = op.window_funcs_dp();
	out.body.window.shared_payload = op.shared_payload_dp();
	out.body.window.n_partition_keys = op.n_partition_keys();
	out.body.window.n_order_keys = op.n_order_keys();
	out.body.window.n_window_funcs = op.n_window_funcs();
	out.body.window._pad0 = 0;
	out.body.window.rank_limit = op.rank_limit();
}

static void
EmitOutput(const OutputSink &op, OpDescriptor &out)
{
	out.kind = OpKind::OUTPUT;
	out.n_children = 0;
	out.body.output.input_schema = op.input_schema_dp();
	out.body.output.layout = op.layout_dp();
	out.body.output.shared_payload = op.shared_payload_dp();
}

static void
EmitFilter(const PhysicalFilter &op, OpDescriptor &out, dsa_area *dsa)
{
	out.kind = OpKind::FILTER;
	out.n_children = 0;
	out.body.filter.input_schema = op.input_schema_dp();
	out.body.filter.program = SerializeExprProgram(op.program(), dsa);
}

static void
EmitLimit(const PhysicalLimit &op, OpDescriptor &out)
{
	out.kind = OpKind::LIMIT;
	out.n_children = 0;
	out.body.limit.shared_payload = op.shared_payload_dp();
	out.body.limit.limit_count = op.limit_count();
	out.body.limit.limit_offset = op.limit_offset();
	out.body.limit.has_limit = op.has_limit();
	std::memset(out.body.limit._pad0, 0, sizeof(out.body.limit._pad0));
}

static void
EmitExpandRows(const PhysicalExpandRows &op, OpDescriptor &out)
{
	out.kind = OpKind::EXPAND_ROWS;
	out.n_children = 0;
	out.body.expand_rows.schema = op.schema_dp();
	out.body.expand_rows.count_slot = op.count_slot();
	std::memset(out.body.expand_rows._pad, 0, sizeof(out.body.expand_rows._pad));
}

static void
EmitProjection(const PhysicalProjection &op, OpDescriptor &out, dsa_area *dsa)
{
	out.kind = OpKind::PROJECTION;
	out.n_children = 0;
	out.body.project.input_schema = op.input_schema_dp();
	out.body.project.output_schema = op.output_schema_dp();
	out.body.project.program = SerializeExprProgram(op.program(), dsa);
}

static void
EmitHashJoin(const PhysicalHashJoin &op, OpDescriptor &out)
{
	out.kind = OpKind::HASH_JOIN;
	out.n_children = 0;
	out.body.hash_join.left_input_schema = op.left_input_schema_dp();
	out.body.hash_join.right_input_schema = op.right_input_schema_dp();
	out.body.hash_join.output_schema = op.output_schema_dp();
	out.body.hash_join.left_key_layout = op.left_key_layout_dp();
	out.body.hash_join.right_key_layout = op.right_key_layout_dp();
	out.body.hash_join.left_payload_layout = op.left_payload_layout_dp();
	out.body.hash_join.right_payload_layout = op.right_payload_layout_dp();
	out.body.hash_join.output_columns = op.output_columns_dp();
	out.body.hash_join.filter_inputs = op.filter_inputs_dp();
	out.body.hash_join.shared_payload = op.shared_payload_dp();
	out.body.hash_join.filter_program = op.filter_program_desc();
	out.body.hash_join.n_runtime_filters = op.n_runtime_filters();
	for (uint8_t i = 0; i < MAX_HASH_JOIN_RUNTIME_FILTERS; ++i)
	{
		out.body.hash_join.runtime_filters[i] = op.runtime_filter_dp(i);
		out.body.hash_join.runtime_filter_key_idx[i] = op.runtime_filter_key_idx(i);
	}
	out.body.hash_join.null_aware_mark = op.null_aware_mark() ? 1 : 0;
	out.body.hash_join.n_left_keys = op.n_left_keys();
	out.body.hash_join.n_right_keys = op.n_right_keys();
	out.body.hash_join.output_column_count = op.output_column_count();
	out.body.hash_join.n_filter_inputs = op.n_filter_inputs();
	out.body.hash_join.join_mode = op.join_mode();
	out.body.hash_join.null_keys_match = op.null_keys_match() ? 1 : 0;
	out.body.hash_join.max_rows = op.max_rows();
}

static void
EmitHashJoinProbe(const PhysicalHashJoinProbe &op, OpDescriptor &out)
{
	EmitHashJoin(op.join(), out);
	out.kind = OpKind::HASH_JOIN_PROBE;
	out.body.hash_join.probe_shared_payload = InvalidDsaPointer;
}

static void
EmitCrossProduct(const PhysicalCrossProduct &op, OpDescriptor &out)
{
	out.kind = OpKind::CROSS_PRODUCT;
	out.n_children = 0;
	out.body.cross_product.left_input_schema = op.left_input_schema_dp();
	out.body.cross_product.right_input_schema = op.right_input_schema_dp();
	out.body.cross_product.output_schema = op.output_schema_dp();
	out.body.cross_product.right_payload_layout = op.right_payload_layout_dp();
	out.body.cross_product.output_columns = op.output_columns_dp();
	out.body.cross_product.shared_payload = op.shared_payload_dp();
	out.body.cross_product.output_column_count = op.output_column_count();
	out.body.cross_product._pad0 = 0;
	out.body.cross_product.max_rows = op.max_rows();
}

static std::unique_ptr<PhysicalOperator>
ReconstructOp(const OpDescriptor &op, ExecCtx &ctx)
{
	(void) ctx;
	switch (op.kind)
	{
		case OpKind::SEQ_SCAN:
		{
			auto scan = std::make_unique<PhysicalSeqScan>(
				op.body.seq_scan.relid,
				op.body.seq_scan.input_schema,
				op.body.seq_scan.output_schema,
				op.body.seq_scan.filter_inputs,
				op.body.seq_scan.n_filter_inputs,
				op.body.seq_scan.filter_program,
				op.body.seq_scan.shared_payload,
				const_cast<OpDescriptor *>(&op),
				op.body.seq_scan.is_partitioned != 0,
				op.body.seq_scan.partitions,
				op.body.seq_scan.n_partitions);
			for (uint8_t i = 0; i < op.body.seq_scan.n_runtime_filters && i < MAX_SEQ_SCAN_RUNTIME_FILTERS; ++i)
				scan->AttachRuntimeFilter(op.body.seq_scan.runtime_filters[i]);
			scan->SetTableSample(
				static_cast<TableSampleModeDesc>(op.body.seq_scan.sample_mode),
				op.body.seq_scan.sample_cutoff,
				op.body.seq_scan.sample_has_seed != 0,
				op.body.seq_scan.sample_seed);
			return scan;
		}

		case OpKind::MATERIALIZE:
            return std::make_unique<PhysicalMaterialize>(
				op.body.materialize.layout,
				op.body.materialize.shared_payload,
				nullptr,
				op.body.materialize.scan,
				const_cast<OpDescriptor *>(&op));
        case OpKind::DELIM_SCAN:
			return std::make_unique<PhysicalDelimScan>(
				op.body.delim_scan.input_schema,
				op.body.delim_scan.shared_payload,
				nullptr,
				const_cast<OpDescriptor *>(&op));

		case OpKind::DUMMY_SCAN:
			return std::make_unique<PhysicalDummyScan>(
				op.body.dummy_scan.output_schema,
				op.body.dummy_scan.shared_payload,
				const_cast<OpDescriptor *>(&op));

		case OpKind::VALUES_SCAN:
			return std::make_unique<PhysicalValuesScan>(
				op.body.values_scan.output_schema,
				op.body.values_scan.layout,
				op.body.values_scan.tdc,
				op.body.values_scan.shared_payload,
				const_cast<OpDescriptor *>(&op));

		case OpKind::HASH_AGGREGATE:
		case OpKind::PERFECT_HASH_AGGREGATE:
		{
			const HashAggOpBody &body = op.kind == OpKind::PERFECT_HASH_AGGREGATE
				? op.body.perfect_hash_agg
				: op.body.hash_agg;
			PgVector<uint16_t> group_keys;
			if (body.n_group_keys > 0 && DsaPointerIsValid(body.group_keys))
			{
				auto *keys = static_cast<uint16_t *>(dsa_get_address(ctx.dsa, body.group_keys));
				group_keys.assign(keys, keys + body.n_group_keys);
			}

			PgVector<AggFuncDesc> agg_funcs;
			if (body.n_agg_funcs > 0 && DsaPointerIsValid(body.agg_funcs))
			{
				auto *aggs = static_cast<AggFuncDesc *>(dsa_get_address(ctx.dsa, body.agg_funcs));
				agg_funcs.assign(aggs, aggs + body.n_agg_funcs);
			}

			if (op.kind == OpKind::PERFECT_HASH_AGGREGATE)
				return std::make_unique<PhysicalPerfectHashAggregate>(
					body.layout,
					std::move(group_keys),
					std::move(agg_funcs),
					body.shared_payload,
					body.max_groups,
					body.perfect_hash_capacity,
					const_cast<OpDescriptor *>(&op));

			return std::make_unique<PhysicalHashAggregate>(
				body.layout,
				std::move(group_keys),
				std::move(agg_funcs),
				body.shared_payload,
				body.max_groups,
				body.perfect_hash_capacity,
				const_cast<OpDescriptor *>(&op));
		}

			case OpKind::ORDER:
				return std::make_unique<PhysicalOrder>(
					op.body.order.sort_keys,
					op.body.order.n_sort_keys,
					op.body.order.key_layout,
					op.body.order.payload_layout,
					op.body.order.shared_payload,
					op.body.order.max_rows,
					const_cast<OpDescriptor *>(&op),
					op.body.order.limit_count,
					op.body.order.limit_offset,
					op.body.order.limit_with_ties,
					op.body.order.has_limit);

			case OpKind::TOP_N:
				return std::make_unique<PhysicalTopN>(
					op.body.top_n.input_schema,
					op.body.top_n.layout,
					op.body.top_n.sort_keys,
					op.body.top_n.n_sort_keys,
					op.body.top_n.shared_payload,
					op.body.top_n.max_rows,
					const_cast<OpDescriptor *>(&op));

			case OpKind::WINDOW:
				return std::make_unique<PhysicalWindow>(
					op.body.window.layout,
					op.body.window.partition_keys,
					op.body.window.n_partition_keys,
					op.body.window.order_keys,
					op.body.window.n_order_keys,
					op.body.window.window_funcs,
					op.body.window.n_window_funcs,
					op.body.window.shared_payload,
					const_cast<OpDescriptor *>(&op),
					op.body.window.rank_limit);

			case OpKind::OUTPUT:
				return std::make_unique<OutputSink>(
				op.body.output.input_schema,
				op.body.output.layout,
				op.body.output.shared_payload,
				const_cast<OpDescriptor *>(&op));

		case OpKind::FILTER:
		{
			return std::make_unique<PhysicalFilter>(
				op.body.filter.input_schema,
				DeserializeExprProgram(ctx.dsa, op.body.filter.program),
				const_cast<OpDescriptor *>(&op));
		}

		case OpKind::LIMIT:
		{
			return std::make_unique<PhysicalLimit>(
				op.body.limit.limit_count,
				op.body.limit.limit_offset,
				op.body.limit.shared_payload,
				const_cast<OpDescriptor *>(&op),
				op.body.limit.has_limit);
		}

		case OpKind::EXPAND_ROWS:
		{
			return std::make_unique<PhysicalExpandRows>(
				op.body.expand_rows.schema,
				op.body.expand_rows.count_slot,
				const_cast<OpDescriptor *>(&op));
		}

		case OpKind::PROJECTION:
		{
			return std::make_unique<PhysicalProjection>(
				op.body.project.input_schema,
				op.body.project.output_schema,
				DeserializeExprProgram(ctx.dsa, op.body.project.program),
				const_cast<OpDescriptor *>(&op));
		}

		case OpKind::HASH_JOIN:
		case OpKind::HASH_JOIN_PROBE:
		{
			auto join = std::make_unique<PhysicalHashJoin>(
				op.body.hash_join.left_input_schema,
				op.body.hash_join.right_input_schema,
				op.body.hash_join.output_schema,
				op.body.hash_join.left_key_layout,
				op.body.hash_join.right_key_layout,
				op.body.hash_join.left_payload_layout,
				op.body.hash_join.right_payload_layout,
				op.body.hash_join.output_columns,
				op.body.hash_join.output_column_count,
				op.body.hash_join.filter_inputs,
				op.body.hash_join.n_filter_inputs,
				op.body.hash_join.filter_program,
				op.body.hash_join.join_mode,
				op.body.hash_join.shared_payload,
				op.body.hash_join.n_left_keys,
				op.body.hash_join.n_right_keys,
				op.body.hash_join.max_rows,
				const_cast<OpDescriptor *>(&op));
			for (uint8_t i = 0;
			     i < op.body.hash_join.n_runtime_filters && i < MAX_HASH_JOIN_RUNTIME_FILTERS;
			     ++i)
			{
				join->AddRuntimeFilter(op.body.hash_join.runtime_filters[i],
					op.body.hash_join.runtime_filter_key_idx[i]);
			}
			join->set_null_keys_match(op.body.hash_join.null_keys_match != 0);
			join->set_null_aware_mark(op.body.hash_join.null_aware_mark != 0);
			if (op.kind == OpKind::HASH_JOIN_PROBE)
				return std::make_unique<PhysicalHashJoinProbe>(
					std::move(join), const_cast<OpDescriptor *>(&op));
			return join;
		}

		case OpKind::CROSS_PRODUCT:
			return std::make_unique<PhysicalCrossProduct>(
				op.body.cross_product.left_input_schema,
				op.body.cross_product.right_input_schema,
				op.body.cross_product.output_schema,
				op.body.cross_product.right_payload_layout,
				op.body.cross_product.output_columns,
				op.body.cross_product.output_column_count,
				op.body.cross_product.shared_payload,
				op.body.cross_product.max_rows,
				const_cast<OpDescriptor *>(&op));
	}

	elog(ERROR, "pg_yaap: unknown OpKind %u during reconstruction", (unsigned) op.kind);
	return nullptr;
}

using DescriptorAliases = PgUnorderedMap<uint32_t, PgVector<OpDescriptor *>>;

template <typename Operator>
static void
AttachDescriptorAliases(Operator &op, OpDescriptor &primary,
                        const PgVector<OpDescriptor *> &aliases)
{
	for (auto *desc : aliases)
		if (desc != &primary)
			op.AttachDescriptor(desc);
	op.AttachDescriptor(&primary);
}

static std::unique_ptr<PhysicalOperator>
ReconstructWithAliases(OpDescriptor &desc, ExecCtx &ctx, const DescriptorAliases &aliases)
{
	auto op = ReconstructOp(desc, ctx);
	const auto &group = aliases.at(desc.operator_id);
	switch (desc.kind)
	{
		case OpKind::SEQ_SCAN:
			AttachDescriptorAliases(static_cast<PhysicalSeqScan &>(*op), desc, group);
			break;
		case OpKind::DELIM_SCAN:
			AttachDescriptorAliases(static_cast<PhysicalDelimScan &>(*op), desc, group);
			break;
		case OpKind::DUMMY_SCAN:
			AttachDescriptorAliases(static_cast<PhysicalDummyScan &>(*op), desc, group);
			break;
		case OpKind::VALUES_SCAN:
			AttachDescriptorAliases(static_cast<PhysicalValuesScan &>(*op), desc, group);
			break;
		case OpKind::HASH_AGGREGATE:
		case OpKind::PERFECT_HASH_AGGREGATE:
			AttachDescriptorAliases(static_cast<PhysicalHashAggregate &>(*op), desc, group);
			break;
		case OpKind::ORDER:
			AttachDescriptorAliases(static_cast<PhysicalOrder &>(*op), desc, group);
			break;
		case OpKind::TOP_N:
			AttachDescriptorAliases(static_cast<PhysicalTopN &>(*op), desc, group);
			break;
		case OpKind::WINDOW:
			AttachDescriptorAliases(static_cast<PhysicalWindow &>(*op), desc, group);
			break;
		case OpKind::OUTPUT:
			AttachDescriptorAliases(static_cast<OutputSink &>(*op), desc, group);
			break;
		case OpKind::HASH_JOIN:
			AttachDescriptorAliases(static_cast<PhysicalHashJoin &>(*op), desc, group);
			break;
		case OpKind::HASH_JOIN_PROBE:
		{
			auto &probe = static_cast<PhysicalHashJoinProbe &>(*op);
			AttachDescriptorAliases(probe, desc, group);
			AttachDescriptorAliases(probe.join(), desc, aliases.at(desc.build_operator_id));
			break;
		}
		case OpKind::CROSS_PRODUCT:
			AttachDescriptorAliases(static_cast<PhysicalCrossProduct &>(*op), desc, group);
			break;
		case OpKind::LIMIT:
			AttachDescriptorAliases(static_cast<PhysicalLimit &>(*op), desc, group);
			break;
		case OpKind::FILTER:
		case OpKind::EXPAND_ROWS:
		case OpKind::PROJECTION:
		case OpKind::MATERIALIZE:
			break;
	}
	return op;
}

}  /* namespace */

dsa_pointer
SerializeTupleDataLayout(const TupleDataLayout &layout, dsa_area *dsa)
{
	dsa_pointer layout_dp = dsa_allocate0(dsa, sizeof(TupleDataLayout));
	std::memcpy(dsa_get_address(dsa, layout_dp), &layout, sizeof(TupleDataLayout));
	return layout_dp;
}

dsa_pointer
LeaderSerializePipelines(MetaPipelineBundle &bundle, dsa_area *dsa)
{
	if (bundle.pipelines.empty())
		return InvalidDsaPointer;

	const size_t pipeline_count = bundle.pipelines.size();
	dsa_pointer root_dp = dsa_allocate0(dsa, sizeof(PipelineDescriptor) * pipeline_count);
	auto *root = static_cast<PipelineDescriptor *>(dsa_get_address(dsa, root_dp));

	PgUnorderedMap<const PhysicalOperator *, uint32_t> operator_ids;
	auto operator_id = [&](const PhysicalOperator *op) {
		return operator_ids.emplace(op, static_cast<uint32_t>(operator_ids.size())).first->second;
	};
	auto set_operator_ids = [&](OpDescriptor &desc, const PhysicalOperator *op) {
		desc.operator_id = operator_id(op);
		if (op->type() == PhysicalOperatorType::HASH_JOIN_PROBE)
			desc.build_operator_id = operator_id(&static_cast<const PhysicalHashJoinProbe *>(op)->join());
	};

	for (const auto &pipeline_uptr : bundle.pipelines)
	{
		const Pipeline &pipeline = *pipeline_uptr;
		PipelineDescriptor &pd = root[pipeline.id];
		pd.pipeline_id = pipeline.id;
		pd.op_count = 2 + static_cast<int32>(pipeline.ops.size());
		pd.global_source_state = InvalidDsaPointer;
		pd.global_sink_state = InvalidDsaPointer;
		pg_atomic_init_u32(&pd.task_slot_next, 0);

		pd.ops = dsa_allocate0(dsa, sizeof(OpDescriptor) * pd.op_count);
		auto *ops = static_cast<OpDescriptor *>(dsa_get_address(dsa, pd.ops));

		set_operator_ids(ops[0], pipeline.source);
		for (size_t i = 0; i < pipeline.ops.size(); ++i)
			set_operator_ids(ops[i + 1], pipeline.ops[i]);
		set_operator_ids(ops[pd.op_count - 1], pipeline.sink);

		int32 idx = 0;
		switch (pipeline.source->type())
        {
            case PhysicalOperatorType::MATERIALIZE:
            {
                const auto &mat = static_cast<const PhysicalMaterialize &>(*pipeline.source);
                EmitMaterialize(mat, ops[idx++]);
                if (DsaPointerIsValid(mat.payload_dp)) {
                    auto *shared = static_cast<MaterializeShared *>(
                        dsa_get_address(dsa, mat.payload_dp));
                    pg_atomic_fetch_add_u32(&shared->remaining_consumers, 1);
                }
                break;
            }
			case PhysicalOperatorType::SEQ_SCAN:
				EmitSeqScan(static_cast<const PhysicalSeqScan &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalSeqScan &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::DELIM_SCAN:
				EmitDelimScan(static_cast<const PhysicalDelimScan &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalDelimScan &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::DUMMY_SCAN:
				EmitDummyScan(static_cast<const PhysicalDummyScan &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalDummyScan &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::VALUES_SCAN:
				EmitValuesScan(static_cast<const PhysicalValuesScan &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalValuesScan &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::HASH_AGGREGATE:
			case PhysicalOperatorType::PERFECT_HASH_AGGREGATE:
				EmitHashAgg(static_cast<const PhysicalHashAggregate &>(*pipeline.source), ops[idx], dsa);
				static_cast<PhysicalHashAggregate &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::ORDER:
				EmitOrder(static_cast<const PhysicalOrder &>(*pipeline.source), ops[idx], dsa);
				static_cast<PhysicalOrder &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::TOP_N:
				EmitTopN(static_cast<const PhysicalTopN &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalTopN &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::WINDOW:
				EmitWindow(static_cast<const PhysicalWindow &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalWindow &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::FILTER:
				EmitFilter(static_cast<const PhysicalFilter &>(*pipeline.source), ops[idx++], dsa);
				break;
			case PhysicalOperatorType::EXPAND_ROWS:
				EmitExpandRows(static_cast<const PhysicalExpandRows &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalExpandRows &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::PROJECTION:
				EmitProjection(static_cast<const PhysicalProjection &>(*pipeline.source), ops[idx++], dsa);
				break;
			case PhysicalOperatorType::HASH_JOIN_PROBE:
				EmitHashJoinProbe(static_cast<const PhysicalHashJoinProbe &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalHashJoinProbe &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::HASH_JOIN:
				EmitHashJoin(static_cast<const PhysicalHashJoin &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalHashJoin &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			case PhysicalOperatorType::CROSS_PRODUCT:
				EmitCrossProduct(static_cast<const PhysicalCrossProduct &>(*pipeline.source), ops[idx]);
				static_cast<PhysicalCrossProduct &>(*pipeline.source).AttachDescriptor(&ops[idx]);
				idx++;
				break;
			default:
				elog(ERROR, "pg_yaap: unsupported source operator type %u", (unsigned) pipeline.source->type());
		}

		for (PhysicalOperator *mid : pipeline.ops)
		{
			switch (mid->type())
			{
				case PhysicalOperatorType::HASH_AGGREGATE:
				case PhysicalOperatorType::PERFECT_HASH_AGGREGATE:
					EmitHashAgg(static_cast<const PhysicalHashAggregate &>(*mid), ops[idx], dsa);
					static_cast<PhysicalHashAggregate *>(mid)->AttachDescriptor(&ops[idx]);
					idx++;
					break;
				case PhysicalOperatorType::FILTER:
					EmitFilter(static_cast<const PhysicalFilter &>(*mid), ops[idx++], dsa);
					break;
				case PhysicalOperatorType::LIMIT:
					EmitLimit(static_cast<const PhysicalLimit &>(*mid), ops[idx]);
					static_cast<PhysicalLimit *>(mid)->AttachDescriptor(&ops[idx]);
					idx++;
					break;
				case PhysicalOperatorType::EXPAND_ROWS:
					EmitExpandRows(static_cast<const PhysicalExpandRows &>(*mid), ops[idx]);
					static_cast<PhysicalExpandRows *>(mid)->AttachDescriptor(&ops[idx]);
					idx++;
					break;
				case PhysicalOperatorType::PROJECTION:
					EmitProjection(static_cast<const PhysicalProjection &>(*mid), ops[idx++], dsa);
					break;
				case PhysicalOperatorType::HASH_JOIN:
					EmitHashJoin(static_cast<const PhysicalHashJoin &>(*mid), ops[idx]);
					static_cast<PhysicalHashJoin *>(mid)->AttachDescriptor(&ops[idx]);
					idx++;
					break;
				case PhysicalOperatorType::HASH_JOIN_PROBE:
					EmitHashJoinProbe(static_cast<const PhysicalHashJoinProbe &>(*mid), ops[idx]);
					static_cast<PhysicalHashJoinProbe *>(mid)->AttachDescriptor(&ops[idx]);
					idx++;
					break;
				case PhysicalOperatorType::CROSS_PRODUCT:
					EmitCrossProduct(static_cast<const PhysicalCrossProduct &>(*mid), ops[idx]);
					static_cast<PhysicalCrossProduct *>(mid)->AttachDescriptor(&ops[idx]);
					idx++;
					break;
				default:
					elog(ERROR, "pg_yaap: unsupported mid-pipeline operator type %u", (unsigned) mid->type());
			}
		}

		switch (pipeline.sink->type())
        {
            case PhysicalOperatorType::MATERIALIZE:
                EmitMaterialize(static_cast<const PhysicalMaterialize &>(*pipeline.sink), ops[idx]);
                break;
			case PhysicalOperatorType::HASH_AGGREGATE:
			case PhysicalOperatorType::PERFECT_HASH_AGGREGATE:
				EmitHashAgg(static_cast<const PhysicalHashAggregate &>(*pipeline.sink), ops[idx], dsa);
				static_cast<PhysicalHashAggregate &>(*pipeline.sink).AttachDescriptor(&ops[idx]);
				break;
			case PhysicalOperatorType::ORDER:
				EmitOrder(static_cast<const PhysicalOrder &>(*pipeline.sink), ops[idx], dsa);
				static_cast<PhysicalOrder &>(*pipeline.sink).AttachDescriptor(&ops[idx]);
				break;
			case PhysicalOperatorType::TOP_N:
				EmitTopN(static_cast<const PhysicalTopN &>(*pipeline.sink), ops[idx]);
				static_cast<PhysicalTopN &>(*pipeline.sink).AttachDescriptor(&ops[idx]);
				break;
			case PhysicalOperatorType::WINDOW:
				EmitWindow(static_cast<const PhysicalWindow &>(*pipeline.sink), ops[idx]);
				static_cast<PhysicalWindow &>(*pipeline.sink).AttachDescriptor(&ops[idx]);
				break;
			case PhysicalOperatorType::OUTPUT:
				EmitOutput(static_cast<const OutputSink &>(*pipeline.sink), ops[idx]);
				static_cast<OutputSink &>(*pipeline.sink).AttachDescriptor(&ops[idx]);
				break;
			case PhysicalOperatorType::HASH_JOIN_PROBE:
				EmitHashJoinProbe(static_cast<const PhysicalHashJoinProbe &>(*pipeline.sink), ops[idx]);
				static_cast<PhysicalHashJoinProbe &>(*pipeline.sink).AttachDescriptor(&ops[idx]);
				break;
			case PhysicalOperatorType::HASH_JOIN:
				EmitHashJoin(static_cast<const PhysicalHashJoin &>(*pipeline.sink), ops[idx]);
				static_cast<PhysicalHashJoin &>(*pipeline.sink).AttachDescriptor(&ops[idx]);
				break;
			case PhysicalOperatorType::CROSS_PRODUCT:
				EmitCrossProduct(static_cast<const PhysicalCrossProduct &>(*pipeline.sink), ops[idx]);
				static_cast<PhysicalCrossProduct &>(*pipeline.sink).AttachDescriptor(&ops[idx]);
				break;
			default:
				elog(ERROR, "pg_yaap: unsupported sink operator type %u", (unsigned) pipeline.sink->type());
		}
	}

	return root_dp;
}

static void
MarkExprProgramDps(const SerializedExprProgramDesc &p,
				   std::unordered_set<dsa_pointer> &to_free)
{
	auto mark = [&](dsa_pointer dp) {
		if (DsaPointerIsValid(dp))
			to_free.insert(dp);
	};
	mark(p.expr_descs);
	mark(p.steps);
	mark(p.extra_args);
	mark(p.const_bytes);
	mark(p.func_bindings);
	mark(p.host_func_blob);
}

void
FreeSerializedPipelines(dsa_area *dsa, dsa_pointer pipelines_root, int32 num_pipelines)
{
	if (dsa == nullptr || !DsaPointerIsValid(pipelines_root) || num_pipelines <= 0)
		return;

	std::unordered_set<dsa_pointer> to_free;
	auto mark = [&](dsa_pointer dp) {
		if (DsaPointerIsValid(dp))
			to_free.insert(dp);
	};

	auto *root = static_cast<PipelineDescriptor *>(dsa_get_address(dsa, pipelines_root));
	if (root != nullptr)
	{
		for (int32 idx = 0; idx < num_pipelines; ++idx)
		{
			if (!DsaPointerIsValid(root[idx].ops))
				continue;
			auto *ops = static_cast<const OpDescriptor *>(dsa_get_address(dsa, root[idx].ops));
			if (ops != nullptr)
			{
				for (int32 op_idx = 0; op_idx < root[idx].op_count; ++op_idx)
				{
					const OpDescriptor &d = ops[op_idx];
					switch (d.kind)
					{
						case OpKind::SEQ_SCAN:
						{
							const auto &s = d.body.seq_scan;
							mark(s.input_schema);
							mark(s.output_schema);
							mark(s.filter_inputs);
							mark(s.shared_payload);
							if (DsaPointerIsValid(s.partitions) && s.n_partitions > 0)
							{
								const auto *parts = static_cast<const SeqScanPartitionDesc *>(
									dsa_get_address(dsa, s.partitions));
								if (parts != nullptr)
								{
									for (uint32_t p = 0; p < s.n_partitions; ++p)
										mark(parts[p].attno_map);
								}
								mark(s.partitions);
							}
							MarkExprProgramDps(s.filter_program, to_free);
							for (uint8_t i = 0;
								 i < s.n_runtime_filters && i < MAX_SEQ_SCAN_RUNTIME_FILTERS;
								 ++i)
								mark(s.runtime_filters[i].filter_dp);
							break;
						}
						case OpKind::MATERIALIZE:
							mark(d.body.materialize.scan);
							break;
						case OpKind::DELIM_SCAN:
							mark(d.body.delim_scan.input_schema);
							break;
						case OpKind::DUMMY_SCAN:
							mark(d.body.dummy_scan.output_schema);
							mark(d.body.dummy_scan.shared_payload);
							break;
						case OpKind::VALUES_SCAN:
							mark(d.body.values_scan.output_schema);
							mark(d.body.values_scan.layout);
							mark(d.body.values_scan.tdc);
							mark(d.body.values_scan.shared_payload);
							break;
						case OpKind::HASH_AGGREGATE:
						case OpKind::PERFECT_HASH_AGGREGATE:
						{
							const auto &h = (d.kind == OpKind::PERFECT_HASH_AGGREGATE)
								? d.body.perfect_hash_agg
								: d.body.hash_agg;
							mark(h.layout);
							mark(h.group_keys);
							mark(h.agg_funcs);
							break;
						}
						case OpKind::ORDER:
							mark(d.body.order.sort_keys);
							mark(d.body.order.key_layout);
							mark(d.body.order.payload_layout);
							break;
						case OpKind::TOP_N:
						{
							const auto &t = d.body.top_n;
							mark(t.input_schema);
							mark(t.layout);
							mark(t.sort_keys);
							if (DsaPointerIsValid(t.shared_payload))
							{
								const auto *sp = static_cast<const TopNSharedPayload *>(
									dsa_get_address(dsa, t.shared_payload));
								if (sp != nullptr)
								{
									mark(sp->tdc_dp);
									mark(sp->sort_indices_dp);
								}
								mark(t.shared_payload);
							}
							break;
						}
						case OpKind::WINDOW:
							mark(d.body.window.layout);
							mark(d.body.window.partition_keys);
							mark(d.body.window.order_keys);
							mark(d.body.window.window_funcs);
							break;
						case OpKind::FILTER:
							mark(d.body.filter.input_schema);
							MarkExprProgramDps(d.body.filter.program, to_free);
							break;
						case OpKind::EXPAND_ROWS:
							mark(d.body.expand_rows.schema);
							break;
						case OpKind::PROJECTION:
							mark(d.body.project.input_schema);
							mark(d.body.project.output_schema);
							MarkExprProgramDps(d.body.project.program, to_free);
							break;
						case OpKind::HASH_JOIN:
						{
							const auto &hj = d.body.hash_join;
							mark(hj.left_input_schema);
							mark(hj.right_input_schema);
							mark(hj.output_schema);
							mark(hj.left_key_layout);
							mark(hj.right_key_layout);
							mark(hj.left_payload_layout);
							mark(hj.right_payload_layout);
							mark(hj.output_columns);
							mark(hj.filter_inputs);
							MarkExprProgramDps(hj.filter_program, to_free);
							for (uint8_t i = 0;
								 i < hj.n_runtime_filters && i < MAX_HASH_JOIN_RUNTIME_FILTERS;
								 ++i)
								mark(hj.runtime_filters[i]);
							break;
						}
						case OpKind::CROSS_PRODUCT:
							mark(d.body.cross_product.left_input_schema);
							mark(d.body.cross_product.right_input_schema);
							mark(d.body.cross_product.output_schema);
							mark(d.body.cross_product.right_payload_layout);
							mark(d.body.cross_product.output_columns);
							break;
						case OpKind::LIMIT:
						case OpKind::HASH_JOIN_PROBE:
						case OpKind::OUTPUT:
							break;
					}
				}
			}
			mark(root[idx].ops);
			root[idx].ops = InvalidDsaPointer;
		}
	}
	mark(pipelines_root);

	for (dsa_pointer dp : to_free)
		dsa_free(dsa, dp);
}

void
WorkerReconstructPipelines(PipelineSharedControl *ctl,
				   ExecCtx &worker_ctx,
				   PgVector<std::unique_ptr<Pipeline>> &out)
{
	if (ctl == nullptr || ctl->pipelines_root == InvalidDsaPointer || ctl->num_pipelines <= 0)
		return;

	auto *root = static_cast<PipelineDescriptor *>(dsa_get_address(worker_ctx.dsa, ctl->pipelines_root));
	DescriptorAliases aliases;
	for (int32 idx = 0; idx < ctl->num_pipelines; ++idx)
	{
		const PipelineDescriptor &pd = root[idx];
		auto *ops = static_cast<OpDescriptor *>(dsa_get_address(worker_ctx.dsa, pd.ops));
		for (int32 op_idx = 0; op_idx < pd.op_count; ++op_idx)
		{
			auto &desc = ops[op_idx];
			aliases[desc.operator_id].push_back(&desc);
			if (desc.kind == OpKind::HASH_JOIN_PROBE)
				aliases[desc.build_operator_id].push_back(&desc);
		}
	}

	for (int32 idx = 0; idx < ctl->num_pipelines; ++idx)
	{
		PipelineDescriptor &pd = root[idx];
		auto pipeline = std::make_unique<Pipeline>();
		pipeline->id = static_cast<PipelineId>(pd.pipeline_id);

		auto *ops = static_cast<OpDescriptor *>(dsa_get_address(worker_ctx.dsa, pd.ops));
		pipeline->source = ReconstructWithAliases(ops[0], worker_ctx, aliases).release();
		for (int32 op_idx = 1; op_idx < pd.op_count - 1; ++op_idx)
			pipeline->ops.push_back(ReconstructWithAliases(ops[op_idx], worker_ctx, aliases).release());
		pipeline->sink = ReconstructWithAliases(ops[pd.op_count - 1], worker_ctx, aliases).release();

		out.push_back(std::move(pipeline));
	}
}

void
StoreSharedPayloadOnDescriptor(const PhysicalOperator *op, dsa_pointer payload_dp)
{
	if (op == nullptr)
		return;

	/*
	 * Fix A2: fan out the payload pointer to EVERY DSA OpDescriptor slot this
	 * operator was attached to. The same C++ instance can appear in multiple
	 * pipelines (e.g. HashAgg as P_producer.sink and P_consumer.source), and
	 * LeaderSerializePipelines allocated an independent slot per pipeline.
	 * Workers reconstruct from per-pipeline slots, so a single-slot Store
	 * leaves the other pipelines' workers reading InvalidDsaPointer.
	 * See physical_hash_aggregate.hpp AttachDescriptor for the contract.
	 */
	switch (op->type())
	{
		case PhysicalOperatorType::SEQ_SCAN:
		{
			for (OpDescriptor *desc : static_cast<const PhysicalSeqScan *>(op)->descs())
				if (desc != nullptr)
					desc->body.seq_scan.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::DELIM_SCAN:
		{
			for (OpDescriptor *desc : static_cast<const PhysicalDelimScan *>(op)->descs())
				if (desc != nullptr)
					desc->body.delim_scan.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
		{
			const auto *dummy = static_cast<const PhysicalDummyScan *>(op);
			bool stored = false;
			for (OpDescriptor *desc : dummy->descs())
				if (desc != nullptr)
				{
					desc->body.dummy_scan.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && dummy->desc() != nullptr)
				dummy->desc()->body.dummy_scan.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::VALUES_SCAN:
		{
			const auto *values = static_cast<const PhysicalValuesScan *>(op);
			bool stored = false;
			for (OpDescriptor *desc : values->descs())
				if (desc != nullptr)
				{
					desc->body.values_scan.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && values->desc() != nullptr)
				values->desc()->body.values_scan.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::HASH_AGGREGATE:
		case PhysicalOperatorType::PERFECT_HASH_AGGREGATE:
		{
			const auto &dl = static_cast<const PhysicalHashAggregate *>(op)->descs();
			for (OpDescriptor *desc : dl)
			{
				if (desc != nullptr)
				{
					if (desc->kind == OpKind::PERFECT_HASH_AGGREGATE)
						desc->body.perfect_hash_agg.shared_payload = payload_dp;
					else
						desc->body.hash_agg.shared_payload = payload_dp;
				}
			}
			break;
		}
		case PhysicalOperatorType::ORDER:
		{
			const auto *order = static_cast<const PhysicalOrder *>(op);
			bool stored = false;
			for (OpDescriptor *desc : order->descs())
				if (desc != nullptr)
				{
					desc->body.order.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && order->desc() != nullptr)
				order->desc()->body.order.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::TOP_N:
		{
			const auto *topn = static_cast<const PhysicalTopN *>(op);
			bool stored = false;
			for (OpDescriptor *desc : topn->descs())
				if (desc != nullptr)
				{
					desc->body.top_n.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && topn->desc() != nullptr)
				topn->desc()->body.top_n.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::WINDOW:
		{
			const auto *win = static_cast<const PhysicalWindow *>(op);
			bool stored = false;
			for (OpDescriptor *desc : win->descs())
				if (desc != nullptr)
				{
					desc->body.window.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && win->desc() != nullptr)
				win->desc()->body.window.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::OUTPUT:
		{
			const auto *output = static_cast<const OutputSink *>(op);
			bool stored = false;
			for (OpDescriptor *desc : output->descs())
				if (desc != nullptr)
				{
					desc->body.output.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && output->desc() != nullptr)
				output->desc()->body.output.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::HASH_JOIN_PROBE:
		{
			const auto *probe = static_cast<const PhysicalHashJoinProbe *>(op);
			bool stored = false;
			for (OpDescriptor *desc : probe->descs())
				if (desc != nullptr)
				{
					desc->body.hash_join.probe_shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && probe->desc() != nullptr)
				probe->desc()->body.hash_join.probe_shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::HASH_JOIN:
		{
			const auto *join = static_cast<const PhysicalHashJoin *>(op);
			bool stored = false;
			for (OpDescriptor *desc : join->descs())
				if (desc != nullptr)
				{
					desc->body.hash_join.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && join->desc() != nullptr)
				join->desc()->body.hash_join.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::CROSS_PRODUCT:
		{
			const auto *join = static_cast<const PhysicalCrossProduct *>(op);
			bool stored = false;
			for (OpDescriptor *desc : join->descs())
				if (desc != nullptr)
				{
					desc->body.cross_product.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && join->desc() != nullptr)
				join->desc()->body.cross_product.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::LIMIT:
		{
			const auto *limit = static_cast<const PhysicalLimit *>(op);
			bool stored = false;
			for (OpDescriptor *desc : limit->descs())
				if (desc != nullptr)
				{
					desc->body.limit.shared_payload = payload_dp;
					stored = true;
				}
			if (!stored && limit->desc() != nullptr)
				limit->desc()->body.limit.shared_payload = payload_dp;
			break;
		}
		case PhysicalOperatorType::FILTER:
		case PhysicalOperatorType::EXPAND_ROWS:
		case PhysicalOperatorType::PROJECTION:
		case PhysicalOperatorType::MATERIALIZE:
			break;
	}
}

void
ClearSharedPayloadOnDescriptor(const PhysicalOperator *op)
{
	StoreSharedPayloadOnDescriptor(op, InvalidDsaPointer);
}

dsa_pointer
LoadSharedPayloadFromDescriptor(const PhysicalOperator *op)
{
	if (op == nullptr)
		return InvalidDsaPointer;

	switch (op->type())
	{
		case PhysicalOperatorType::SEQ_SCAN:
		{
			OpDescriptor *desc = static_cast<const PhysicalSeqScan *>(op)->desc();
			return desc != nullptr ? desc->body.seq_scan.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::DELIM_SCAN:
		{
			OpDescriptor *desc = static_cast<const PhysicalDelimScan *>(op)->desc();
			return desc != nullptr ? desc->body.delim_scan.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
		{
			OpDescriptor *desc = static_cast<const PhysicalDummyScan *>(op)->desc();
			return desc != nullptr ? desc->body.dummy_scan.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::VALUES_SCAN:
		{
			OpDescriptor *desc = static_cast<const PhysicalValuesScan *>(op)->desc();
			return desc != nullptr ? desc->body.values_scan.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::HASH_AGGREGATE:
		case PhysicalOperatorType::PERFECT_HASH_AGGREGATE:
		{
			OpDescriptor *desc = static_cast<const PhysicalHashAggregate *>(op)->desc();
			dsa_pointer ret = InvalidDsaPointer;
			if (desc != nullptr)
				ret = desc->kind == OpKind::PERFECT_HASH_AGGREGATE
					? desc->body.perfect_hash_agg.shared_payload
					: desc->body.hash_agg.shared_payload;
			return ret;
		}
		case PhysicalOperatorType::ORDER:
		{
			OpDescriptor *desc = static_cast<const PhysicalOrder *>(op)->desc();
			return desc != nullptr ? desc->body.order.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::TOP_N:
		{
			OpDescriptor *desc = static_cast<const PhysicalTopN *>(op)->desc();
			return desc != nullptr ? desc->body.top_n.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::WINDOW:
		{
			OpDescriptor *desc = static_cast<const PhysicalWindow *>(op)->desc();
			return desc != nullptr ? desc->body.window.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::OUTPUT:
		{
			OpDescriptor *desc = static_cast<const OutputSink *>(op)->desc();
			return desc != nullptr ? desc->body.output.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::HASH_JOIN_PROBE:
		{
			OpDescriptor *desc = static_cast<const PhysicalHashJoinProbe *>(op)->desc();
			return desc != nullptr ? desc->body.hash_join.probe_shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::HASH_JOIN:
		{
			OpDescriptor *desc = static_cast<const PhysicalHashJoin *>(op)->desc();
			return desc != nullptr ? desc->body.hash_join.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::CROSS_PRODUCT:
		{
			OpDescriptor *desc = static_cast<const PhysicalCrossProduct *>(op)->desc();
			return desc != nullptr ? desc->body.cross_product.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::LIMIT:
		{
			OpDescriptor *desc = static_cast<const PhysicalLimit *>(op)->desc();
			return desc != nullptr ? desc->body.limit.shared_payload : InvalidDsaPointer;
		}
		case PhysicalOperatorType::FILTER:
		case PhysicalOperatorType::EXPAND_ROWS:
		case PhysicalOperatorType::PROJECTION:
		case PhysicalOperatorType::MATERIALIZE:
			return InvalidDsaPointer;
	}

	return InvalidDsaPointer;
}

const char *
OpKindName(OpKind kind) noexcept
{
	switch (kind)
	{
		case OpKind::SEQ_SCAN: return "SEQ_SCAN";
		case OpKind::DELIM_SCAN: return "DELIM_SCAN";
		case OpKind::HASH_AGGREGATE: return "HASH_AGGREGATE";
		case OpKind::PERFECT_HASH_AGGREGATE: return "PERFECT_HASH_AGGREGATE";
		case OpKind::HASH_JOIN: return "HASH_JOIN";
		case OpKind::CROSS_PRODUCT: return "CROSS_PRODUCT";
		case OpKind::ORDER: return "ORDER";
		case OpKind::TOP_N: return "TOP_N";
		case OpKind::OUTPUT: return "OUTPUT";
		case OpKind::FILTER: return "FILTER";
		case OpKind::LIMIT: return "LIMIT";
		case OpKind::EXPAND_ROWS: return "EXPAND_ROWS";
		case OpKind::PROJECTION: return "PROJECTION";
		case OpKind::HASH_JOIN_PROBE: return "HASH_JOIN_PROBE";
		case OpKind::MATERIALIZE: return "MATERIALIZE";
		case OpKind::WINDOW: return "WINDOW";
		case OpKind::DUMMY_SCAN: return "DUMMY_SCAN";
		case OpKind::VALUES_SCAN: return "VALUES_SCAN";
	}
	return "UNKNOWN";
}

OpDescriptor *
GetOperatorDescriptor(const PhysicalOperator *op)
{
	if (op == nullptr)
		return nullptr;
	switch (op->type())
	{
		case PhysicalOperatorType::SEQ_SCAN:
			return static_cast<const PhysicalSeqScan *>(op)->desc();
		case PhysicalOperatorType::DELIM_SCAN:
			return static_cast<const PhysicalDelimScan *>(op)->desc();
		case PhysicalOperatorType::DUMMY_SCAN:
			return static_cast<const PhysicalDummyScan *>(op)->desc();
		case PhysicalOperatorType::VALUES_SCAN:
			return static_cast<const PhysicalValuesScan *>(op)->desc();
		case PhysicalOperatorType::HASH_AGGREGATE:
		case PhysicalOperatorType::PERFECT_HASH_AGGREGATE:
			return static_cast<const PhysicalHashAggregate *>(op)->desc();
		case PhysicalOperatorType::ORDER:
			return static_cast<const PhysicalOrder *>(op)->desc();
		case PhysicalOperatorType::TOP_N:
			return static_cast<const PhysicalTopN *>(op)->desc();
		case PhysicalOperatorType::WINDOW:
			return static_cast<const PhysicalWindow *>(op)->desc();
		case PhysicalOperatorType::OUTPUT:
			return static_cast<const OutputSink *>(op)->desc();
		case PhysicalOperatorType::HASH_JOIN_PROBE:
			return static_cast<const PhysicalHashJoinProbe *>(op)->desc();
		case PhysicalOperatorType::HASH_JOIN:
			return static_cast<const PhysicalHashJoin *>(op)->desc();
		case PhysicalOperatorType::CROSS_PRODUCT:
			return static_cast<const PhysicalCrossProduct *>(op)->desc();
		case PhysicalOperatorType::LIMIT:
			return static_cast<const PhysicalLimit *>(op)->desc();
		case PhysicalOperatorType::EXPAND_ROWS:
			return static_cast<const PhysicalExpandRows *>(op)->desc();
		case PhysicalOperatorType::FILTER:
			return static_cast<const PhysicalFilter *>(op)->desc();
		case PhysicalOperatorType::PROJECTION:
			return static_cast<const PhysicalProjection *>(op)->desc();
		case PhysicalOperatorType::MATERIALIZE:
			return static_cast<const PhysicalMaterialize *>(op)->desc();
	}
	return nullptr;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
