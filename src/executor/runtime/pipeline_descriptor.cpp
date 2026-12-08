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
EmitHashAgg(const PhysicalHashAggregate &op,
            OpDescriptor &out,
            yaap::core::CompiledPlanArenaBuilder &arena)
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
	body.group_keys = arena.AppendSlice(op.group_keys().data(), op.group_keys().size());
	body.agg_funcs = arena.AppendSlice(op.agg_funcs().data(), op.agg_funcs().size());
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
EmitFilter(const PhysicalFilter &op,
           OpDescriptor &out,
           yaap::core::CompiledPlanArenaBuilder &arena)
{
	out.kind = OpKind::FILTER;
	out.n_children = 0;
	out.body.filter.input_schema = op.input_schema_dp();
	out.body.filter.program = arena.PackExprProgram(op.program());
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
EmitProjection(const PhysicalProjection &op,
               OpDescriptor &out,
               yaap::core::CompiledPlanArenaBuilder &arena)
{
	out.kind = OpKind::PROJECTION;
	out.n_children = 0;
	out.body.project.input_schema = op.input_schema_dp();
	out.body.project.output_schema = op.output_schema_dp();
	out.body.project.program = arena.PackExprProgram(op.program());
}

static void
EmitHashJoin(const PhysicalHashJoin &op, OpDescriptor &out, bool has_partition_probe)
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
	out.body.hash_join.has_partition_probe = has_partition_probe ? 1 : 0;
	out.body.hash_join._pad0 = 0;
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
	EmitHashJoin(op.join(), out, true);
	out.kind = OpKind::HASH_JOIN_PROBE;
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
ReconstructOp(const OpDescriptor &op,
              const void *plan_image_base,
              uint32_t plan_image_bytes,
              ExecCtx &ctx)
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
			if (!body.group_keys.empty())
			{
				const uint16_t *keys = body.group_keys.Resolve(plan_image_base, plan_image_bytes);
				group_keys.assign(keys, keys + body.group_keys.count);
			}

			PgVector<AggFuncDesc> agg_funcs;
			if (!body.agg_funcs.empty())
			{
				const AggFuncDesc *aggs = body.agg_funcs.Resolve(plan_image_base, plan_image_bytes);
				agg_funcs.assign(aggs, aggs + body.agg_funcs.count);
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
				yaap::core::CompiledPlanArenaBuilder::UnpackExprProgram(
					plan_image_base, plan_image_bytes, op.body.filter.program),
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
				yaap::core::CompiledPlanArenaBuilder::UnpackExprProgram(
					plan_image_base, plan_image_bytes, op.body.project.program),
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

static bool
OperatorNeedsSharedChannel(PhysicalOperatorType type) noexcept
{
	switch (type)
	{
		case PhysicalOperatorType::FILTER:
		case PhysicalOperatorType::EXPAND_ROWS:
		case PhysicalOperatorType::PROJECTION:
			return false;
		default:
			return true;
	}
}

static dsa_pointer
InitialSharedPayloadDp(const PhysicalOperator *op) noexcept
{
	if (op == nullptr)
		return InvalidDsaPointer;
	switch (op->type())
	{
		case PhysicalOperatorType::SEQ_SCAN:
			return static_cast<const PhysicalSeqScan *>(op)->shared_payload_dp();
		case PhysicalOperatorType::DELIM_SCAN:
			return static_cast<const PhysicalDelimScan *>(op)->shared_payload_dp();
		case PhysicalOperatorType::DUMMY_SCAN:
			return static_cast<const PhysicalDummyScan *>(op)->shared_payload_dp();
		case PhysicalOperatorType::VALUES_SCAN:
			return static_cast<const PhysicalValuesScan *>(op)->shared_payload_dp();
		case PhysicalOperatorType::MATERIALIZE:
			return static_cast<const PhysicalMaterialize *>(op)->payload_dp;
		case PhysicalOperatorType::HASH_AGGREGATE:
		case PhysicalOperatorType::PERFECT_HASH_AGGREGATE:
			return static_cast<const PhysicalHashAggregate *>(op)->shared_payload_dp();
		case PhysicalOperatorType::ORDER:
			return static_cast<const PhysicalOrder *>(op)->shared_payload_dp();
		case PhysicalOperatorType::TOP_N:
			return static_cast<const PhysicalTopN *>(op)->shared_payload_dp();
		case PhysicalOperatorType::WINDOW:
			return static_cast<const PhysicalWindow *>(op)->shared_payload_dp();
		case PhysicalOperatorType::OUTPUT:
			return static_cast<const OutputSink *>(op)->shared_payload_dp();
		case PhysicalOperatorType::HASH_JOIN:
			return static_cast<const PhysicalHashJoin *>(op)->shared_payload_dp();
		case PhysicalOperatorType::CROSS_PRODUCT:
			return static_cast<const PhysicalCrossProduct *>(op)->shared_payload_dp();
		case PhysicalOperatorType::LIMIT:
			return static_cast<const PhysicalLimit *>(op)->shared_payload_dp();
		default:
			return InvalidDsaPointer;
	}
}

static void
BindChannelsForReconstructedOp(PhysicalOperator &op,
                               const OpDescriptor &desc,
                               SharedChannelState *channels,
                               uint32_t num_channels)
{
	SharedChannelState *primary = (channels != nullptr && desc.shared_channel_id < num_channels)
		? &channels[desc.shared_channel_id]
		: nullptr;
	SharedChannelState *secondary = (channels != nullptr && desc.secondary_channel_id < num_channels)
		? &channels[desc.secondary_channel_id]
		: nullptr;
	op.BindSharedChannels(primary, secondary);
	if (desc.kind == OpKind::HASH_JOIN_PROBE)
		static_cast<PhysicalHashJoinProbe &>(op).join().BindSharedChannels(primary, nullptr);
}

}  /* namespace */

dsa_pointer
SerializeTupleDataLayout(const TupleDataLayout &layout, dsa_area *dsa)
{
	dsa_pointer layout_dp = dsa_allocate0(dsa, sizeof(TupleDataLayout));
	std::memcpy(dsa_get_address(dsa, layout_dp), &layout, sizeof(TupleDataLayout));
	return layout_dp;
}

yaap::core::FrozenCompiledPlan
CompilePlanImage(MetaPipelineBundle &bundle, dsa_area *dsa)
{
	if (bundle.pipelines.empty())
		return yaap::core::FrozenCompiledPlan{};

	const size_t pipeline_count = bundle.pipelines.size();
	PgUnorderedMap<const PhysicalOperator *, OperatorId> operator_ids;
	PgUnorderedMap<const PhysicalOperator *, SharedChannelId> channel_ids;
	PgUnorderedMap<const PhysicalHashJoin *, bool> join_has_probe;
	PgVector<SharedChannelSpec> channel_specs;

	auto get_operator_id = [&](const PhysicalOperator *op) -> OperatorId {
		return operator_ids.emplace(op, static_cast<OperatorId>(operator_ids.size())).first->second;
	};
	auto get_channel_id = [&](const PhysicalOperator *op, bool is_probe_secondary) -> SharedChannelId {
		if (!is_probe_secondary && !OperatorNeedsSharedChannel(op->type()))
			return kInvalidRuntimeId;
		auto it = channel_ids.find(op);
		if (it != channel_ids.end())
			return it->second;
		const SharedChannelId cid = static_cast<SharedChannelId>(channel_specs.size());
		channel_ids.emplace(op, cid);
		SharedChannelSpec spec{};
		spec.owner_operator_id = get_operator_id(op);
		spec.producer_stage_id = kInvalidRuntimeId;
		spec.last_consumer_stage_id = kInvalidRuntimeId;
		spec._pad0 = 0;
		spec.initial_payload_dp = is_probe_secondary ? InvalidDsaPointer : InitialSharedPayloadDp(op);
		channel_specs.push_back(spec);
		return cid;
	};

	/* Pass 1: count stages and assign orthogonal OperatorId / SharedChannelId. */
	uint32_t total_stages = 0;
	for (const auto &pipeline_uptr : bundle.pipelines)
	{
		const Pipeline &pipeline = *pipeline_uptr;
		auto register_op = [&](const PhysicalOperator *op) {
			(void) get_operator_id(op);
			if (op->type() == PhysicalOperatorType::HASH_JOIN_PROBE)
			{
				const auto &join = static_cast<const PhysicalHashJoinProbe *>(op)->join();
				join_has_probe[&join] = true;
				(void) get_channel_id(&join, false);
				(void) get_channel_id(op, true);
			}
			else
			{
				(void) get_channel_id(op, false);
			}
		};
		register_op(pipeline.source);
		for (const PhysicalOperator *mid : pipeline.ops)
			register_op(mid);
		register_op(pipeline.sink);
		total_stages += static_cast<uint32_t>(2 + pipeline.ops.size());
	}

	yaap::core::CompiledPlanArenaBuilder arena;
	(void) arena.ReserveHeader<CompiledPlanHeader>();
	const auto pipelines_slice = arena.AllocateSlice<PipelineSpec>(pipeline_count);
	const auto stages_slice = arena.AllocateSlice<OpDescriptor>(total_stages);
	const auto channels_slice = arena.AllocateSlice<SharedChannelSpec>(channel_specs.size());

	/* Pass 2: emit immutable OpDescriptor stages into the relocatable arena. */
	StageId next_stage_id = 0;
	auto emit_stage_into_arena = [&](PhysicalOperator *op,
	                                 bool is_source_stage,
	                                 bool is_sink_stage) -> StageId {
		const StageId sid = next_stage_id++;
		OpDescriptor desc{};
		desc.operator_id = get_operator_id(op);
		desc.stage_id = sid;
		desc.shared_channel_id = kInvalidRuntimeId;
		desc.secondary_channel_id = kInvalidRuntimeId;

		if (op->type() == PhysicalOperatorType::HASH_JOIN_PROBE)
		{
			auto &probe = static_cast<PhysicalHashJoinProbe &>(*op);
			desc.shared_channel_id = get_channel_id(&probe.join(), false);
			desc.secondary_channel_id = get_channel_id(op, true);
			channel_specs[desc.shared_channel_id].last_consumer_stage_id = sid;
			if (channel_specs[desc.secondary_channel_id].producer_stage_id == kInvalidRuntimeId)
				channel_specs[desc.secondary_channel_id].producer_stage_id = sid;
			channel_specs[desc.secondary_channel_id].last_consumer_stage_id = sid;
		}
		else
		{
			desc.shared_channel_id = get_channel_id(op, false);
			if (desc.shared_channel_id < channel_specs.size())
			{
				SharedChannelSpec &ch = channel_specs[desc.shared_channel_id];
				if (is_sink_stage || ch.producer_stage_id == kInvalidRuntimeId)
					ch.producer_stage_id = sid;
				if (!is_sink_stage)
					ch.last_consumer_stage_id = sid;
			}
		}

		switch (op->type())
		{
			case PhysicalOperatorType::MATERIALIZE:
			{
				const auto &mat = static_cast<const PhysicalMaterialize &>(*op);
				EmitMaterialize(mat, desc);
				if (is_source_stage && dsa != nullptr && DsaPointerIsValid(mat.payload_dp))
				{
					auto *shared = static_cast<MaterializeShared *>(
						dsa_get_address(dsa, mat.payload_dp));
					pg_atomic_fetch_add_u32(&shared->remaining_consumers, 1);
				}
				break;
			}
			case PhysicalOperatorType::SEQ_SCAN:
				EmitSeqScan(static_cast<const PhysicalSeqScan &>(*op), desc);
				break;
			case PhysicalOperatorType::DELIM_SCAN:
				EmitDelimScan(static_cast<const PhysicalDelimScan &>(*op), desc);
				break;
			case PhysicalOperatorType::DUMMY_SCAN:
				EmitDummyScan(static_cast<const PhysicalDummyScan &>(*op), desc);
				break;
			case PhysicalOperatorType::VALUES_SCAN:
				EmitValuesScan(static_cast<const PhysicalValuesScan &>(*op), desc);
				break;
			case PhysicalOperatorType::HASH_AGGREGATE:
			case PhysicalOperatorType::PERFECT_HASH_AGGREGATE:
				EmitHashAgg(static_cast<const PhysicalHashAggregate &>(*op), desc, arena);
				break;
			case PhysicalOperatorType::ORDER:
				EmitOrder(static_cast<const PhysicalOrder &>(*op), desc, dsa);
				break;
			case PhysicalOperatorType::TOP_N:
				EmitTopN(static_cast<const PhysicalTopN &>(*op), desc);
				break;
			case PhysicalOperatorType::WINDOW:
				EmitWindow(static_cast<const PhysicalWindow &>(*op), desc);
				break;
			case PhysicalOperatorType::OUTPUT:
				EmitOutput(static_cast<const OutputSink &>(*op), desc);
				break;
			case PhysicalOperatorType::FILTER:
				EmitFilter(static_cast<const PhysicalFilter &>(*op), desc, arena);
				break;
			case PhysicalOperatorType::LIMIT:
				EmitLimit(static_cast<const PhysicalLimit &>(*op), desc);
				break;
			case PhysicalOperatorType::EXPAND_ROWS:
				EmitExpandRows(static_cast<const PhysicalExpandRows &>(*op), desc);
				break;
			case PhysicalOperatorType::PROJECTION:
				EmitProjection(static_cast<const PhysicalProjection &>(*op), desc, arena);
				break;
			case PhysicalOperatorType::HASH_JOIN_PROBE:
				EmitHashJoinProbe(static_cast<const PhysicalHashJoinProbe &>(*op), desc);
				break;
			case PhysicalOperatorType::HASH_JOIN:
			{
				const auto &hj = static_cast<const PhysicalHashJoin &>(*op);
				EmitHashJoin(hj, desc, join_has_probe.find(&hj) != join_has_probe.end());
				break;
			}
			case PhysicalOperatorType::CROSS_PRODUCT:
				EmitCrossProduct(static_cast<const PhysicalCrossProduct &>(*op), desc);
				break;
			default:
				elog(ERROR, "pg_yaap: unsupported operator type %u in CompilePlanImage",
				     static_cast<unsigned>(op->type()));
		}

		/* Arena buffer may reallocate during Emit*, so write back via fresh pointer. */
		arena.MutableSlicePtr(stages_slice)[sid] = desc;
		return sid;
	};

	for (const auto &pipeline_uptr : bundle.pipelines)
	{
		const Pipeline &pipeline = *pipeline_uptr;
		const uint32_t stage_offset = next_stage_id;
		(void) emit_stage_into_arena(pipeline.source, true, false);
		for (PhysicalOperator *mid : pipeline.ops)
			(void) emit_stage_into_arena(mid, false, false);
		(void) emit_stage_into_arena(pipeline.sink, false, true);
		const uint32_t stage_count = next_stage_id - stage_offset;

		PipelineSpec pspec{};
		pspec.pipeline_id = pipeline.id;
		pspec.stage_offset = stage_offset;
		pspec.stage_count = stage_count;
		pspec._pad0 = 0;
		arena.MutableSlicePtr(pipelines_slice)[pipeline.id] = pspec;
	}

	if (!channel_specs.empty())
		std::memcpy(arena.MutableSlicePtr(channels_slice),
		            channel_specs.data(),
		            channel_specs.size() * sizeof(SharedChannelSpec));

	const uint32_t final_total_bytes = static_cast<uint32_t>(
		yaap::core::AlignedByteBuffer::AlignUp(
			arena.CurrentBytes(), yaap::core::kCompiledPlanAlignment));
	auto *hdr = arena.MutableHeader<CompiledPlanHeader>();
	hdr->magic = yaap::core::kCompiledPlanMagic;
	hdr->binary_abi_tag = kCompiledPlanBinaryAbiTag;
	hdr->total_bytes = final_total_bytes;
	hdr->max_alignment = static_cast<uint32_t>(yaap::core::kCompiledPlanAlignment);
	hdr->num_pipelines = static_cast<uint32_t>(pipeline_count);
	hdr->num_operators = static_cast<uint32_t>(operator_ids.size());
	hdr->num_stages = total_stages;
	hdr->num_shared_channels = static_cast<uint32_t>(channel_specs.size());
	hdr->pipelines = pipelines_slice;
	hdr->stages = stages_slice;
	hdr->channels = channels_slice;

	yaap::core::FrozenCompiledPlan frozen = arena.Freeze();
	Assert(frozen.size() == final_total_bytes);
	return frozen;
}

const void *
PublishPlanImage(const yaap::core::FrozenCompiledPlan &plan,
                 dsa_area *dsa,
                 PipelineSharedControl *ctl,
                 bool publish_to_dsa)
{
	if (ctl == nullptr)
		return nullptr;
	ctl->plan_image_root = InvalidDsaPointer;
	ctl->plan_image_bytes = 0;
	ctl->plan_image_align_pad = 0;
	ctl->num_pipelines = 0;
	ctl->stage_slots_root = InvalidDsaPointer;
	ctl->num_stages = 0;
	ctl->shared_channels_root = InvalidDsaPointer;
	ctl->num_shared_channels = 0;

	if (plan.empty())
		return nullptr;

	const auto *hdr = plan.Header<CompiledPlanHeader>();
	if (hdr == nullptr || hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->total_bytes != plan.size())
		elog(ERROR, "pg_yaap: invalid CompiledPlanHeader during PublishPlanImage");

	const PipelineSpec *pipelines = hdr->pipelines.Resolve(plan.data(), plan.size());
	const OpDescriptor *stages = hdr->stages.Resolve(plan.data(), plan.size());
	const SharedChannelSpec *ch_specs = hdr->channels.Resolve(plan.data(), plan.size());

	dsa_pointer stage_slots_dp = (hdr->num_stages > 0)
		? dsa_allocate0(dsa, sizeof(StageExecSlot) * hdr->num_stages)
		: InvalidDsaPointer;
	auto *stage_slots = DsaPointerIsValid(stage_slots_dp)
		? static_cast<StageExecSlot *>(dsa_get_address(dsa, stage_slots_dp))
		: nullptr;
	if (stage_slots != nullptr && pipelines != nullptr && stages != nullptr)
	{
		for (uint32_t p = 0; p < hdr->num_pipelines; ++p)
		{
			const PipelineSpec &ps = pipelines[p];
			for (uint32_t i = 0; i < ps.stage_count; ++i)
			{
				const StageId sid = ps.stage_offset + i;
				stage_slots[sid].operator_id = stages[sid].operator_id;
				stage_slots[sid].pipeline_id = ps.pipeline_id;
				pg_atomic_init_u64(&stage_slots[sid].stats.rows_out, 0);
				pg_atomic_init_u64(&stage_slots[sid].stats.elapsed_ns, 0);
				pg_atomic_init_u64(&stage_slots[sid].stats.calls, 0);
			}
		}
	}

	dsa_pointer channels_dp = (hdr->num_shared_channels > 0)
		? dsa_allocate0(dsa, sizeof(SharedChannelState) * hdr->num_shared_channels)
		: InvalidDsaPointer;
	auto *channels = DsaPointerIsValid(channels_dp)
		? static_cast<SharedChannelState *>(dsa_get_address(dsa, channels_dp))
		: nullptr;
	if (channels != nullptr && ch_specs != nullptr)
	{
		for (uint32_t c = 0; c < hdr->num_shared_channels; ++c)
		{
			channels[c].owner_operator_id = ch_specs[c].owner_operator_id;
			channels[c].producer_stage_id = ch_specs[c].producer_stage_id;
			channels[c].last_consumer_stage_id = ch_specs[c].last_consumer_stage_id;
			channels[c]._pad0 = 0;
			pg_atomic_init_u64(&channels[c].payload_dp,
			                   static_cast<uint64>(ch_specs[c].initial_payload_dp));
		}
	}

	ctl->num_pipelines = static_cast<int32>(hdr->num_pipelines);
	ctl->plan_image_bytes = plan.size();
	ctl->stage_slots_root = stage_slots_dp;
	ctl->num_stages = hdr->num_stages;
	ctl->shared_channels_root = channels_dp;
	ctl->num_shared_channels = hdr->num_shared_channels;

	if (!publish_to_dsa)
		return plan.data();

	/* Single 64B-aligned DSA allocation + memcpy for parallel workers. */
	const size_t alloc_bytes = static_cast<size_t>(plan.size()) + yaap::core::kCompiledPlanAlignment;
	dsa_pointer raw_dp = dsa_allocate(dsa, alloc_bytes);
	auto *raw_ptr = static_cast<uint8_t *>(dsa_get_address(dsa, raw_dp));
	const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_ptr);
	const uint32_t pad = static_cast<uint32_t>(
		(yaap::core::kCompiledPlanAlignment - (raw_addr % yaap::core::kCompiledPlanAlignment)) %
		yaap::core::kCompiledPlanAlignment);
	uint8_t *aligned_dst = raw_ptr + pad;
	std::memcpy(aligned_dst, plan.data(), plan.size());

	ctl->plan_image_root = raw_dp;
	ctl->plan_image_align_pad = pad;
	return aligned_dst;
}

const void *
ResolvePlanImageBase(dsa_area *dsa, const PipelineSharedControl *ctl)
{
	if (dsa == nullptr || ctl == nullptr || !DsaPointerIsValid(ctl->plan_image_root))
		return nullptr;
	const auto *raw_ptr = static_cast<const uint8_t *>(dsa_get_address(dsa, ctl->plan_image_root));
	return raw_ptr != nullptr ? (raw_ptr + ctl->plan_image_align_pad) : nullptr;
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
FreePublishedPlanImage(dsa_area *dsa,
                       const void *local_plan_image,
                       uint32_t local_plan_bytes,
                       PipelineSharedControl *ctl)
{
	if (dsa == nullptr || ctl == nullptr)
		return;

	const dsa_pointer plan_image_root = ctl->plan_image_root;
	const uint32 plan_image_bytes = ctl->plan_image_bytes;
	const uint32 plan_image_pad = ctl->plan_image_align_pad;
	const dsa_pointer stage_slots_root = ctl->stage_slots_root;
	const dsa_pointer channels_root = ctl->shared_channels_root;
	const uint32 num_channels = ctl->num_shared_channels;

	const void *img_base = local_plan_image;
	uint32_t img_bytes = local_plan_bytes;
	if (img_base == nullptr && DsaPointerIsValid(plan_image_root))
	{
		const auto *raw_ptr = static_cast<const uint8_t *>(dsa_get_address(dsa, plan_image_root));
		if (raw_ptr != nullptr)
		{
			img_base = raw_ptr + plan_image_pad;
			img_bytes = plan_image_bytes;
		}
	}

	ctl->plan_image_root = InvalidDsaPointer;
	ctl->plan_image_bytes = 0;
	ctl->plan_image_align_pad = 0;
	ctl->num_pipelines = 0;
	ctl->stage_slots_root = InvalidDsaPointer;
	ctl->num_stages = 0;
	ctl->shared_channels_root = InvalidDsaPointer;
	ctl->num_shared_channels = 0;

	std::unordered_set<dsa_pointer> to_free;
	auto mark = [&](dsa_pointer dp) {
		if (DsaPointerIsValid(dp))
			to_free.insert(dp);
	};

	auto *channels = DsaPointerIsValid(channels_root)
		? static_cast<SharedChannelState *>(dsa_get_address(dsa, channels_root))
		: nullptr;
	auto resolve_channel_dp = [&](SharedChannelId cid) -> dsa_pointer {
		if (channels == nullptr || cid >= num_channels)
			return InvalidDsaPointer;
		return static_cast<dsa_pointer>(pg_atomic_read_u64(&channels[cid].payload_dp));
	};

	if (img_base != nullptr && img_bytes >= sizeof(CompiledPlanHeader))
	{
		const auto *hdr = static_cast<const CompiledPlanHeader *>(img_base);
		if (hdr->magic == yaap::core::kCompiledPlanMagic && hdr->total_bytes <= img_bytes)
		{
			const OpDescriptor *stages = hdr->stages.Resolve(img_base, img_bytes);
			if (stages != nullptr)
			{
				for (uint32_t s_idx = 0; s_idx < hdr->num_stages; ++s_idx)
				{
					const OpDescriptor &d = stages[s_idx];
					switch (d.kind)
					{
						case OpKind::SEQ_SCAN:
						{
							const auto &s = d.body.seq_scan;
							mark(s.input_schema);
							mark(s.output_schema);
							mark(s.filter_inputs);
							mark(s.shared_payload);
							mark(resolve_channel_dp(d.shared_channel_id));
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
							mark(resolve_channel_dp(d.shared_channel_id));
							break;
						case OpKind::VALUES_SCAN:
							mark(d.body.values_scan.output_schema);
							mark(d.body.values_scan.layout);
							mark(d.body.values_scan.tdc);
							mark(d.body.values_scan.shared_payload);
							mark(resolve_channel_dp(d.shared_channel_id));
							break;
						case OpKind::HASH_AGGREGATE:
						case OpKind::PERFECT_HASH_AGGREGATE:
						{
							const auto &h = (d.kind == OpKind::PERFECT_HASH_AGGREGATE)
								? d.body.perfect_hash_agg
								: d.body.hash_agg;
							mark(h.layout);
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
							dsa_pointer sp_dp = resolve_channel_dp(d.shared_channel_id);
							if (!DsaPointerIsValid(sp_dp))
								sp_dp = t.shared_payload;
							if (DsaPointerIsValid(sp_dp))
							{
								const auto *sp = static_cast<const TopNSharedPayload *>(
									dsa_get_address(dsa, sp_dp));
								if (sp != nullptr)
								{
									mark(sp->tdc_dp);
									mark(sp->sort_indices_dp);
								}
								mark(sp_dp);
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
							break;
						case OpKind::EXPAND_ROWS:
							mark(d.body.expand_rows.schema);
							break;
						case OpKind::PROJECTION:
							mark(d.body.project.input_schema);
							mark(d.body.project.output_schema);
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
		}
	}

	mark(plan_image_root);
	mark(stage_slots_root);
	mark(channels_root);

	for (dsa_pointer dp : to_free)
		dsa_free(dsa, dp);
}

void
AttachOperatorKernels(const void *plan_image_base,
                      uint32_t plan_image_bytes,
                      PipelineSharedControl *ctl,
                      ExecCtx &exec_ctx,
                      PgVector<std::unique_ptr<Pipeline>> &out)
{
	if (plan_image_base == nullptr || plan_image_bytes < sizeof(CompiledPlanHeader) || ctl == nullptr)
		return;
	if (reinterpret_cast<uintptr_t>(plan_image_base) % yaap::core::kCompiledPlanAlignment != 0)
		elog(ERROR, "pg_yaap: CompiledPlanImage base is not 64-byte aligned");

	const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_image_base);
	if (hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->max_alignment != yaap::core::kCompiledPlanAlignment ||
	    hdr->total_bytes != plan_image_bytes)
		elog(ERROR, "pg_yaap: CompiledPlanImage header validation failed");
	if (hdr->num_pipelines == 0)
		return;

	const PipelineSpec *pipelines = hdr->pipelines.Resolve(plan_image_base, plan_image_bytes);
	const OpDescriptor *stages = hdr->stages.Resolve(plan_image_base, plan_image_bytes);
	if (pipelines == nullptr || stages == nullptr)
		elog(ERROR, "pg_yaap: CompiledPlanImage missing pipelines or stages slice");

	auto *channels = DsaPointerIsValid(ctl->shared_channels_root)
		? static_cast<SharedChannelState *>(dsa_get_address(exec_ctx.dsa, ctl->shared_channels_root))
		: nullptr;
	const uint32_t num_channels = ctl->num_shared_channels;

	auto attach_stage = [&](const OpDescriptor &desc) -> PhysicalOperator * {
		auto op = ReconstructOp(desc, plan_image_base, plan_image_bytes, exec_ctx);
		BindChannelsForReconstructedOp(*op, desc, channels, num_channels);
		return op.release();
	};

	for (uint32_t idx = 0; idx < hdr->num_pipelines; ++idx)
	{
		const PipelineSpec &ps = pipelines[idx];
		if (ps.stage_count < 2 || ps.stage_offset + ps.stage_count > hdr->num_stages)
			elog(ERROR, "pg_yaap: invalid PipelineSpec stage bounds");

		auto pipeline = std::make_unique<Pipeline>();
		pipeline->id = static_cast<PipelineId>(ps.pipeline_id);
		pipeline->source = attach_stage(stages[ps.stage_offset]);
		for (uint32_t i = 1; i + 1 < ps.stage_count; ++i)
			pipeline->ops.push_back(attach_stage(stages[ps.stage_offset + i]));
		pipeline->sink = attach_stage(stages[ps.stage_offset + ps.stage_count - 1]);
		out.push_back(std::move(pipeline));
	}
}

void
StoreSharedPayloadOnDescriptor(const PhysicalOperator *op, dsa_pointer payload_dp)
{
	if (op == nullptr)
		return;

	SharedChannelState *ch = (op->type() == PhysicalOperatorType::HASH_JOIN_PROBE)
		? op->secondary_channel()
		: op->shared_channel();
	if (ch != nullptr)
		pg_atomic_write_membarrier_u64(&ch->payload_dp, static_cast<uint64>(payload_dp));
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

	SharedChannelState *ch = (op->type() == PhysicalOperatorType::HASH_JOIN_PROBE)
		? op->secondary_channel()
		: op->shared_channel();
	if (ch == nullptr)
		return InvalidDsaPointer;
	return static_cast<dsa_pointer>(pg_atomic_read_membarrier_u64(&ch->payload_dp));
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
