/*-------------------------------------------------------------------------
 *
 * plan_publication.cpp
 *	  Cross-process CompiledPlanImage DSA publication, evaluated runtime
 *	  parameter DSA table publication, and SharedChannelState helpers
 *	  (independent of operators/ and PostgreSQL lock-manager / EState).
 *
 *-------------------------------------------------------------------------
 */

extern "C" {
#include "postgres.h"
#include "storage/dsm.h"
#include "storage/shm_toc.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cstring>
#include <string>

#include "common/memory.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/operator_factory.hpp"
#include "runtime/plan_publication.hpp"
#include "types/decimal.hpp"

namespace pg_yaap::pipeline {

dsa_pointer
SerializeTupleDataLayout(const TupleDataLayoutSpec &spec, dsa_area *dsa)
{
	const uint32_t bytes = TupleDataLayoutSerializedBytes(spec);
	dsa_pointer layout_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(dsa, bytes);
	});
	TupleDataLayoutSerializeTo(spec, dsa_get_address(dsa, layout_dp), bytes);
	return layout_dp;
}

dsa_pointer
CloneTupleDataLayoutInDsa(const TupleDataLayout *src, dsa_area *dsa)
{
	if (src == nullptr || src->total_bytes < offsetof(TupleDataLayout, columns))
		YAAP_ERROR("pg_yaap: CloneTupleDataLayoutInDsa invalid source layout");
	dsa_pointer layout_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(dsa, src->total_bytes);
	});
	std::memcpy(dsa_get_address(dsa, layout_dp), src, src->total_bytes);
	return layout_dp;
}

bool
PublishEvaluatedRuntimeParams(PgYaapQueryState *state,
                              const yaap::core::RuntimeParamSpec *specs,
                              const yaap::core::Value *values,
                              size_t count)
{
	if (state == nullptr || state->runtime_dsa == nullptr || state->runtime_dsm == nullptr)
		return count == 0;

	PipelineSharedControl *control = yaap::postgres::InvokePgKernelCall([&]() -> PipelineSharedControl * {
		shm_toc *toc = shm_toc_attach(
			PIPELINE_DSM_MAGIC, dsm_segment_address(state->runtime_dsm));
		if (toc == nullptr)
			return nullptr;
		return static_cast<PipelineSharedControl *>(
			shm_toc_lookup(toc, PIPELINE_DSM_KEY_CONTROL, true));
	});
	if (control == nullptr)
		return count == 0;

	if (DsaPointerIsValid(control->runtime_params_root))
	{
		const dsa_pointer old_params_dp = control->runtime_params_root;
		control->runtime_params_root = InvalidDsaPointer;
		yaap::postgres::InvokePgKernelCall([&]() {
			dsa_free(state->runtime_dsa, old_params_dp);
		});
	}
	control->num_runtime_params = 0;
	if (DsaPointerIsValid(control->runtime_param_str_root))
	{
		const dsa_pointer old_str_dp = control->runtime_param_str_root;
		control->runtime_param_str_root = InvalidDsaPointer;
		yaap::postgres::InvokePgKernelCall([&]() {
			dsa_free(state->runtime_dsa, old_str_dp);
		});
	}
	control->runtime_param_str_bytes = 0;

	if (count == 0)
		return true;
	if (specs == nullptr || values == nullptr)
		return false;

	PgVector<yaap::core::RuntimeParamEntry> entries(count);
	PgVector<char> str_blob;

	for (size_t i = 0; i < count; ++i)
	{
		const auto &spec = specs[i];
		const auto &val = values[i];

		yaap::core::RuntimeParamEntry ent{};
		const yaap::core::PhysicalType bank = spec.target_type.StoragePhysicalType();
		ent.bank_type = bank;
		if (val.IsNull())
		{
			ent.is_null = 1;
			entries[i] = ent;
			continue;
		}

		ent.is_null = 0;
		if (spec.target_type.id == yaap::core::LogicalTypeId::DECIMAL)
		{
			if (bank == yaap::core::PhysicalType::INT64)
			{
				int64_t v = 0;
				if (val.HasInt64())
					v = val.GetInt64();
				else if (val.HasInt128())
				{
					const yaap::core::NumericWideInt w = val.GetInt128();
					if (yaap::core::IsDecimalSpecial(w))
					{
						switch (yaap::core::DecimalClassify(w))
						{
							case yaap::core::DecimalSpecial::kNegInf: v = yaap::core::kDecimal64NegInfinity; break;
							case yaap::core::DecimalSpecial::kPosInf: v = yaap::core::kDecimal64Infinity; break;
							default: v = yaap::core::kDecimal64NaN; break;
						}
					}
					else if (yaap::core::DecimalFitsBank64(w))
						v = static_cast<int64_t>(yaap::core::WideIntLow64(w));
					else
						return false;
				}
				else
					return false;
				ent.val.i64 = v;
				ent.is_decimal_special = yaap::core::IsDecimalSpecial(v) ? 1 : 0;
			}
			else if (bank == yaap::core::PhysicalType::INT128)
			{
				yaap::core::NumericWideInt w{};
				if (val.HasInt128())
					w = val.GetInt128();
				else if (val.HasInt64())
					w = yaap::core::DecimalWiden(val.GetInt64());
				else
					return false;
				ent.val.i128 = w;
				ent.is_decimal_special = yaap::core::IsDecimalSpecial(w) ? 1 : 0;
			}
			else
				return false;
			entries[i] = ent;
			continue;
		}

		switch (bank)
		{
			case yaap::core::PhysicalType::INT8:
				if (!val.HasInt64())
					return false;
				ent.val.u8 = static_cast<uint8_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT16:
				if (!val.HasInt64())
					return false;
				ent.val.i16 = static_cast<int16_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT32:
				if (!val.HasInt64())
					return false;
				ent.val.i32 = static_cast<int32_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::UINT32:
				if (!val.HasInt64())
					return false;
				ent.val.u32 = static_cast<uint32_t>(val.GetInt64());
				break;
			case yaap::core::PhysicalType::INT64:
				if (!val.HasInt64())
					return false;
				ent.val.i64 = val.GetInt64();
				break;
			case yaap::core::PhysicalType::INT128:
				if (val.HasInt128())
					ent.val.i128 = val.GetInt128();
				else if (val.HasInt64())
					ent.val.i128 = yaap::core::WideIntFromInt64(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::FLOAT32:
				if (val.HasFloat64())
					ent.val.f32 = static_cast<float>(val.GetFloat64());
				else if (val.HasInt64())
					ent.val.f32 = static_cast<float>(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::FLOAT64:
				if (val.HasFloat64())
					ent.val.f64 = val.GetFloat64();
				else if (val.HasInt64())
					ent.val.f64 = static_cast<double>(val.GetInt64());
				else
					return false;
				break;
			case yaap::core::PhysicalType::STRING:
			{
				if (!val.HasRawBytes())
					return false;
				const std::string &bytes = val.GetRawBytes();
				if (str_blob.size() + bytes.size() > UINT32_MAX)
					return false;
				ent.str_offset = static_cast<uint32_t>(str_blob.size());
				ent.str_len = static_cast<uint32_t>(bytes.size());
				if (!bytes.empty())
					str_blob.insert(str_blob.end(), bytes.data(), bytes.data() + bytes.size());
				break;
			}
			default:
				return false;
		}
		entries[i] = ent;
	}

	const dsa_pointer entries_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(state->runtime_dsa,
		                     sizeof(yaap::core::RuntimeParamEntry) * entries.size());
	});
	if (!DsaPointerIsValid(entries_dp))
		return false;
	std::memcpy(
		dsa_get_address(state->runtime_dsa, entries_dp),
		entries.data(),
		sizeof(yaap::core::RuntimeParamEntry) * entries.size());

	dsa_pointer str_dp = InvalidDsaPointer;
	if (!str_blob.empty())
	{
		str_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(state->runtime_dsa, str_blob.size());
		});
		if (!DsaPointerIsValid(str_dp))
		{
			yaap::postgres::InvokePgKernelCall([&]() {
				dsa_free(state->runtime_dsa, entries_dp);
			});
			return false;
		}
		std::memcpy(dsa_get_address(state->runtime_dsa, str_dp), str_blob.data(), str_blob.size());
	}

	control->runtime_params_root = entries_dp;
	control->num_runtime_params = static_cast<uint32>(entries.size());
	control->runtime_param_str_root = str_dp;
	control->runtime_param_str_bytes = static_cast<uint32>(str_blob.size());
	return true;
}

const void *
PublishPlanImage(const yaap::core::FrozenCompiledPlan &plan,
                 dsa_area *dsa,
                 PipelineSharedControl *ctl,
                 const ExternalSpoolMap *external_spools)
{
	if (ctl == nullptr)
		return nullptr;
	ctl->plan_image_root = InvalidDsaPointer;
	ctl->plan_image_aligned_dp = InvalidDsaPointer;
	ctl->plan_image_bytes = 0;
	ctl->plan_image_align_pad = 0;
	ctl->num_pipelines = 0;
	ctl->stage_slots_root = InvalidDsaPointer;
	ctl->num_stages = 0;
	ctl->shared_channels_root = InvalidDsaPointer;
	ctl->num_shared_channels = 0;
	ctl->runtime_filters_root = InvalidDsaPointer;
	ctl->num_runtime_filters = 0;

	if (plan.empty() || dsa == nullptr)
		return nullptr;

	const auto *hdr = plan.Header<CompiledPlanHeader>();
	if (hdr == nullptr || hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->total_bytes != plan.size())
		YAAP_ERROR("pg_yaap: invalid CompiledPlanHeader during PublishPlanImage");

	/* Single 64B-aligned DSA allocation + memcpy so all RelOffset/RelSlice resolve uniformly. */
	const size_t alloc_bytes = static_cast<size_t>(plan.size()) + yaap::core::kCompiledPlanAlignment;
	const dsa_pointer raw_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate(dsa, alloc_bytes);
	});
	auto *raw_ptr = static_cast<uint8_t *>(dsa_get_address(dsa, raw_dp));
	const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_ptr);
	const uint32_t pad = static_cast<uint32_t>(
		(yaap::core::kCompiledPlanAlignment - (raw_addr % yaap::core::kCompiledPlanAlignment)) %
		yaap::core::kCompiledPlanAlignment);
	uint8_t *aligned_dst = raw_ptr + pad;
	std::memcpy(aligned_dst, plan.data(), plan.size());
	const dsa_pointer aligned_dp = static_cast<dsa_pointer>(raw_dp + pad);

	const PipelineSpec *pipelines = hdr->pipelines.Resolve(aligned_dst, plan.size());
	const OpDescriptor *stages = hdr->stages.Resolve(aligned_dst, plan.size());
	const SharedChannelSpec *ch_specs = hdr->channels.Resolve(aligned_dst, plan.size());
	const RuntimeFilterSpec *rf_specs = hdr->runtime_filters.Resolve(aligned_dst, plan.size());

	dsa_pointer stage_slots_dp = (hdr->num_stages > 0)
		? yaap::postgres::InvokePgKernelCall([&]() {
			  return dsa_allocate0(dsa, sizeof(StageExecSlot) * hdr->num_stages);
		  })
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
				stage_slots[sid].aux_dp = AllocateStageAuxState(
					stages[sid].kind, /*is_source_stage=*/(i == 0), dsa);
				pg_atomic_init_u64(&stage_slots[sid].stats.rows_out, 0);
				pg_atomic_init_u64(&stage_slots[sid].stats.elapsed_ns, 0);
				pg_atomic_init_u64(&stage_slots[sid].stats.calls, 0);
			}
		}
	}

	dsa_pointer rf_root_dp = (hdr->num_runtime_filters > 0)
		? yaap::postgres::InvokePgKernelCall([&]() {
			  return dsa_allocate0(dsa, sizeof(dsa_pointer) * hdr->num_runtime_filters);
		  })
		: InvalidDsaPointer;
	auto *rf_dps = DsaPointerIsValid(rf_root_dp)
		? static_cast<dsa_pointer *>(dsa_get_address(dsa, rf_root_dp))
		: nullptr;
	if (rf_dps != nullptr && rf_specs != nullptr)
	{
		for (uint32_t f = 0; f < hdr->num_runtime_filters; ++f)
		{
			const dsa_pointer rf_dp = yaap::postgres::InvokePgKernelCall([&]() {
				return dsa_allocate_extended(
					dsa, sizeof(HashJoinRuntimeFilter), DSA_ALLOC_ZERO | DSA_ALLOC_NO_OOM);
			});
			if (DsaPointerIsValid(rf_dp))
			{
				auto *rf = static_cast<HashJoinRuntimeFilter *>(dsa_get_address(dsa, rf_dp));
				SpinLockInit(&rf->mutex);
				pg_atomic_init_u32(&rf->ready, 0);
				rf->key_phys = rf_specs[f].key_phys;
				rf->estimated_rows = rf_specs[f].estimated_rows;
				rf->min_val = INT64_MAX;
				rf->max_val = INT64_MIN;
				rf->words_dp = InvalidDsaPointer;
			}
			rf_dps[f] = rf_dp;
		}
	}

	dsa_pointer channels_dp = (hdr->num_shared_channels > 0)
		? yaap::postgres::InvokePgKernelCall([&]() {
			  return dsa_allocate0(dsa, sizeof(SharedChannelState) * hdr->num_shared_channels);
		  })
		: InvalidDsaPointer;
	auto *channels = DsaPointerIsValid(channels_dp)
		? static_cast<SharedChannelState *>(dsa_get_address(dsa, channels_dp))
		: nullptr;
	if (channels != nullptr && ch_specs != nullptr)
	{
		for (uint32_t c = 0; c < hdr->num_shared_channels; ++c)
		{
			const SharedChannelSpec &spec = ch_specs[c];
			uint32_t borrowed = 0;
			const dsa_pointer payload_dp = AllocateChannelSharedPayload(
				spec, dsa, external_spools, borrowed);

			channels[c].owner_operator_id = spec.owner_operator_id;
			channels[c].producer_stage_id = spec.producer_stage_id;
			channels[c].last_consumer_stage_id = spec.last_consumer_stage_id;
			channels[c].payload_borrowed = borrowed;
			pg_atomic_init_u32(&channels[c].remaining_consumers, spec.consumer_count);
			pg_atomic_init_u32(&channels[c].short_circuited_empty, 0);
			pg_atomic_init_u64(&channels[c].payload_dp, static_cast<uint64>(payload_dp));
		}
	}

	ctl->plan_image_root = raw_dp;
	ctl->plan_image_aligned_dp = aligned_dp;
	ctl->plan_image_bytes = plan.size();
	ctl->plan_image_align_pad = pad;
	ctl->num_pipelines = static_cast<int32>(hdr->num_pipelines);
	ctl->stage_slots_root = stage_slots_dp;
	ctl->num_stages = hdr->num_stages;
	ctl->shared_channels_root = channels_dp;
	ctl->num_shared_channels = hdr->num_shared_channels;
	ctl->runtime_filters_root = rf_root_dp;
	ctl->num_runtime_filters = hdr->num_runtime_filters;
	return aligned_dst;
}

bool
FindPublishedOutputSink(dsa_area *dsa,
                        const PipelineSharedControl *ctl,
                        uint32_t &out_meta_pipeline_id,
                        const SchemaDescriptor *&out_schema,
                        const TupleDataLayout *&out_layout,
                        dsa_pointer &out_layout_dp,
                        dsa_pointer &out_payload_dp)
{
	out_meta_pipeline_id = 0;
	out_schema = nullptr;
	out_layout = nullptr;
	out_layout_dp = InvalidDsaPointer;
	out_payload_dp = InvalidDsaPointer;
	if (dsa == nullptr || ctl == nullptr || !DsaPointerIsValid(ctl->plan_image_aligned_dp))
		return false;

	const void *plan_base = ResolvePlanImageBase(dsa, ctl);
	const uint32_t plan_bytes = ctl->plan_image_bytes;
	if (plan_base == nullptr || plan_bytes < sizeof(CompiledPlanHeader))
		return false;

	const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_base);
	if (hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->total_bytes != plan_bytes)
		return false;

	const PipelineSpec *pipelines = hdr->pipelines.Resolve(plan_base, plan_bytes);
	const OpDescriptor *stages = hdr->stages.Resolve(plan_base, plan_bytes);
	if (pipelines == nullptr || stages == nullptr)
		return false;

	const auto *channels = DsaPointerIsValid(ctl->shared_channels_root)
		? static_cast<const SharedChannelState *>(dsa_get_address(dsa, ctl->shared_channels_root))
		: nullptr;

	for (uint32_t i = 0; i < hdr->num_pipelines; ++i)
	{
		const PipelineSpec &ps = pipelines[i];
		if (ps.stage_count == 0 || ps.stage_offset + ps.stage_count > hdr->num_stages)
			continue;
		const OpDescriptor &sink = stages[ps.stage_offset + ps.stage_count - 1];
		if (sink.kind == OpKind::OUTPUT)
		{
			out_meta_pipeline_id = ps.meta_pipeline_id;
			out_schema = ResolveArenaSchema(plan_base, plan_bytes, sink.body.output.input_schema);
			out_layout = ResolveArenaLayout(plan_base, plan_bytes, sink.body.output.layout);
			out_layout_dp = ResolveArenaDsaPointer(ctl->plan_image_aligned_dp, sink.body.output.layout);
			out_payload_dp = LookupChannelPayload(channels, ctl->num_shared_channels, sink.shared_channel_id);
			return out_schema != nullptr &&
			       out_layout != nullptr &&
			       DsaPointerIsValid(out_layout_dp) &&
			       DsaPointerIsValid(out_payload_dp);
		}
	}
	return false;
}

const void *
ResolvePlanImageBase(dsa_area *dsa, const PipelineSharedControl *ctl)
{
	if (dsa == nullptr || ctl == nullptr || !DsaPointerIsValid(ctl->plan_image_root))
		return nullptr;
	const auto *raw_ptr = static_cast<const uint8_t *>(dsa_get_address(dsa, ctl->plan_image_root));
	return raw_ptr != nullptr ? (raw_ptr + ctl->plan_image_align_pad) : nullptr;
}

void
FreePublishedPlanImage(dsa_area *dsa, PipelineSharedControl *ctl)
{
	if (dsa == nullptr || ctl == nullptr)
		return;

	const dsa_pointer plan_image_root = ctl->plan_image_root;
	const dsa_pointer stage_slots_root = ctl->stage_slots_root;
	const uint32_t num_stages = ctl->num_stages;
	const dsa_pointer channels_root = ctl->shared_channels_root;
	const uint32_t num_channels = ctl->num_shared_channels;
	const dsa_pointer rf_root = ctl->runtime_filters_root;
	const uint32_t num_rfs = ctl->num_runtime_filters;

	ctl->plan_image_root = InvalidDsaPointer;
	ctl->plan_image_aligned_dp = InvalidDsaPointer;
	ctl->plan_image_bytes = 0;
	ctl->plan_image_align_pad = 0;
	ctl->num_pipelines = 0;
	ctl->stage_slots_root = InvalidDsaPointer;
	ctl->num_stages = 0;
	ctl->shared_channels_root = InvalidDsaPointer;
	ctl->num_shared_channels = 0;
	ctl->runtime_filters_root = InvalidDsaPointer;
	ctl->num_runtime_filters = 0;

	PgVector<dsa_pointer> to_free;
	to_free.reserve(static_cast<size_t>(num_stages) + num_channels +
	                static_cast<size_t>(num_rfs) * 2u + 4u);
	auto mark = [&](dsa_pointer dp) {
		if (DsaPointerIsValid(dp))
			to_free.push_back(dp);
	};

	if (DsaPointerIsValid(stage_slots_root))
	{
		const auto *slots = static_cast<const StageExecSlot *>(dsa_get_address(dsa, stage_slots_root));
		if (slots != nullptr)
		{
			for (uint32_t s = 0; s < num_stages; ++s)
				mark(slots[s].aux_dp);
		}
		mark(stage_slots_root);
	}

	if (DsaPointerIsValid(channels_root))
	{
		auto *channels = static_cast<SharedChannelState *>(dsa_get_address(dsa, channels_root));
		if (channels != nullptr)
		{
			for (uint32_t c = 0; c < num_channels; ++c)
			{
				if (channels[c].payload_borrowed != 0)
					continue; /* borrowed external CTE spool owned by query driver */
				const dsa_pointer payload_dp = static_cast<dsa_pointer>(
					pg_atomic_read_u64(&channels[c].payload_dp));
				if (!DsaPointerIsValid(payload_dp))
					continue;
				mark(payload_dp);
			}
		}
		mark(channels_root);
	}

	if (DsaPointerIsValid(rf_root))
	{
		const auto *rf_dps = static_cast<const dsa_pointer *>(dsa_get_address(dsa, rf_root));
		if (rf_dps != nullptr)
		{
			for (uint32_t f = 0; f < num_rfs; ++f)
			{
				if (!DsaPointerIsValid(rf_dps[f]))
					continue;
				const auto *rf = static_cast<const HashJoinRuntimeFilter *>(
					dsa_get_address(dsa, rf_dps[f]));
				if (rf != nullptr)
					mark(rf->words_dp);
				mark(rf_dps[f]);
			}
		}
		mark(rf_root);
	}

	mark(plan_image_root);

	std::sort(to_free.begin(), to_free.end());
	to_free.erase(std::unique(to_free.begin(), to_free.end()), to_free.end());
	for (dsa_pointer dp : to_free)
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			dsa_free(dsa, dp);
		});
	}
}

void
StoreSharedPayloadOnDescriptor(const ExecOperator *op, dsa_pointer payload_dp)
{
	if (op == nullptr)
		return;

	SharedChannelState *ch = op->payload_channel();
	if (ch != nullptr)
		pg_atomic_write_membarrier_u64(&ch->payload_dp, static_cast<uint64>(payload_dp));
}

void
ClearSharedPayloadOnDescriptor(const ExecOperator *op)
{
	StoreSharedPayloadOnDescriptor(op, InvalidDsaPointer);
}

dsa_pointer
LoadSharedPayloadFromDescriptor(const ExecOperator *op)
{
	if (op == nullptr)
		return InvalidDsaPointer;

	SharedChannelState *ch = op->payload_channel();
	if (ch == nullptr)
		return InvalidDsaPointer;
	return static_cast<dsa_pointer>(pg_atomic_read_membarrier_u64(&ch->payload_dp));
}

}  // namespace pg_yaap::pipeline
