/*-------------------------------------------------------------------------
 *
 * plan_publication.cpp
 *	  Cross-process CompiledPlanImage shared-memory publication, evaluated
 *	  runtime parameter table publication, and SharedChannelState helpers.
 *
 *-------------------------------------------------------------------------
 */

#include "runtime/plan_publication.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#include "common/dsa_allocation.hpp"
#include "common/exec_error.hpp"
#include "common/memory.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/operator_factory.hpp"
#include "types/decimal.hpp"

namespace pg_yaap::pipeline {

bool
PublishEvaluatedRuntimeParamsInShmem(YaapShmemArea *dsa,
                                     PipelineSharedControl *control,
                                     const yaap::core::RuntimeParamSpec *specs,
                                     const yaap::core::Value *values,
                                     size_t count)
{
	if (dsa == nullptr || control == nullptr)
		return count == 0;

	if (ShmemPtrIsValid(control->runtime_params_root))
	{
		const YaapShmemPtr old_params_dp = control->runtime_params_root;
		control->runtime_params_root = kInvalidShmemPtr;
		YaapShmemFree(dsa, old_params_dp);
	}
	control->num_runtime_params = 0;
	if (ShmemPtrIsValid(control->runtime_param_str_root))
	{
		const YaapShmemPtr old_str_dp = control->runtime_param_str_root;
		control->runtime_param_str_root = kInvalidShmemPtr;
		YaapShmemFree(dsa, old_str_dp);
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

	const YaapShmemPtr entries_dp = YaapDsaAllocateZero(
		dsa, sizeof(yaap::core::RuntimeParamEntry) * entries.size());
	if (!ShmemPtrIsValid(entries_dp))
		return false;
	std::memcpy(
		YaapShmemGetAddress(dsa, entries_dp),
		entries.data(),
		sizeof(yaap::core::RuntimeParamEntry) * entries.size());

	YaapShmemPtr str_dp = kInvalidShmemPtr;
	if (!str_blob.empty())
	{
		try
		{
			str_dp = YaapDsaAllocateZero(dsa, str_blob.size());
		}
		catch (...)
		{
			YaapShmemFree(dsa, entries_dp);
			throw;
		}
		if (!ShmemPtrIsValid(str_dp))
		{
			YaapShmemFree(dsa, entries_dp);
			return false;
		}
		std::memcpy(YaapShmemGetAddress(dsa, str_dp), str_blob.data(), str_blob.size());
	}

	control->runtime_params_root = entries_dp;
	control->num_runtime_params = static_cast<uint32_t>(entries.size());
	control->runtime_param_str_root = str_dp;
	control->runtime_param_str_bytes = static_cast<uint32_t>(str_blob.size());
	return true;
}

const void *
PublishPlanImage(const yaap::core::FrozenCompiledPlan &plan,
                 YaapShmemArea *dsa,
                 PipelineSharedControl *ctl,
                 const ExternalSpoolMap *external_spools)
{
	if (ctl == nullptr)
		return nullptr;
	ctl->plan_image_root = kInvalidShmemPtr;
	ctl->plan_image_aligned_dp = kInvalidShmemPtr;
	ctl->plan_image_bytes = 0;
	ctl->plan_image_align_pad = 0;
	ctl->num_pipelines = 0;
	ctl->stage_slots_root = kInvalidShmemPtr;
	ctl->num_stages = 0;
	ctl->shared_channels_root = kInvalidShmemPtr;
	ctl->num_shared_channels = 0;
	ctl->runtime_filters_root = kInvalidShmemPtr;
	ctl->num_runtime_filters = 0;

	if (plan.empty() || dsa == nullptr)
		return nullptr;

	const auto *hdr = plan.Header<CompiledPlanHeader>();
	if (hdr == nullptr || hdr->magic != yaap::core::kCompiledPlanMagic ||
	    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
	    hdr->total_bytes != plan.size())
		YaapThrowInternalError("pg_yaap: invalid CompiledPlanHeader during PublishPlanImage");

	/* Single 64B-aligned shared-memory allocation + memcpy so all RelOffset/RelSlice resolve uniformly. */
	const size_t alloc_bytes = static_cast<size_t>(plan.size()) + yaap::core::kCompiledPlanAlignment;
	const YaapShmemPtr raw_dp = YaapDsaAllocate(dsa, alloc_bytes);
	auto *raw_ptr = static_cast<uint8_t *>(YaapShmemGetAddress(dsa, raw_dp));
	const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_ptr);
	const uint32_t pad = static_cast<uint32_t>(
		(yaap::core::kCompiledPlanAlignment - (raw_addr % yaap::core::kCompiledPlanAlignment)) %
		yaap::core::kCompiledPlanAlignment);
	uint8_t *aligned_dst = raw_ptr + pad;
	std::memcpy(aligned_dst, plan.data(), plan.size());
	const YaapShmemPtr aligned_dp = static_cast<YaapShmemPtr>(raw_dp + pad);

	const auto pipelines = hdr->pipelines.ResolveSpan(aligned_dst, plan.size());
	const auto stages = hdr->stages.ResolveSpan(aligned_dst, plan.size());
	const auto ch_specs = hdr->channels.ResolveSpan(aligned_dst, plan.size());
	const auto rf_specs = hdr->runtime_filters.ResolveSpan(aligned_dst, plan.size());

	YaapShmemPtr stage_slots_dp = (hdr->num_stages > 0)
		? YaapDsaAllocateZero(dsa, sizeof(StageExecSlot) * hdr->num_stages)
		: kInvalidShmemPtr;
	auto *stage_slots = ShmemPtrIsValid(stage_slots_dp)
		? static_cast<StageExecSlot *>(YaapShmemGetAddress(dsa, stage_slots_dp))
		: nullptr;
	if (stage_slots != nullptr && !pipelines.empty() && !stages.empty())
	{
		for (const PipelineSpec &ps : pipelines)
		{
			for (uint32_t i = 0; i < ps.stage_count; ++i)
			{
				const StageId sid = ps.stage_offset + i;
				stage_slots[sid].operator_id = stages[sid].operator_id;
				stage_slots[sid].pipeline_id = ps.pipeline_id;
				stage_slots[sid].aux_dp = AllocateStageAuxState(
					stages[sid].kind, /*is_source_stage=*/(i == 0), dsa);
				YaapAtomicInit(&stage_slots[sid].stats.rows_out, 0);
				YaapAtomicInit(&stage_slots[sid].stats.elapsed_ns, 0);
				YaapAtomicInit(&stage_slots[sid].stats.calls, 0);
			}
		}
	}

	YaapShmemPtr rf_root_dp = (hdr->num_runtime_filters > 0)
		? YaapDsaAllocateZero(dsa, sizeof(YaapShmemPtr) * hdr->num_runtime_filters)
		: kInvalidShmemPtr;
	auto *rf_dps = ShmemPtrIsValid(rf_root_dp)
		? static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, rf_root_dp))
		: nullptr;
	if (rf_dps != nullptr && !rf_specs.empty())
	{
		for (uint32_t f = 0; f < hdr->num_runtime_filters; ++f)
		{
			const YaapShmemPtr rf_dp = YaapShmemAlloc(
				dsa, sizeof(HashJoinRuntimeFilter), kShmemAllocZero | kShmemAllocNoOom);
			if (ShmemPtrIsValid(rf_dp))
			{
				auto *rf = static_cast<HashJoinRuntimeFilter *>(YaapShmemGetAddress(dsa, rf_dp));
				YaapSpinLockInit(&rf->mutex);
				YaapAtomicInit(&rf->ready, 0);
				rf->key_phys = rf_specs[f].key_phys;
				rf->estimated_rows = rf_specs[f].estimated_rows;
				rf->min_val = INT64_MAX;
				rf->max_val = INT64_MIN;
				rf->words_dp = kInvalidShmemPtr;
			}
			rf_dps[f] = rf_dp;
		}
	}

	YaapShmemPtr channels_dp = (hdr->num_shared_channels > 0)
		? YaapDsaAllocateZero(dsa, sizeof(SharedChannelState) * hdr->num_shared_channels)
		: kInvalidShmemPtr;
	auto *channels = ShmemPtrIsValid(channels_dp)
		? static_cast<SharedChannelState *>(YaapShmemGetAddress(dsa, channels_dp))
		: nullptr;
	if (channels != nullptr && !ch_specs.empty())
	{
		for (uint32_t c = 0; c < hdr->num_shared_channels; ++c)
		{
			const SharedChannelSpec &spec = ch_specs[c];
			uint32_t borrowed = 0;
			const YaapShmemPtr payload_dp = AllocateChannelSharedPayload(
				spec, dsa, external_spools, borrowed);

			channels[c].owner_operator_id = spec.owner_operator_id;
			channels[c].producer_stage_id = spec.producer_stage_id;
			channels[c].last_consumer_stage_id = spec.last_consumer_stage_id;
			channels[c].payload_borrowed = borrowed;
			YaapAtomicInit(&channels[c].remaining_consumers, spec.consumer_count);
			YaapAtomicInit(&channels[c].short_circuited_empty, 0);
			YaapAtomicInit(&channels[c].payload_dp, static_cast<uint64_t>(payload_dp));
		}
	}

	ctl->plan_image_root = raw_dp;
	ctl->plan_image_aligned_dp = aligned_dp;
	ctl->plan_image_bytes = plan.size();
	ctl->plan_image_align_pad = pad;
	ctl->num_pipelines = static_cast<int32_t>(hdr->num_pipelines);
	ctl->stage_slots_root = stage_slots_dp;
	ctl->num_stages = hdr->num_stages;
	ctl->shared_channels_root = channels_dp;
	ctl->num_shared_channels = hdr->num_shared_channels;
	ctl->runtime_filters_root = rf_root_dp;
	ctl->num_runtime_filters = hdr->num_runtime_filters;
	return aligned_dst;
}

bool
FindPublishedOutputSink(YaapShmemArea *dsa,
                        const PipelineSharedControl *ctl,
                        uint32_t &out_meta_pipeline_id,
                        const SchemaDescriptor *&out_schema,
                        const TupleDataLayout *&out_layout,
                        YaapShmemPtr &out_layout_dp,
                        YaapShmemPtr &out_payload_dp)
{
	out_meta_pipeline_id = 0;
	out_schema = nullptr;
	out_layout = nullptr;
	out_layout_dp = kInvalidShmemPtr;
	out_payload_dp = kInvalidShmemPtr;
	if (dsa == nullptr || ctl == nullptr || !ShmemPtrIsValid(ctl->plan_image_aligned_dp))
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

	const auto pipelines = hdr->pipelines.ResolveSpan(plan_base, plan_bytes);
	const auto stages = hdr->stages.ResolveSpan(plan_base, plan_bytes);
	if (pipelines.empty() || stages.empty())
		return false;

	const auto *channels = ShmemPtrIsValid(ctl->shared_channels_root)
		? static_cast<const SharedChannelState *>(YaapShmemGetAddress(dsa, ctl->shared_channels_root))
		: nullptr;

	for (const PipelineSpec &ps : pipelines)
	{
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
			       ShmemPtrIsValid(out_layout_dp) &&
			       ShmemPtrIsValid(out_payload_dp);
		}
	}
	return false;
}

const void *
ResolvePlanImageBase(YaapShmemArea *dsa, const PipelineSharedControl *ctl)
{
	if (dsa == nullptr || ctl == nullptr || !ShmemPtrIsValid(ctl->plan_image_root))
		return nullptr;
	const auto *raw_ptr = static_cast<const uint8_t *>(YaapShmemGetAddress(dsa, ctl->plan_image_root));
	return raw_ptr != nullptr ? (raw_ptr + ctl->plan_image_align_pad) : nullptr;
}

void
FreePublishedPlanImage(YaapShmemArea *dsa, PipelineSharedControl *ctl)
{
	if (dsa == nullptr || ctl == nullptr)
		return;

	const YaapShmemPtr plan_image_root = ctl->plan_image_root;
	const YaapShmemPtr stage_slots_root = ctl->stage_slots_root;
	const uint32_t num_stages = ctl->num_stages;
	const YaapShmemPtr channels_root = ctl->shared_channels_root;
	const uint32_t num_channels = ctl->num_shared_channels;
	const YaapShmemPtr rf_root = ctl->runtime_filters_root;
	const uint32_t num_rfs = ctl->num_runtime_filters;

	ctl->plan_image_root = kInvalidShmemPtr;
	ctl->plan_image_aligned_dp = kInvalidShmemPtr;
	ctl->plan_image_bytes = 0;
	ctl->plan_image_align_pad = 0;
	ctl->num_pipelines = 0;
	ctl->stage_slots_root = kInvalidShmemPtr;
	ctl->num_stages = 0;
	ctl->shared_channels_root = kInvalidShmemPtr;
	ctl->num_shared_channels = 0;
	ctl->runtime_filters_root = kInvalidShmemPtr;
	ctl->num_runtime_filters = 0;

	PgVector<YaapShmemPtr> to_free;
	to_free.reserve(static_cast<size_t>(num_stages) + num_channels +
	                static_cast<size_t>(num_rfs) * 2u + 4u);
	auto mark = [&](YaapShmemPtr dp) {
		if (ShmemPtrIsValid(dp))
			to_free.push_back(dp);
	};

	if (ShmemPtrIsValid(stage_slots_root))
	{
		const auto *slots = static_cast<const StageExecSlot *>(YaapShmemGetAddress(dsa, stage_slots_root));
		if (slots != nullptr)
		{
			for (uint32_t s = 0; s < num_stages; ++s)
				mark(slots[s].aux_dp);
		}
		mark(stage_slots_root);
	}

	if (ShmemPtrIsValid(channels_root))
	{
		auto *channels = static_cast<SharedChannelState *>(YaapShmemGetAddress(dsa, channels_root));
		if (channels != nullptr)
		{
			for (uint32_t c = 0; c < num_channels; ++c)
			{
				if (channels[c].payload_borrowed != 0)
					continue; /* borrowed external CTE spool owned by query driver */
				const YaapShmemPtr payload_dp = static_cast<YaapShmemPtr>(
					YaapAtomicRead(&channels[c].payload_dp));
				if (!ShmemPtrIsValid(payload_dp))
					continue;
				mark(payload_dp);
			}
		}
		mark(channels_root);
	}

	if (ShmemPtrIsValid(rf_root))
	{
		const auto *rf_dps = static_cast<const YaapShmemPtr *>(YaapShmemGetAddress(dsa, rf_root));
		if (rf_dps != nullptr)
		{
			for (uint32_t f = 0; f < num_rfs; ++f)
			{
				if (!ShmemPtrIsValid(rf_dps[f]))
					continue;
				const auto *rf = static_cast<const HashJoinRuntimeFilter *>(
					YaapShmemGetAddress(dsa, rf_dps[f]));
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
	for (YaapShmemPtr dp : to_free)
		YaapShmemFree(dsa, dp);
}

}  // namespace pg_yaap::pipeline
