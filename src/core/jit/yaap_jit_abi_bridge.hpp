#pragma once

/*
 * C++17 static layout verification and zero-copy binding helpers bridging
 * pg_yaap's PG-free Engine Core (DataChunk<2048>, EvalBatchArena, EvalCtx,
 * RuntimeParamEntry) to the C Position-Independent JIT ABI (yaap_jit_abi.h).
 */

#include "jit/yaap_jit_abi.h"
#include "expression/eval_batch.hpp"
#include "vector/data_chunk.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace yaap::core::jit {

/* ---- Compile-Time Binary Layout Verification ---- */

static_assert(sizeof(void *) == 8, "YAAP JIT ABI requires a 64-bit host target");

static_assert(std::is_standard_layout_v<YaapColumnSliceABI> &&
				  std::is_trivially_copyable_v<YaapColumnSliceABI>,
			  "YaapColumnSliceABI must be standard-layout POD");
static_assert(sizeof(YaapColumnSliceABI) == 32,
			  "YaapColumnSliceABI must remain exactly 32 bytes (2 per cache line)");
static_assert(offsetof(YaapColumnSliceABI, data) == 0);
static_assert(offsetof(YaapColumnSliceABI, validity_words) == 8);
static_assert(offsetof(YaapColumnSliceABI, dict_indices) == 16);
static_assert(offsetof(YaapColumnSliceABI, flags) == 24);
static_assert(offsetof(YaapColumnSliceABI, phys_type) == 26);
static_assert(offsetof(YaapColumnSliceABI, aux_meta) == 28);

static_assert(sizeof(YaapJitParamEntryABI) == sizeof(RuntimeParamEntry),
			  "YaapJitParamEntryABI must match RuntimeParamEntry size 1:1");
static_assert(alignof(YaapJitParamEntryABI) == alignof(RuntimeParamEntry),
			  "YaapJitParamEntryABI must match RuntimeParamEntry alignment 1:1");
static_assert(offsetof(YaapJitParamEntryABI, bank_type) ==
				  offsetof(RuntimeParamEntry, bank_type));
static_assert(offsetof(YaapJitParamEntryABI, is_null) ==
				  offsetof(RuntimeParamEntry, is_null));
static_assert(offsetof(YaapJitParamEntryABI, is_decimal_special) ==
				  offsetof(RuntimeParamEntry, is_decimal_special));
static_assert(offsetof(YaapJitParamEntryABI, str_offset) ==
				  offsetof(RuntimeParamEntry, str_offset));
static_assert(offsetof(YaapJitParamEntryABI, str_len) ==
				  offsetof(RuntimeParamEntry, str_len));
static_assert(offsetof(YaapJitParamEntryABI, val) ==
				  offsetof(RuntimeParamEntry, val));

static_assert(sizeof(YaapJitErrorSlotABI) == 256,
			  "YaapJitErrorSlotABI must remain 256 bytes");

static_assert(std::is_standard_layout_v<YaapJitRuntimeContext> &&
				  std::is_trivially_copyable_v<YaapJitRuntimeContext>,
			  "YaapJitRuntimeContext must be standard-layout POD");
static_assert(sizeof(YaapJitRuntimeContext) == 88,
			  "YaapJitRuntimeContext size drifted from frozen 88-byte ABI");
static_assert(offsetof(YaapJitRuntimeContext, abi_version) == 0);
static_assert(offsetof(YaapJitRuntimeContext, flags) == 4);
static_assert(offsetof(YaapJitRuntimeContext, runtime_params) == 8);
static_assert(offsetof(YaapJitRuntimeContext, runtime_param_str_blob) == 16);
static_assert(offsetof(YaapJitRuntimeContext, runtime_param_count) == 24);
static_assert(offsetof(YaapJitRuntimeContext, runtime_param_str_blob_len) == 28);
static_assert(offsetof(YaapJitRuntimeContext, dsa_resolved_bases) == 32);
static_assert(offsetof(YaapJitRuntimeContext, dsa_resolved_base_count) == 40);
static_assert(offsetof(YaapJitRuntimeContext, worker_slot_id) == 44);
static_assert(offsetof(YaapJitRuntimeContext, owner_chunk) == 48);
static_assert(offsetof(YaapJitRuntimeContext, operator_local_state) == 56);
static_assert(offsetof(YaapJitRuntimeContext, helpers) == 64);
static_assert(offsetof(YaapJitRuntimeContext, error_slot) == 72);
static_assert(offsetof(YaapJitRuntimeContext, cancel_pending_flag) == 80);

/* Verify status ordinal alignment with CoreErrorCode 1..4 */
static_assert(static_cast<int32_t>(CoreErrorCode::DIVISION_BY_ZERO) ==
			  YAAP_JIT_STATUS_DIVISION_BY_ZERO);
static_assert(static_cast<int32_t>(CoreErrorCode::NUMERIC_OUT_OF_RANGE) ==
			  YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE);
static_assert(static_cast<int32_t>(CoreErrorCode::INVALID_TEXT_REPRESENTATION) ==
			  YAAP_JIT_STATUS_INVALID_TEXT_REPRESENTATION);
static_assert(static_cast<int32_t>(CoreErrorCode::INVALID_ESCAPE_SEQUENCE) ==
			  YAAP_JIT_STATUS_INVALID_ESCAPE_SEQUENCE);

/* Guarantee zero implicit compiler padding across all ABI descriptor structs
 * hashed or memcmp'd by sizeof() for cross-process PIC .o cache keys. */
static_assert(std::has_unique_object_representations_v<YaapMicroInstABI>,
			  "YaapMicroInstABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapAggJitDescABI>,
			  "YaapAggJitDescABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapJoinKeyColABI>,
			  "YaapJoinKeyColABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapJoinResidualFilterABI>,
			  "YaapJoinResidualFilterABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapFusedGroupKeyABI>,
			  "YaapFusedGroupKeyABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapFusedAggSlotABI>,
			  "YaapFusedAggSlotABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapTdcGroupColABI>,
			  "YaapTdcGroupColABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapTdcAggInitABI>,
			  "YaapTdcAggInitABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapJoinRightGatherColABI>,
			  "YaapJoinRightGatherColABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapPrefixKeyABI>,
			  "YaapPrefixKeyABI must not contain implicit padding bytes");
static_assert(std::has_unique_object_representations_v<YaapSortCmpKeyABI>,
			  "YaapSortCmpKeyABI must not contain implicit padding bytes");

/* ---- Zero-Copy Binding Helpers ---- */

inline YaapColumnSliceABI
BindReadColumnSlice(const DataChunk<kDefaultChunkCapacity> &chunk,
					uint16_t slot,
					uint32_t aux_meta = 0) noexcept
{
	YaapColumnSliceABI out{};
	out.aux_meta = aux_meta;
	const ColumnVector *col = chunk.try_col(slot);
	if (col == nullptr || !col->is_active())
	{
		out.flags = YAAP_COL_SLICE_FLAG_ALL_VALID;
		return out;
	}

	out.phys_type = static_cast<uint16_t>(col->ptype());
	uint16_t flags = 0;
	if (col->dec_may_have_special())
		flags |= YAAP_COL_SLICE_FLAG_DEC_MAY_SPECIAL;

	if (col->is_constant())
	{
		flags |= YAAP_COL_SLICE_FLAG_CONSTANT;
		const VecConstantSlot &cs = col->constant_slot();
		if (!cs.is_null)
			flags |= YAAP_COL_SLICE_FLAG_ALL_VALID;
		out.data = const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(&cs.val));
		out.validity_words = nullptr;
		out.flags = flags;
		return out;
	}

	if (col->is_dictionary())
	{
		flags |= YAAP_COL_SLICE_FLAG_DICTIONARY;
		out.dict_indices = col->dict_indices();
	}

	out.data = const_cast<uint8_t *>(static_cast<const uint8_t *>(col->raw_data()));
	const EvalValidityMask *vm = col->try_validity();
	if (vm == nullptr || vm->is_all_valid())
	{
		flags |= YAAP_COL_SLICE_FLAG_ALL_VALID;
		out.validity_words = nullptr;
	}
	else
	{
		out.validity_words = const_cast<uint64_t *>(vm->words);
	}
	out.flags = flags;
	return out;
}

inline YaapColumnSliceABI
BindWriteFlatColumnSlice(DataChunk<kDefaultChunkCapacity> &chunk,
						 uint16_t slot,
						 PhysicalType ptype,
						 bool with_writable_validity = false,
						 uint32_t aux_meta = 0)
{
	YaapColumnSliceABI out{};
	ColumnVector &col = chunk.ensure_column(slot, ptype, 0);
	out.data = static_cast<uint8_t *>(col.EnsureWritableFlatBytes(ptype, 0, false));
	if (with_writable_validity)
	{
		EvalValidityMask &vm = col.EnsureWritableValidity(0);
		vm.set_all_valid();
		/* Keep all 32 words pre-filled to ~0ULL while marking all_valid
		 * conservatively false (EvalValidityMask Invariant #3): general_fn
		 * clears bits directly in vm.words without touching byte offset 256,
		 * and recompute_all_valid(count) promotes all_valid back to true iff
		 * zero NULL bits were written. */
		vm.all_valid = false;
		out.validity_words = vm.words;
		out.flags = YAAP_COL_SLICE_FLAG_FLAT;
	}
	else
	{
		col.ResetValidityAllValid();
		out.validity_words = nullptr;
		out.flags = YAAP_COL_SLICE_FLAG_FLAT | YAAP_COL_SLICE_FLAG_ALL_VALID;
	}
	out.phys_type = static_cast<uint16_t>(CanonicalBankType(ptype));
	out.aux_meta = aux_meta;
	return out;
}

inline YaapJitRuntimeContext
MakeJitRuntimeContext(const EvalCtx &eval_ctx,
					  DataChunk<kDefaultChunkCapacity> *owner_chunk,
					  YaapJitErrorSlotABI *err_slot,
					  const YaapJitHelperTableABI *helpers = nullptr,
					  void * const *dsa_bases = nullptr,
					  uint32_t dsa_base_count = 0,
					  uint32_t worker_slot_id = 0) noexcept
{
	YaapJitRuntimeContext ctx{};
	ctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
	ctx.flags = eval_ctx.decimal_special_seen
		? YAAP_JIT_CTX_FLAG_DECIMAL_SPECIAL_SEEN
		: YAAP_JIT_CTX_FLAG_NONE;
	ctx.runtime_params =
		reinterpret_cast<const YaapJitParamEntryABI *>(eval_ctx.runtime_params.entries);
	ctx.runtime_param_str_blob = eval_ctx.runtime_params.str_blob;
	ctx.runtime_param_count = eval_ctx.runtime_params.count;
	ctx.runtime_param_str_blob_len = eval_ctx.runtime_params.str_blob_len;
	ctx.dsa_resolved_bases = dsa_bases;
	ctx.dsa_resolved_base_count = dsa_base_count;
	ctx.worker_slot_id = worker_slot_id;
	ctx.owner_chunk = owner_chunk;
	ctx.operator_local_state = nullptr;
	ctx.helpers = helpers;
	ctx.error_slot = err_slot;
	ctx.cancel_pending_flag = nullptr;
	if (err_slot != nullptr)
	{
		err_slot->status_code = YAAP_JIT_STATUS_OK;
		err_slot->pg_sqlstate = 0;
		err_slot->failing_row = 0;
		err_slot->failing_step = 0;
		err_slot->message[0] = '\0';
	}
	return ctx;
}

/*
 * Converts a non-zero YaapJitStatus returned from a compiled kernel into
 * pg_yaap's standard CoreEvalError on the host C++ side (strictly outside
 * any LLVM JIT stack frame).
 */
inline void
ThrowIfJitKernelFailed(int32_t status, const YaapJitErrorSlotABI *err_slot = nullptr)
{
	if (__builtin_expect(status == YAAP_JIT_STATUS_OK, 1))
		return;

	const char *custom_msg =
		(err_slot != nullptr && err_slot->message[0] != '\0') ? err_slot->message : nullptr;
	const int sqlstate = (err_slot != nullptr) ? err_slot->pg_sqlstate : 0;

	switch (static_cast<YaapJitStatus>(status))
	{
		case YAAP_JIT_STATUS_DIVISION_BY_ZERO:
			throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO,
								custom_msg != nullptr ? custom_msg : "division by zero",
								sqlstate);
		case YAAP_JIT_STATUS_NUMERIC_OUT_OF_RANGE:
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								custom_msg != nullptr ? custom_msg : "integer/decimal out of range",
								sqlstate);
		case YAAP_JIT_STATUS_INVALID_TEXT_REPRESENTATION:
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								custom_msg != nullptr ? custom_msg : "invalid input syntax",
								sqlstate);
		case YAAP_JIT_STATUS_INVALID_ESCAPE_SEQUENCE:
			throw CoreEvalError(CoreErrorCode::INVALID_ESCAPE_SEQUENCE,
								custom_msg != nullptr ? custom_msg : "invalid escape sequence",
								sqlstate);
		case YAAP_JIT_STATUS_HELPER_BRIDGE_ERROR:
		case YAAP_JIT_STATUS_INTERNAL_ERROR:
		default:
			throw CoreEvalError(CoreErrorCode::INTERNAL,
								custom_msg != nullptr ? custom_msg : "compiled JIT kernel execution failed",
								sqlstate);
	}
}

}  // namespace yaap::core::jit
