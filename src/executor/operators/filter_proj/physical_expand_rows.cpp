#include "operators/filter_proj/physical_expand_rows.hpp"

#include <algorithm>
#include <cstring>

namespace pg_yaap {
namespace pipeline {

std::unique_ptr<OperatorState>
PhysicalExpandRows::GetOperatorState(ExecCtx &ctx)
{
	auto st = std::make_unique<ExpandRowsOperatorState>();
	const dsa_pointer sdp = DsaPointerIsValid(schema_dp_)
		? schema_dp_
		: (desc_ != nullptr ? desc_->body.expand_rows.schema : InvalidDsaPointer);
	if (ctx.dsa != nullptr && DsaPointerIsValid(sdp))
		st->schema = static_cast<SchemaDescriptor *>(dsa_get_address(ctx.dsa, sdp));
	return st;
}

OperatorResultType
PhysicalExpandRows::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	(void) ctx;
	auto &st = static_cast<ExpandRowsOperatorState &>(state);
	if (st.chunk_done || in.count == 0)
	{
		st.cur_row = 0;
		st.remaining = 0;
		st.chunk_done = false;
		out.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	const uint16_t cslot = desc_ != nullptr ? desc_->body.expand_rows.count_slot : count_slot_;
	if (cslot >= yaap::core::kDataChunkMaxSlots || st.schema == nullptr)
		elog(ERROR, "pg_yaap: expand_rows missing schema or invalid count slot %u", (unsigned) cslot);

	if (st.cur_row == 0 && st.remaining == 0 && in.is_encoded())
	{
		in.flatten();
		if (in.count == 0)
		{
			st.chunk_done = false;
			out.reset_lightweight();
			return OperatorResultType::NEED_MORE_INPUT;
		}
	}

	out.reset();
	const uint16_t ncols = st.schema->n_columns;
	for (uint16_t c = 0; c < ncols; ++c)
	{
		const ColumnSchema &cs = st.schema->columns[c];
		if (ColumnSchemaIsDecimal(cs))
		{
			if (in.has_dec_special_bit(cs.chunk_slot))
				out.set_dec_may_have_special(cs.chunk_slot);
			else
				out.clear_dec_special_bit(cs.chunk_slot);
		}
	}

	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		while (st.remaining <= 0 && st.cur_row < in.count)
		{
			if (!in.is_null(cslot, st.cur_row))
			{
				const int64_t cnt = in.get_int64(cslot, st.cur_row);
				if (cnt > 0)
				{
					st.remaining = cnt;
					break;
				}
			}
			++st.cur_row;
		}
		if (st.remaining <= 0 || st.cur_row >= in.count)
			break;

		const uint16_t src_row = st.cur_row;
		const uint16_t avail = static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
		const uint16_t emit_n = static_cast<uint16_t>(
			std::min<int64_t>(st.remaining, static_cast<int64_t>(avail)));
		const uint16_t dst_base = out.count;

		for (uint16_t c = 0; c < ncols; ++c)
		{
			const ColumnSchema &cs = st.schema->columns[c];
			const uint16_t slot = cs.chunk_slot;
			const bool is_null = in.is_null(slot, src_row);
			if (is_null)
			{
				for (uint16_t k = 0; k < emit_n; ++k)
					out.set_row_null(slot, static_cast<uint16_t>(dst_base + k), true);
				continue;
			}
			for (uint16_t k = 0; k < emit_n; ++k)
				out.set_row_null(slot, static_cast<uint16_t>(dst_base + k), false);

			switch (yaap::core::CanonicalBankType(cs.storage_phys))
			{
				case yaap::core::PhysicalType::INT8:
				{
					const uint8_t v = in.get_uint8(slot, src_row);
					uint8_t *dst = out.uint8_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = v;
					break;
				}
				case yaap::core::PhysicalType::INT16:
				{
					const int16_t v = in.get_int16(slot, src_row);
					int16_t *dst = out.int16_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = v;
					break;
				}
				case yaap::core::PhysicalType::INT32:
				{
					const int32_t v = in.get_int32(slot, src_row);
					int32_t *dst = out.int32_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = v;
					break;
				}
				case yaap::core::PhysicalType::UINT32:
				{
					const uint32_t v = in.get_uint32(slot, src_row);
					uint32_t *dst = out.uint32_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = v;
					break;
				}
				case yaap::core::PhysicalType::INT64:
				{
					const int64_t v = in.get_int64(slot, src_row);
					int64_t *dst = out.int64_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = v;
					break;
				}
				case yaap::core::PhysicalType::INT128:
				{
					const yaap::core::NumericWideInt v = in.get_int128(slot, src_row);
					yaap::core::NumericWideInt *dst = out.int128_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = v;
					break;
				}
				case yaap::core::PhysicalType::FLOAT32:
				{
					const float v = in.get_float32(slot, src_row);
					float *dst = out.float32_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = v;
					break;
				}
				case yaap::core::PhysicalType::FLOAT64:
				{
					const double v = in.get_double(slot, src_row);
					double *dst = out.double_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = v;
					break;
				}
				case yaap::core::PhysicalType::STRING:
				{
					const yaap::core::VecStringRef src_ref = in.get_string_ref(slot, src_row);
					const char *ptr = (src_ref.len > 0) ? in.get_string_ptr(slot, src_row) : nullptr;
					const yaap::core::VecStringRef sref = out.store_column_string_bytes(slot, ptr, src_ref.len);
					yaap::core::VecStringRef *dst = out.string_col(slot);
					for (uint16_t k = 0; k < emit_n; ++k)
						dst[dst_base + k] = sref;
					break;
				}
				default:
					elog(ERROR, "pg_yaap: unsupported physical bank %u in PhysicalExpandRows",
						 static_cast<unsigned>(cs.storage_phys));
			}
		}

		out.count = static_cast<uint16_t>(dst_base + emit_n);
		st.remaining -= emit_n;
		if (st.remaining == 0)
			++st.cur_row;
	}

	if (out.count == 0)
	{
		st.cur_row = 0;
		st.remaining = 0;
		st.chunk_done = false;
		out.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	if (st.remaining == 0 && st.cur_row >= in.count)
		st.chunk_done = true;

	return OperatorResultType::HAVE_MORE_OUTPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
