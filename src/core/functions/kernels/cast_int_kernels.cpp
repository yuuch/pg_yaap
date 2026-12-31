#include "functions/kernels/cast_common.hpp"

#include <limits>
#include <type_traits>

namespace yaap::core::kernels {

using namespace detail;

namespace {

/* =========================================================================
 * Integer-to-Integer Cast Ops for UnaryExecute / UnaryExecuteChecked
 * ========================================================================= */
template <typename Out>
struct WidenIntOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline Out Apply(In v) noexcept { return static_cast<Out>(v); }
};

struct CastToBoolOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline uint8_t Apply(In v) noexcept { return v != 0 ? 1u : 0u; }
};

/* PostgreSQL: `int8 -> oid` is a real cast function (i8tooid) that rejects
 * values outside [0, 2^32-1] with "OID out of range", whereas `int4 -> oid`
 * (and int2 via int4) is a plain binary coercion that wraps.  Truncating a
 * bigint silently would hand back a different, valid-looking OID. */
template <typename In>
struct CheckedToU32Op {
	static inline bool WillOverflow(In v) noexcept
	{
		if constexpr (std::is_same_v<In, int64_t>)
			return v < 0 || v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
		else
			return false;
	}
	static inline uint32_t ApplyUnchecked(In v) noexcept { return static_cast<uint32_t>(v); }
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "OID out of range");
	}
};

struct U32ToI32TruncOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline int32_t Apply(In v) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(v)); }
};

struct SignedScalarDecode {
	template <typename In>
	static inline int64_t Decode(In v) noexcept { return static_cast<int64_t>(v); }
};

struct U32ScalarDecode {
	template <typename In>
	static inline int64_t Decode(In v) noexcept { return static_cast<int64_t>(static_cast<uint32_t>(v)); }
};

template <typename DecodePolicy>
struct NarrowToUInt8I8Op {
	template <typename In>
	static inline bool WillOverflow(In v) noexcept
	{
		const int64_t lv = DecodePolicy::Decode(v);
		return lv < std::numeric_limits<int8_t>::min() || lv > std::numeric_limits<int8_t>::max();
	}
	template <typename In>
	static inline uint8_t ApplyUnchecked(In v) noexcept
	{
		return static_cast<uint8_t>(static_cast<int8_t>(DecodePolicy::Decode(v)));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "tinyint out of range");
	}
};

template <typename DecodePolicy>
struct NarrowToI16Op {
	template <typename In>
	static inline bool WillOverflow(In v) noexcept
	{
		const int64_t lv = DecodePolicy::Decode(v);
		return lv < std::numeric_limits<int16_t>::min() || lv > std::numeric_limits<int16_t>::max();
	}
	template <typename In>
	static inline int16_t ApplyUnchecked(In v) noexcept
	{
		return static_cast<int16_t>(DecodePolicy::Decode(v));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range");
	}
};

template <typename DecodePolicy>
struct NarrowToI32Op {
	template <typename In>
	static inline bool WillOverflow(In v) noexcept
	{
		const int64_t lv = DecodePolicy::Decode(v);
		return lv < std::numeric_limits<int32_t>::min() || lv > std::numeric_limits<int32_t>::max();
	}
	template <typename In>
	static inline int32_t ApplyUnchecked(In v) noexcept
	{
		return static_cast<int32_t>(DecodePolicy::Decode(v));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
	}
};

template <typename In>
struct TinyintWidenI16 {
	static constexpr bool kCanThrow = false;
	static inline int16_t Apply(In v) noexcept { return static_cast<int16_t>(static_cast<int8_t>(v)); }
};

struct U8OrI8ToI32 {
	static constexpr bool kCanThrow = false;
	static inline int32_t Apply(uint8_t v, bool s) noexcept
	{
		return s ? static_cast<int32_t>(static_cast<int8_t>(v)) : static_cast<int32_t>(v);
	}
};

struct U8OrI8ToI64 {
	static constexpr bool kCanThrow = false;
	static inline int64_t Apply(uint8_t v, bool s) noexcept
	{
		return s ? static_cast<int64_t>(static_cast<int8_t>(v)) : static_cast<int64_t>(v);
	}
};

template <typename In, typename DecodePolicy>
void
ExecuteCastIntToIntTyped(EvalCtx &ctx,
						 EvalBatch &batch,
						 const StepOperand &in_op,
						 const StepOperand &out_op,
						 LogicalTypeId dst_id)
{
	switch (out_op.BankType())
	{
		case PhysicalType::INT8:
			if (dst_id == LogicalTypeId::BOOLEAN)
				UnaryExecute<CastToBoolOp, In, uint8_t>(ctx, batch, in_op, out_op);
			else if constexpr (std::is_same_v<In, uint8_t>)
				UnaryExecute<WidenIntOp<uint8_t>, uint8_t, uint8_t>(ctx, batch, in_op, out_op);
			else
				UnaryExecuteChecked<NarrowToUInt8I8Op<DecodePolicy>, In, uint8_t>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT16:
			if constexpr (std::is_same_v<In, uint8_t> || std::is_same_v<In, int16_t>)
			{
				if (in_op.type.id == LogicalTypeId::TINYINT)
					UnaryExecute<TinyintWidenI16<In>, In, int16_t>(ctx, batch, in_op, out_op);
				else
					UnaryExecute<WidenIntOp<int16_t>, In, int16_t>(ctx, batch, in_op, out_op);
			}
			else
			{
				UnaryExecuteChecked<NarrowToI16Op<DecodePolicy>, In, int16_t>(ctx, batch, in_op, out_op);
			}
			return;
		case PhysicalType::INT32:
			if constexpr (std::is_same_v<In, uint32_t>)
				UnaryExecute<U32ToI32TruncOp, In, int32_t>(ctx, batch, in_op, out_op);
			else if constexpr (std::is_same_v<In, uint8_t>)
				UnaryExecute<U8OrI8ToI32, uint8_t, int32_t>(
					ctx, batch, in_op, out_op, in_op.type.id == LogicalTypeId::TINYINT);
			else if constexpr (std::is_same_v<In, int16_t> || std::is_same_v<In, int32_t>)
				UnaryExecute<WidenIntOp<int32_t>, In, int32_t>(ctx, batch, in_op, out_op);
			else
				UnaryExecuteChecked<NarrowToI32Op<DecodePolicy>, In, int32_t>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::UINT32:
			UnaryExecuteChecked<CheckedToU32Op<In>, In, uint32_t>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT64:
		default:
			if constexpr (std::is_same_v<In, uint8_t>)
				UnaryExecute<U8OrI8ToI64, uint8_t, int64_t>(
					ctx, batch, in_op, out_op, in_op.type.id == LogicalTypeId::TINYINT);
			else
				UnaryExecute<WidenIntOp<int64_t>, In, int64_t>(ctx, batch, in_op, out_op);
			return;
	}
}

void
CastIntToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	switch (in_op.BankType())
	{
		case PhysicalType::INT8:
			ExecuteCastIntToIntTyped<uint8_t, SignedScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
		case PhysicalType::INT16:
			ExecuteCastIntToIntTyped<int16_t, SignedScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
		case PhysicalType::INT32:
			ExecuteCastIntToIntTyped<int32_t, SignedScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
		case PhysicalType::UINT32:
			ExecuteCastIntToIntTyped<uint32_t, U32ScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
		case PhysicalType::INT64:
		default:
			ExecuteCastIntToIntTyped<int64_t, SignedScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
	}
}

}  // namespace

namespace detail {

void
RegisterCastIntKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kCastIntToInt, "cast.int_to_int", CastIntToIntFn, kPureThrow);
}

}  // namespace detail

}  // namespace yaap::core::kernels
