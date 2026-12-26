#include "eval/eval_batch.hpp"

namespace yaap::core {

[[noreturn]] void
ThrowCoreEvalError(CoreErrorCode code, const char *msg, int host_sqlstate)
{
	throw CoreEvalError(code, msg, host_sqlstate);
}

}  // namespace yaap::core
