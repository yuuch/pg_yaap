#pragma once

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/resowner.h"
}

namespace yaap::postgres {

/*
 * Runs a callable `(*fn_ptr)()` inside a short-lived scratch MemoryContext and
 * ResourceOwner guarded by PG_TRY().
 *
 * Returns true if the callable completed without raising a PostgreSQL ERROR.
 * Ordinary errors are flushed and return false. Fatal errors (query cancel,
 * admin shutdown, out-of-memory) are copied into TopMemoryContext and stored
 * in `*out_rethrow_edata` (when non-null) so callers can rethrow after exiting
 * the C/PG_TRY frame cleanly.
 *
 * Caller guarantees `fn` contains no non-trivial C++ stack locals inside the
 * PG_TRY region (pass a stack-allocated lambda pointer outside PG_TRY).
 */
template <typename Fn>
bool
RunInPgPlannerSandbox(const char *sandbox_name,
					  const Fn &fn,
					  ::ErrorData **out_rethrow_edata) noexcept
{
	if (out_rethrow_edata != nullptr)
		*out_rethrow_edata = nullptr;

	const Fn *volatile fn_ptr = &fn;
	volatile bool ok = true;
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	MemoryContext volatile tmp_mcxt = nullptr;
	ResourceOwner volatile saved_resowner = CurrentResourceOwner;
	ResourceOwner volatile tmp_resowner = nullptr;
	ErrorData *volatile rethrow_edata = nullptr;

	PG_TRY();
	{
		tmp_mcxt = AllocSetContextCreateInternal(saved_mcxt, sandbox_name, ALLOCSET_SMALL_SIZES);
		tmp_resowner = ResourceOwnerCreate(saved_resowner, sandbox_name);
		CurrentResourceOwner = tmp_resowner;
		MemoryContextSwitchTo(tmp_mcxt);

		(*fn_ptr)(saved_mcxt);

		MemoryContextSwitchTo(saved_mcxt);
		CurrentResourceOwner = saved_resowner;
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
		ResourceOwnerDelete(tmp_resowner);
		tmp_resowner = nullptr;
		MemoryContextDelete(tmp_mcxt);
		tmp_mcxt = nullptr;
	}
	PG_CATCH();
	{
		const int errcode_val = geterrcode();
		if (errcode_val == ERRCODE_QUERY_CANCELED ||
			errcode_val == ERRCODE_ADMIN_SHUTDOWN ||
			errcode_val == ERRCODE_OUT_OF_MEMORY)
		{
			MemoryContextSwitchTo(TopMemoryContext);
			rethrow_edata = CopyErrorData();
		}
		CurrentResourceOwner = saved_resowner;
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		if (tmp_resowner != nullptr)
		{
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
			ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
			ResourceOwnerDelete(tmp_resowner);
			tmp_resowner = nullptr;
		}
		if (tmp_mcxt != nullptr)
		{
			MemoryContextDelete(tmp_mcxt);
			tmp_mcxt = nullptr;
		}
		ok = false;
	}
	PG_END_TRY();

	if (rethrow_edata != nullptr && out_rethrow_edata != nullptr)
		*out_rethrow_edata = rethrow_edata;
	else if (rethrow_edata != nullptr)
		FreeErrorData(rethrow_edata);
	return ok;
}

}  // namespace yaap::postgres
