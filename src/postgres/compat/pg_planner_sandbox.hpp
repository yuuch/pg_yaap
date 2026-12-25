#pragma once

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/resowner.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"

namespace yaap::postgres {

/*
 * Runs a callable `(*fn_ptr)()` inside a short-lived scratch MemoryContext and
 * ResourceOwner guarded by PG_TRY() and an inner C++ try/catch firewall.
 *
 * Returns true if the callable completed without raising a PostgreSQL ERROR or
 * C++ exception. Ordinary errors/exceptions are flushed and return false. Fatal
 * errors (query cancel, admin shutdown, out-of-memory) are copied into
 * TopMemoryContext and stored in `*out_rethrow_edata` (when non-null) so
 * callers can rethrow after exiting the C/PG_TRY frame cleanly.
 *
 * When `out_kept_mcxt` is null (the default), the temporary MemoryContext is
 * deleted before returning. When `out_kept_mcxt` is non-null, ownership of the
 * temporary MemoryContext is transferred to `*out_kept_mcxt` on success (and
 * deleted with `*out_kept_mcxt = nullptr` on failure), allowing callers to
 * continue walking AST nodes allocated in the sandbox without an extra deep
 * copy while still guaranteeing ResourceOwner cleanup.
 */
template <typename Fn>
bool
RunInPgPlannerSandbox(const char *sandbox_name,
					  const Fn &fn,
					  ::ErrorData **out_rethrow_edata,
					  ::MemoryContext *out_kept_mcxt = nullptr) noexcept
{
	if (out_rethrow_edata != nullptr)
		*out_rethrow_edata = nullptr;
	if (out_kept_mcxt != nullptr)
		*out_kept_mcxt = nullptr;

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

		try
		{
			(*fn_ptr)(saved_mcxt);
		}
		catch (PgKernelErrorException &e)
		{
			ErrorData *ed = e.Detach();
			if (ed != nullptr)
			{
				if (ed->sqlerrcode == ERRCODE_QUERY_CANCELED ||
					ed->sqlerrcode == ERRCODE_ADMIN_SHUTDOWN ||
					ed->sqlerrcode == ERRCODE_OUT_OF_MEMORY)
				{
					rethrow_edata = ed;
				}
				else
				{
					FreeErrorData(ed);
				}
			}
			ok = false;
		}
		catch (...)
		{
			ok = false;
		}

		MemoryContextSwitchTo(saved_mcxt);
		CurrentResourceOwner = saved_resowner;
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
		ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
		ResourceOwnerDelete(tmp_resowner);
		tmp_resowner = nullptr;
		if (!ok || out_kept_mcxt == nullptr)
		{
			MemoryContextDelete(tmp_mcxt);
			tmp_mcxt = nullptr;
		}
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
			tmp_resowner = NULL;
		}
		if (tmp_mcxt != nullptr)
		{
			MemoryContextDelete(tmp_mcxt);
			tmp_mcxt = nullptr;
		}
		ok = false;
	}
	PG_END_TRY();

	if (ok && out_kept_mcxt != nullptr)
		*out_kept_mcxt = tmp_mcxt;
	if (rethrow_edata != nullptr && out_rethrow_edata != nullptr)
		*out_rethrow_edata = rethrow_edata;
	else if (rethrow_edata != nullptr)
		FreeErrorData(rethrow_edata);
	return ok;
}

}  // namespace yaap::postgres
