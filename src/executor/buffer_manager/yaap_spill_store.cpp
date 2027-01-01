#include "buffer_manager/yaap_spill_store.hpp"

#include "common/exec_error.hpp"
#include "common/trace_probe.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <unistd.h>

namespace pg_yaap {
namespace buffer {

YaapSpillStore::YaapSpillStore(YaapMemoryContext context)
{
	(void) context;
}

YaapSpillStore::~YaapSpillStore()
{
	try
	{
		Close();
	}
	catch (...)
	{
	}
}

void
YaapSpillStore::AttachSharedFileSet(YaapSpillFileSet *fileset)
{
	if (HasOpenStorage())
		YaapThrowInternalError("pg_yaap: cannot attach SharedFileSet after spill storage creation");
	shared_fileset_ = fileset;
	shared_file_name_[0] = '\0';
}

void
YaapSpillStore::DeleteSharedFile(const char *file_name)
{
	if (shared_fileset_ != nullptr && file_name != nullptr && file_name[0] != '\0')
		GetExecHostRuntimeOps().spill_shared_delete(shared_fileset_, file_name);
}

bool
YaapSpillStore::HasOpenStorage() const
{
	if (local_file_ != nullptr || shared_file_ >= 0)
		return true;
	for (const auto &entry : read_file_cache_)
		if (entry.file >= 0)
			return true;
	return false;
}

void
YaapSpillStore::Close()
{
	const auto &ops = GetExecHostRuntimeOps();
	std::exception_ptr first_exc;
	if (local_file_ != nullptr)
	{
		void *lf = local_file_;
		local_file_ = nullptr;
		try
		{
			ops.spill_local_close(lf);
		}
		catch (...)
		{
			if (!first_exc)
				first_exc = std::current_exception();
		}
	}
	if (shared_file_ >= 0)
	{
		const int32_t sf = shared_file_;
		shared_file_ = -1;
		try
		{
			ops.spill_shared_close(sf);
		}
		catch (...)
		{
			if (!first_exc)
				first_exc = std::current_exception();
		}
	}
	for (auto &entry : read_file_cache_)
	{
		if (entry.file >= 0)
		{
			const int32_t cf = entry.file;
			entry = ReadFileCacheEntry{};
			try
			{
				ops.spill_shared_close(cf);
			}
			catch (...)
			{
				if (!first_exc)
					first_exc = std::current_exception();
			}
		}
		else
		{
			entry = ReadFileCacheEntry{};
		}
	}
	read_cache_clock_ = 0;
	if (first_exc)
		std::rethrow_exception(first_exc);
}

void
YaapSpillStore::EnsureLocalFile()
{
	if (local_file_ != nullptr)
		return;
	local_file_ = GetExecHostRuntimeOps().spill_local_create();
}

void
YaapSpillStore::EnsureSharedFile()
{
	if (shared_file_ >= 0)
		return;
	if (shared_fileset_ == nullptr)
		YaapThrowInternalError("pg_yaap: shared spill store missing SharedFileSet");
	if (shared_file_name_[0] == '\0')
	{
		static std::atomic<uint64_t> s_spill_file_seq{0};
		const uint64_t seq = s_spill_file_seq.fetch_add(1, std::memory_order_relaxed);
		std::snprintf(shared_file_name_, sizeof(shared_file_name_), "pg_yaap_spill_%d_%llu",
		              static_cast<int>(::getpid()),
		              static_cast<unsigned long long>(seq));
	}
	shared_file_ = GetExecHostRuntimeOps().spill_shared_create(shared_fileset_, shared_file_name_);
	if (shared_file_ <= 0)
		YaapThrowInternalError("pg_yaap: failed to create shared spill file");
}

int32_t
YaapSpillStore::OpenSharedReadFile(const char *file_name)
{
	if (shared_fileset_ == nullptr)
		YaapThrowInternalError("pg_yaap: shared spill read missing SharedFileSet");
	for (auto &entry : read_file_cache_)
	{
		if (entry.file >= 0 &&
		    std::strncmp(entry.file_name, file_name, sizeof(entry.file_name)) == 0)
		{
			entry.last_used = ++read_cache_clock_;
			return entry.file;
		}
	}

	ReadFileCacheEntry *victim = &read_file_cache_[0];
	for (auto &entry : read_file_cache_)
	{
		if (entry.file < 0)
		{
			victim = &entry;
			break;
		}
		if (entry.last_used < victim->last_used)
			victim = &entry;
	}
	const auto &ops = GetExecHostRuntimeOps();
	if (victim->file >= 0)
	{
		const int32_t old_f = victim->file;
		*victim = ReadFileCacheEntry{};
		ops.spill_shared_close(old_f);
	}
	const int32_t file = ops.spill_shared_open_read(shared_fileset_, file_name);
	if (file <= 0)
		YaapThrowInternalError("pg_yaap: failed to open shared spill file");
	victim->file = file;
	victim->last_used = ++read_cache_clock_;
	std::snprintf(victim->file_name, sizeof(victim->file_name), "%s", file_name);
	return file;
}

void
YaapSpillStore::WriteFileExact(int32_t file, const void *data, size_t size, int64_t offset)
{
	const auto &ops = GetExecHostRuntimeOps();
	const char *cursor = static_cast<const char *>(data);
	size_t remaining = size;
	int64_t write_offset = offset;
	while (remaining > 0)
	{
		int saved_errno = 0;
		const size_t chunk = std::min<size_t>(remaining, static_cast<size_t>(INT_MAX));
		const ssize_t written = ops.spill_shared_pwrite(
			file, cursor, chunk, write_offset, &saved_errno);
		if (written <= 0)
		{
			if (saved_errno == ENOSPC)
				YaapThrowError(YaapSqlState::kDiskFull,
				               "pg_yaap: failed to write shared spill file: %s",
				               std::strerror(saved_errno));
			YaapThrowError(YaapSqlState::kIoError,
			               "pg_yaap: failed to write shared spill file: %s",
			               saved_errno != 0 ? std::strerror(saved_errno) : "short write");
		}
		cursor += written;
		write_offset += written;
		remaining -= static_cast<size_t>(written);
	}
}

void
YaapSpillStore::ReadFileExact(int32_t file, void *data, size_t size, int64_t offset)
{
	const auto &ops = GetExecHostRuntimeOps();
	char *cursor = static_cast<char *>(data);
	size_t remaining = size;
	int64_t read_offset = offset;
	while (remaining > 0)
	{
		int saved_errno = 0;
		const ssize_t read = ops.spill_shared_pread(
			file, cursor, remaining, read_offset, &saved_errno);
		if (read <= 0)
		{
			if (read == 0)
				YaapThrowError(YaapSqlState::kDataCorrupted,
				               "pg_yaap: unexpected EOF reading shared spill file");
			YaapThrowError(YaapSqlState::kIoError,
			               "pg_yaap: failed to read shared spill file: %s",
			               saved_errno != 0 ? std::strerror(saved_errno) : "short read");
		}
		cursor += read;
		read_offset += read;
		remaining -= static_cast<size_t>(read);
	}
}

void
YaapSpillStore::WriteBlock(const void *header,
                           size_t header_size,
                           const void *payload,
                           uint64_t payload_size,
                           YaapSpillExtent *extent)
{
	if (extent == nullptr)
		YaapThrowInternalError("pg_yaap: spill write requires an output extent");
	pipeline::YaapTraceWaitScope wait_scope = pipeline::YaapTraceWaitBegin(
		pipeline::YaapTraceCategory::IO,
		pipeline::YaapTraceWaitKind::SPILL_WRITE,
		header_size + payload_size);
	if (shared_fileset_ != nullptr)
	{
		EnsureSharedFile();
		const uint64_t start_offset = shared_write_offset_;
		WriteFileExact(shared_file_, header, header_size, static_cast<int64_t>(start_offset));
		if (payload_size > 0)
			WriteFileExact(shared_file_,
			               payload,
			               static_cast<size_t>(payload_size),
			               static_cast<int64_t>(start_offset + header_size));
		extent->fileno = 0;
		extent->offset = start_offset;
		extent->bytes = header_size + payload_size;
		std::memcpy(extent->file_name, shared_file_name_, sizeof(extent->file_name));
		shared_write_offset_ += extent->bytes;
		pipeline::YaapTraceWaitEnd(&wait_scope);
		return;
	}

	EnsureLocalFile();
	int32_t fileno = 0;
	int64_t offset = 0;
	GetExecHostRuntimeOps().spill_local_tell_and_write(
		local_file_,
		header,
		header_size,
		payload,
		static_cast<size_t>(payload_size),
		&fileno,
		&offset);
	extent->fileno = fileno;
	extent->offset = static_cast<uint64_t>(offset);
	extent->bytes = header_size + payload_size;
	std::memset(extent->file_name, 0, sizeof(extent->file_name));
	pipeline::YaapTraceWaitEnd(&wait_scope);
}

bool
YaapSpillStore::PrefetchBlock(const YaapSpillExtent &extent)
{
	if (shared_fileset_ == nullptr || extent.file_name[0] == '\0' || extent.bytes == 0 ||
	    extent.bytes > INT_MAX || extent.offset > static_cast<uint64_t>(INT64_MAX) - extent.bytes)
		return false;
	pipeline::YaapTraceWaitScope wait_scope = pipeline::YaapTraceWaitBegin(
		pipeline::YaapTraceCategory::IO,
		pipeline::YaapTraceWaitKind::SPILL_PREFETCH,
		extent.bytes);
	const int32_t file = OpenSharedReadFile(extent.file_name);
	const bool ok = GetExecHostRuntimeOps().spill_shared_prefetch(
		file, static_cast<int64_t>(extent.offset), static_cast<int64_t>(extent.bytes));
	pipeline::YaapTraceWaitEnd(&wait_scope);
	return ok;
}

void
YaapSpillStore::ReadBlock(const YaapSpillExtent &extent,
                          void *header,
                          size_t header_size,
                          void *payload,
                          uint64_t payload_size)
{
	pipeline::YaapTraceWaitScope wait_scope = pipeline::YaapTraceWaitBegin(
		pipeline::YaapTraceCategory::IO,
		pipeline::YaapTraceWaitKind::SPILL_READ,
		header_size + payload_size);
	if (extent.file_name[0] != '\0')
	{
		if (shared_fileset_ == nullptr)
			YaapThrowInternalError("pg_yaap: shared spill read missing SharedFileSet");
		int32_t file = -1;
		if (shared_file_ >= 0 &&
		    std::strncmp(extent.file_name, shared_file_name_, sizeof(extent.file_name)) == 0)
			file = shared_file_;
		else
			file = OpenSharedReadFile(extent.file_name);
		ReadFileExact(file, header, header_size, static_cast<int64_t>(extent.offset));
		if (payload_size > 0)
			ReadFileExact(file,
			              payload,
			              static_cast<size_t>(payload_size),
			              static_cast<int64_t>(extent.offset + header_size));
		pipeline::YaapTraceWaitEnd(&wait_scope);
		return;
	}

	if (local_file_ == nullptr)
		YaapThrowInternalError("pg_yaap: attempted to read local spill without an open file");
	GetExecHostRuntimeOps().spill_local_seek_and_read(
		local_file_,
		extent.fileno,
		static_cast<int64_t>(extent.offset),
		header,
		header_size,
		payload,
		static_cast<size_t>(payload_size));
	pipeline::YaapTraceWaitEnd(&wait_scope);
}

}  /* namespace buffer */
}  /* namespace pg_yaap */
