#include "postgres/compat/pg_yaap_postgres.h"
extern "C" {
#include "storage/buffile.h"
#include "storage/fd.h"
#include "storage/fileset.h"
#include "utils/elog.h"
#include "utils/wait_event.h"
}

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>

#include "buffer_manager/yaap_spill_store.hpp"
#include "common/trace_probe.hpp"

#include <atomic>
#include <unistd.h>
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace buffer {

YaapSpillStore::YaapSpillStore(MemoryContext context)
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
YaapSpillStore::AttachSharedFileSet(SharedFileSet *fileset)
{
	if (HasOpenStorage())
		YAAP_ERROR("pg_yaap: cannot attach SharedFileSet after spill storage creation");
	shared_fileset_ = fileset;
	/* Generate a process-unique spill filename lazily in EnsureSharedFile()
	 * unless SetSharedFileName() explicitly overrides it. */
	shared_file_name_[0] = '\0';
}

void
YaapSpillStore::DeleteSharedFile(const char *file_name)
{
	if (shared_fileset_ != nullptr && file_name != nullptr && file_name[0] != '\0')
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			(void) FileSetDelete(&shared_fileset_->fs, file_name, false);
		});
	}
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
	std::exception_ptr first_exc;
	if (local_file_ != nullptr)
	{
		BufFile *bf = local_file_;
		local_file_ = nullptr;
		try
		{
			yaap::postgres::InvokePgKernelCall([&]() { BufFileClose(bf); });
		}
		catch (...)
		{
			if (!first_exc)
				first_exc = std::current_exception();
		}
	}
	if (shared_file_ >= 0)
	{
		const File sf = shared_file_;
		shared_file_ = -1;
		try
		{
			yaap::postgres::InvokePgKernelCall([&]() { FileClose(sf); });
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
			const File cf = entry.file;
			entry = ReadFileCacheEntry{};
			try
			{
				yaap::postgres::InvokePgKernelCall([&]() { FileClose(cf); });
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
	local_file_ = yaap::postgres::InvokePgKernelCall([]() {
		return BufFileCreateTemp(true);
	});
}

void
YaapSpillStore::EnsureSharedFile()
{
	if (shared_file_ >= 0)
		return;
	if (shared_fileset_ == nullptr)
		YAAP_ERROR("pg_yaap: shared spill store missing SharedFileSet");
	if (shared_file_name_[0] == '\0')
	{
		static std::atomic<uint64_t> s_spill_file_seq{0};
		const uint64_t seq = s_spill_file_seq.fetch_add(1, std::memory_order_relaxed);
		std::snprintf(shared_file_name_, sizeof(shared_file_name_), "pg_yaap_spill_%d_%llu",
			static_cast<int>(getpid()),
			static_cast<unsigned long long>(seq));
	}
	shared_file_ = yaap::postgres::InvokePgKernelCall([&]() {
		return FileSetCreate(&shared_fileset_->fs, shared_file_name_);
	});
	if (shared_file_ <= 0)
		YAAP_ERROR("pg_yaap: failed to create shared spill file");
}

File
YaapSpillStore::OpenSharedReadFile(const char *file_name)
{
	if (shared_fileset_ == nullptr)
		YAAP_ERROR("pg_yaap: shared spill read missing SharedFileSet");
	for (auto &entry : read_file_cache_)
	{
		if (entry.file >= 0 && std::strncmp(entry.file_name, file_name,
												 sizeof(entry.file_name)) == 0)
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
	if (victim->file >= 0)
	{
		const File old_f = victim->file;
		*victim = ReadFileCacheEntry{};
		yaap::postgres::InvokePgKernelCall([&]() { FileClose(old_f); });
	}
	File file = yaap::postgres::InvokePgKernelCall([&]() {
		return FileSetOpen(&shared_fileset_->fs, file_name, O_RDONLY | PG_BINARY);
	});
	if (file <= 0)
		YAAP_ERROR("pg_yaap: failed to open shared spill file");
	victim->file = file;
	victim->last_used = ++read_cache_clock_;
	std::snprintf(victim->file_name, sizeof(victim->file_name), "%s", file_name);
	return file;
}

void
YaapSpillStore::WriteFileExact(File file, const void *data, size_t size, off_t offset)
{
	const char *cursor = static_cast<const char *>(data);
	size_t remaining = size;
	off_t write_offset = offset;
	while (remaining > 0)
	{
		int saved_errno = 0;
		const size_t chunk = std::min<size_t>(remaining, static_cast<size_t>(INT_MAX));
		const ssize_t written = yaap::postgres::InvokePgKernelCall([&]() {
			errno = 0;
			const ssize_t rc = PG_YAAP_FILE_WRITE(file,
				cursor,
				chunk,
				write_offset,
				WAIT_EVENT_BUFFILE_WRITE);
			if (rc <= 0)
				saved_errno = errno;
			return rc;
		});
		if (written <= 0)
		{
			if (saved_errno == ENOSPC)
				YAAP_ERROR_CODE(ERRCODE_DISK_FULL,
					"pg_yaap: failed to write shared spill file: %s",
					std::strerror(saved_errno));
			YAAP_ERROR_CODE(ERRCODE_IO_ERROR,
				"pg_yaap: failed to write shared spill file: %s",
				saved_errno != 0 ? std::strerror(saved_errno) : "short write");
		}
		cursor += written;
		write_offset += written;
		remaining -= static_cast<size_t>(written);
	}
}

void
YaapSpillStore::ReadFileExact(File file, void *data, size_t size, off_t offset)
{
	char *cursor = static_cast<char *>(data);
	size_t remaining = size;
	off_t read_offset = offset;
	while (remaining > 0)
	{
		int saved_errno = 0;
		const ssize_t read = yaap::postgres::InvokePgKernelCall([&]() {
			errno = 0;
			const ssize_t rc = FileRead(file,
				cursor,
				remaining,
				read_offset,
				WAIT_EVENT_BUFFILE_READ);
			if (rc <= 0)
				saved_errno = errno;
			return rc;
		});
		if (read <= 0)
		{
			if (read == 0)
				YAAP_ERROR_CODE(ERRCODE_DATA_CORRUPTED,
					"pg_yaap: unexpected EOF reading shared spill file");
			YAAP_ERROR_CODE(ERRCODE_IO_ERROR,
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
		YAAP_ERROR("pg_yaap: spill write requires an output extent");
	pipeline::YaapTraceWaitScope wait_scope = pipeline::YaapTraceWaitBegin(
		pipeline::YaapTraceCategory::IO,
		pipeline::YaapTraceWaitKind::SPILL_WRITE,
		header_size + payload_size);
	if (shared_fileset_ != nullptr)
	{
		EnsureSharedFile();
		const uint64_t start_offset = shared_write_offset_;
		WriteFileExact(shared_file_, header, header_size, static_cast<off_t>(start_offset));
		if (payload_size > 0)
			WriteFileExact(shared_file_,
				payload,
				static_cast<size_t>(payload_size),
				static_cast<off_t>(start_offset + header_size));
		extent->fileno = 0;
		extent->offset = start_offset;
		extent->bytes = header_size + payload_size;
		std::memcpy(extent->file_name, shared_file_name_, sizeof(extent->file_name));
		shared_write_offset_ += extent->bytes;
		pipeline::YaapTraceWaitEnd(&wait_scope);
		return;
	}

	EnsureLocalFile();
	int fileno = 0;
	off_t offset = 0;
	yaap::postgres::InvokePgKernelCall([&]() {
		BufFileTell(local_file_, &fileno, &offset);
		PG_YAAP_BUFFILE_WRITE(local_file_, header, header_size);
		if (payload_size > 0)
			PG_YAAP_BUFFILE_WRITE(local_file_, payload, static_cast<size_t>(payload_size));
	});
	extent->fileno = fileno;
	extent->offset = static_cast<uint64_t>(offset);
	extent->bytes = header_size + payload_size;
	std::memset(extent->file_name, 0, sizeof(extent->file_name));
	pipeline::YaapTraceWaitEnd(&wait_scope);
}

bool
YaapSpillStore::PrefetchBlock(const YaapSpillExtent &extent)
{
	/* FilePrefetch uses F_RDADVISE on macOS and POSIX_FADV_WILLNEED on
	 * supported Unix builds. Failure of this optional hint leaves the normal
	 * checked ReadBlock path responsible for reading and validating data. */
	if (shared_fileset_ == nullptr || extent.file_name[0] == '\0' || extent.bytes == 0 ||
		extent.bytes > INT_MAX || extent.offset > static_cast<uint64_t>(INT64_MAX) - extent.bytes)
		return false;
	pipeline::YaapTraceWaitScope wait_scope = pipeline::YaapTraceWaitBegin(
		pipeline::YaapTraceCategory::IO,
		pipeline::YaapTraceWaitKind::SPILL_PREFETCH,
		extent.bytes);
	const File file = OpenSharedReadFile(extent.file_name);
	const bool ok = yaap::postgres::InvokePgKernelCall([&]() {
		return FilePrefetch(file, static_cast<off_t>(extent.offset),
			static_cast<off_t>(extent.bytes), WAIT_EVENT_BUFFILE_READ) == 0;
	});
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
			YAAP_ERROR("pg_yaap: shared spill read missing SharedFileSet");
		File file = -1;
		if (shared_file_ >= 0 &&
			std::strncmp(extent.file_name, shared_file_name_, sizeof(extent.file_name)) == 0)
			file = shared_file_;
		else
			file = OpenSharedReadFile(extent.file_name);
		ReadFileExact(file, header, header_size, static_cast<off_t>(extent.offset));
		if (payload_size > 0)
			ReadFileExact(file,
				payload,
				static_cast<size_t>(payload_size),
				static_cast<off_t>(extent.offset + header_size));
		pipeline::YaapTraceWaitEnd(&wait_scope);
		return;
	}

	if (local_file_ == nullptr)
		YAAP_ERROR("pg_yaap: attempted to read local spill without an open file");
	const int seek_rc = yaap::postgres::InvokePgKernelCall([&]() {
		return BufFileSeek(local_file_, extent.fileno, static_cast<off_t>(extent.offset), SEEK_SET);
	});
	if (seek_rc != 0)
		YAAP_ERROR("pg_yaap: failed to seek local spill file");
	yaap::postgres::InvokePgKernelCall([&]() {
		PG_YAAP_BUFFILE_READ_EXACT(local_file_, header, header_size);
		if (payload_size > 0)
			PG_YAAP_BUFFILE_READ_EXACT(local_file_, payload, static_cast<size_t>(payload_size));
	});
	pipeline::YaapTraceWaitEnd(&wait_scope);
}

}  /* namespace buffer */
}  /* namespace pg_yaap */
