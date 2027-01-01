#pragma once

#include <cstddef>
#include <cstdint>

#include "common/exec_host_runtime.hpp"
#include "common/memory.hpp"

namespace pg_yaap {
namespace buffer {

struct YaapSpillExtent {
	int32_t fileno = 0;
	uint64_t offset = 0;
	uint64_t bytes = 0;
	char file_name[64] = {0};
};

class YaapSpillStore : public PgMemoryContextObject {
public:
	explicit YaapSpillStore(YaapMemoryContext context);
	~YaapSpillStore();

	YaapSpillStore(const YaapSpillStore &) = delete;
	YaapSpillStore &operator=(const YaapSpillStore &) = delete;

	void AttachSharedFileSet(YaapSpillFileSet *fileset);
	void DeleteSharedFile(const char *file_name);
	bool HasOpenStorage() const;
	void Close();

	void WriteBlock(const void *header,
	                size_t header_size,
	                const void *payload,
	                uint64_t payload_size,
	                YaapSpillExtent *extent);
	/* Advisory OS-cache prefetch; does not allocate/reload a shared segment. */
	bool PrefetchBlock(const YaapSpillExtent &extent);
	void ReadBlock(const YaapSpillExtent &extent,
	               void *header,
	               size_t header_size,
	               void *payload,
	               uint64_t payload_size);

private:
	static constexpr uint32_t kReadFileCacheEntries = 8;
	struct ReadFileCacheEntry {
		int32_t file = -1;
		uint64_t last_used = 0;
		char file_name[64] = {0};
	};
	int32_t OpenSharedReadFile(const char *file_name);
	void EnsureLocalFile();
	void EnsureSharedFile();
	static void WriteFileExact(int32_t file, const void *data, size_t size, int64_t offset);
	static void ReadFileExact(int32_t file, void *data, size_t size, int64_t offset);

	YaapSpillFileSet *shared_fileset_ = nullptr;
	void *local_file_ = nullptr;
	int32_t shared_file_ = -1;
	uint64_t shared_write_offset_ = 0;
	uint64_t read_cache_clock_ = 0;
	ReadFileCacheEntry read_file_cache_[kReadFileCacheEntries]{};
	char shared_file_name_[64] = {0};
};

}  /* namespace buffer */
}  /* namespace pg_yaap */
