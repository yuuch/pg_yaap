#pragma once

/*
 * postgres/compat/pg_catalog_raii.hpp
 *
 * PostgreSQL catalog / relcache / syscache / List* RAII wrappers for use
 * strictly within src/postgres/. Must NEVER be included by src/executor/.
 */

#include "postgres/compat/pg_cpp_guard.hpp"

extern "C" {
#include "access/relation.h"
#include "access/table.h"
#include "nodes/pg_list.h"
#include "utils/rel.h"
#include "utils/syscache.h"
}

namespace yaap::postgres {

/* RAII guard for relation_open()/relation_close(), table_open()/table_close(),
 * and RelationIdGetRelation()/RelationClose(). */
class ScopedRelation {
public:
	ScopedRelation() noexcept = default;

	static ScopedRelation Open(Oid relid, LOCKMODE lockmode)
	{
		Relation rel = InvokePgKernelCall([&]() { return relation_open(relid, lockmode); });
		return ScopedRelation(rel, lockmode, CloseKind::kRelation);
	}

	static ScopedRelation OpenTable(Oid relid, LOCKMODE lockmode)
	{
		Relation rel = InvokePgKernelCall([&]() { return table_open(relid, lockmode); });
		return ScopedRelation(rel, lockmode, CloseKind::kTable);
	}

	/* Opens relid with lockmode and closes with NoLock so the lock is retained until EOX. */
	static ScopedRelation OpenRetainLock(Oid relid, LOCKMODE lockmode)
	{
		Relation rel = InvokePgKernelCall([&]() { return relation_open(relid, lockmode); });
		return ScopedRelation(rel, NoLock, CloseKind::kRelation);
	}

	static ScopedRelation FromRelcache(Oid relid)
	{
		Relation rel = InvokePgKernelCall([&]() { return RelationIdGetRelation(relid); });
		return ScopedRelation(rel, NoLock, CloseKind::kRelcache);
	}

	ScopedRelation(const ScopedRelation &) = delete;
	ScopedRelation &operator=(const ScopedRelation &) = delete;

	ScopedRelation(ScopedRelation &&other) noexcept
		: rel_(other.rel_),
		  lockmode_(other.lockmode_),
		  close_kind_(other.close_kind_)
	{
		other.rel_ = nullptr;
	}

	ScopedRelation &operator=(ScopedRelation &&other) noexcept
	{
		if (this != &other)
		{
			Close();
			rel_ = other.rel_;
			lockmode_ = other.lockmode_;
			close_kind_ = other.close_kind_;
			other.rel_ = nullptr;
		}
		return *this;
	}

	~ScopedRelation() noexcept { Close(); }

	Relation get() const noexcept { return rel_; }
	explicit operator bool() const noexcept { return rel_ != nullptr; }

	void Close() noexcept
	{
		if (rel_ == nullptr)
			return;
		Relation r = rel_;
		const LOCKMODE lm = lockmode_;
		const CloseKind ck = close_kind_;
		rel_ = nullptr;
		InvokePgCleanupNoThrow([r, lm, ck]() {
			switch (ck)
			{
				case CloseKind::kTable:
					table_close(r, lm);
					break;
				case CloseKind::kRelation:
					relation_close(r, lm);
					break;
				case CloseKind::kRelcache:
					RelationClose(r);
					break;
			}
		});
	}

private:
	enum class CloseKind : uint8_t {
		kRelation = 0,
		kTable = 1,
		kRelcache = 2,
	};

	ScopedRelation(Relation rel, LOCKMODE lockmode, CloseKind close_kind) noexcept
		: rel_(rel), lockmode_(lockmode), close_kind_(close_kind)
	{
	}

	Relation rel_ = nullptr;
	LOCKMODE lockmode_ = NoLock;
	CloseKind close_kind_ = CloseKind::kRelation;
};

/* RAII guard for SearchSysCache*() / ReleaseSysCache(). */
class ScopedSysCacheTuple {
public:
	ScopedSysCacheTuple() noexcept = default;
	explicit ScopedSysCacheTuple(HeapTuple tup) noexcept : tup_(tup) {}

	static ScopedSysCacheTuple Search1(int cacheId, Datum key1)
	{
		return ScopedSysCacheTuple(
			InvokePgKernelCall([&]() {
#if PG_VERSION_NUM >= 190000
				return SearchSysCache1(static_cast<SysCacheIdentifier>(cacheId), key1);
#else
				return SearchSysCache1(cacheId, key1);
#endif
			}));
	}

	static ScopedSysCacheTuple Search3(int cacheId, Datum key1, Datum key2, Datum key3)
	{
		return ScopedSysCacheTuple(
			InvokePgKernelCall([&]() {
#if PG_VERSION_NUM >= 190000
				return SearchSysCache3(static_cast<SysCacheIdentifier>(cacheId), key1, key2, key3);
#else
				return SearchSysCache3(cacheId, key1, key2, key3);
#endif
			}));
	}

	ScopedSysCacheTuple(const ScopedSysCacheTuple &) = delete;
	ScopedSysCacheTuple &operator=(const ScopedSysCacheTuple &) = delete;

	ScopedSysCacheTuple(ScopedSysCacheTuple &&other) noexcept : tup_(other.tup_)
	{
		other.tup_ = nullptr;
	}

	ScopedSysCacheTuple &operator=(ScopedSysCacheTuple &&other) noexcept
	{
		if (this != &other)
		{
			Reset();
			tup_ = other.tup_;
			other.tup_ = nullptr;
		}
		return *this;
	}

	~ScopedSysCacheTuple() noexcept { Reset(); }

	HeapTuple get() const noexcept { return tup_; }
	bool valid() const noexcept { return tup_ != nullptr; }
	explicit operator bool() const noexcept { return tup_ != nullptr; }

	void Reset() noexcept
	{
		if (tup_ != nullptr)
		{
			HeapTuple t = tup_;
			tup_ = nullptr;
			InvokePgCleanupNoThrow([t]() { ReleaseSysCache(t); });
		}
	}

private:
	HeapTuple tup_ = nullptr;
};

/* RAII guard for PostgreSQL List* cell spines returned by RelationGetIndexList() etc. */
class ScopedPgList {
public:
	ScopedPgList() noexcept = default;
	explicit ScopedPgList(List *list) noexcept : list_(list) {}

	ScopedPgList(const ScopedPgList &) = delete;
	ScopedPgList &operator=(const ScopedPgList &) = delete;

	ScopedPgList(ScopedPgList &&other) noexcept : list_(other.list_)
	{
		other.list_ = NIL;
	}

	ScopedPgList &operator=(ScopedPgList &&other) noexcept
	{
		if (this != &other)
		{
			Reset();
			list_ = other.list_;
			other.list_ = NIL;
		}
		return *this;
	}

	~ScopedPgList() noexcept { Reset(); }

	List *get() const noexcept { return list_; }

	void Reset() noexcept
	{
		if (list_ != NIL)
		{
			List *l = list_;
			list_ = NIL;
			InvokePgCleanupNoThrow([l]() { list_free(l); });
		}
	}

private:
	List *list_ = NIL;
};

/* Reference-bound RAII guard for a List* field populated incrementally across PG calls. */
class ScopedPgListRef {
public:
	explicit ScopedPgListRef(List *&list_ref) noexcept : list_ref_(&list_ref) {}

	ScopedPgListRef(const ScopedPgListRef &) = delete;
	ScopedPgListRef &operator=(const ScopedPgListRef &) = delete;

	~ScopedPgListRef() noexcept { Reset(); }

	void Reset() noexcept
	{
		if (list_ref_ != nullptr && *list_ref_ != NIL)
		{
			List *l = *list_ref_;
			*list_ref_ = NIL;
			InvokePgCleanupNoThrow([l]() { list_free(l); });
		}
	}

private:
	List **list_ref_ = nullptr;
};

}  // namespace yaap::postgres
