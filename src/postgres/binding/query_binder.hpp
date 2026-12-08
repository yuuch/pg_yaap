#pragma once

#include "optimizer/logical_operator.hpp"
#include "types/external_type.hpp"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

extern "C" {
struct CommonTableExpr;
struct Const;
struct List;
struct Node;
struct ParamListInfoData;
struct Query;
struct RangeTblEntry;
struct Var;
}

namespace yaap::postgres {

struct PgBindingKey {
	int varlevelsup = 0;
	int varno = 0;
	int varattno = 0;
};

struct PgBoundColumnEntry {
	PgBindingKey key;
	yaap::ColumnBinding binding;
	yaap::core::LogicalType logical_type;
};

struct ActiveRecursiveCteEntry {
	::CommonTableExpr *cte = nullptr;
	yaap::TableIndex final_cte_index{0};
	yaap::TableIndex working_cte_index{0};
	std::string cte_name;
	std::vector<std::string> output_names;
	std::vector<yaap::core::LogicalType> output_types;
	bool is_self_scope = false;
};

class QueryBinder {
public:
	explicit QueryBinder(yaap::core::TypeRegistry &type_registry,
						 QueryBinder *parent = nullptr,
						 ::ParamListInfoData *bound_params = nullptr);
	~QueryBinder() = default;

	std::unique_ptr<yaap::LogicalOperator> BindQuery(::Query *pg_query);
	yaap::TableIndex GenerateTableIndex();
	yaap::core::TypeRegistry &GetTypeRegistry() noexcept { return type_registry_; }
	const std::vector<uint32_t> &ReferencedRelids() const noexcept { return *referenced_relids_; }
	bool UsesTempTable() const noexcept { return *uses_temp_table_; }
	bool IsNullableRtIndex(int rtindex) const { return nullable_rtis_.count(rtindex) > 0; }

private:
	void RecordReferencedRelid(uint32_t relid);
	void ValidateRtable(::List *rtable);
	QueryBinder MakeUncorrelatedSubBinder();
	std::unique_ptr<yaap::LogicalRecursiveCTE> BindRecursiveCte(::CommonTableExpr *cte);
	std::unique_ptr<yaap::LogicalOperator> BindFromExprList(::List *fromlist);
	std::unique_ptr<yaap::LogicalOperator> BindFromNode(::Node *pg_node);
	std::unique_ptr<yaap::LogicalOperator> BindSetOperation(::Query *pg_query, ::Node *setop_node);
	std::unique_ptr<yaap::Expression> BindExpression(::Node *pg_expr);
	std::unique_ptr<yaap::BoundConstantExpression> BindConstNode(const ::Const *con);
	std::unique_ptr<yaap::BoundConstantExpression> BindConstDatum(
		uint32_t type_oid, int32_t typmod, uint32_t collid, uintptr_t datum_bits, bool is_null);

	std::unique_ptr<yaap::LogicalOperator> BindAggregate(
		::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindHaving(
		::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindWindow(
		::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindProjection(
		::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindDistinct(
		::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindOrder(
		::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindLimit(
		::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);

	::RangeTblEntry *GetRte(int rtindex);
	::RangeTblEntry *GetRte(::Var *var);
	std::string GetRteName(int rtindex);
	std::string GetRteName(::Var *var);
	std::string GetColumnName(::Var *var);
	yaap::ColumnBinding BindBaseColumn(::Var *var);
	yaap::ColumnBinding GetBaseColumnBinding(::Var *var);
	bool TryLookupRegisteredColumnType(::Var *var, yaap::core::LogicalType &out_lt);
	size_t EstimateBaseCardinality(::RangeTblEntry *rte);
	void RegisterOutputBindings(int rtindex, ::RangeTblEntry *rte, yaap::LogicalOperator *plan);
	void PropagateUnaryCardinality(yaap::LogicalOperator &op);
	void PropagateCrossProductCardinality(yaap::LogicalCrossProduct &op);

	yaap::core::TypeRegistry &type_registry_;
	QueryBinder *parent_ = nullptr;
	::ParamListInfoData *bound_params_ = nullptr;
	::List *rtable_ = nullptr;
	/* rteperminfos of the query rtable_ belongs to: RTEPermissionInfo.selectedCols tells which
	 * relation columns the parse tree references. */
	::List *rteperminfos_ = nullptr;
	std::vector<std::vector<::CommonTableExpr *>> cte_scopes_;
	std::vector<ActiveRecursiveCteEntry> active_recursive_ctes_;
	std::vector<::Node *> case_test_arg_stack_;
	size_t next_table_index_ = 0;
	std::vector<PgBoundColumnEntry> pg_bindings_;
	std::set<int> nullable_rtis_;
	std::vector<uint32_t> owned_referenced_relids_;
	std::vector<uint32_t> *referenced_relids_ = &owned_referenced_relids_;
	bool owned_uses_temp_table_ = false;
	bool *uses_temp_table_ = &owned_uses_temp_table_;
};

}  // namespace yaap::postgres
