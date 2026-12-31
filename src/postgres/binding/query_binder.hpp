#pragma once

#include "optimizer/logical_operator.hpp"
#include "types/external_type.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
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

struct WindowSemanticKeys {
	std::vector<std::string> raw_arg_keys;
	std::string raw_filter_key;
};

struct BinderSharedState {
	size_t next_table_index = 0;
	std::vector<uint32_t> referenced_relids;
	std::vector<uint32_t> extra_func_acls;
	bool uses_temp_table = false;
	bool saw_host_adapter = false;
	int expr_depth = 0;
	int query_depth = 0;
	std::unordered_map<size_t, std::vector<std::string>> output_semantic_keys;
	std::unordered_map<size_t, std::vector<std::string>> raw_group_keys;
	std::unordered_map<size_t, std::vector<std::string>> raw_aggregate_keys;
	std::unordered_map<size_t, std::vector<WindowSemanticKeys>> window_semantic_keys;

	void RollbackTableIndexesFrom(size_t threshold) noexcept
	{
		auto erase_from = [threshold](auto &m) {
			for (auto it = m.begin(); it != m.end();)
			{
				if (it->first >= threshold)
					it = m.erase(it);
				else
					++it;
			}
		};
		erase_from(output_semantic_keys);
		erase_from(raw_group_keys);
		erase_from(raw_aggregate_keys);
		erase_from(window_semantic_keys);
	}
};

enum class BindQueryMode : uint8_t {
	NORMAL = 0,
	PRESERVE_THROWING_TLIST = 1,
	SIMPLIFIED_EXISTS = 2,
};

class QueryBinder {
public:
	explicit QueryBinder(yaap::core::TypeRegistry &type_registry,
						 QueryBinder *parent = nullptr,
						 ::ParamListInfoData *bound_params = nullptr);
	~QueryBinder() = default;

	std::unique_ptr<yaap::LogicalOperator> BindQuery(const ::Query *pg_query,
													 BindQueryMode mode = BindQueryMode::NORMAL);
	yaap::TableIndex GenerateTableIndex();
	yaap::core::TypeRegistry &GetTypeRegistry() noexcept { return type_registry_; }
	const BinderSharedState &SharedState() const noexcept { return *shared_state_; }
	BinderSharedState &SharedState() noexcept { return *shared_state_; }
	const std::vector<uint32_t> &ReferencedRelids() const noexcept { return shared_state_->referenced_relids; }
	const std::vector<uint32_t> &ExtraFuncAcls() const noexcept { return shared_state_->extra_func_acls; }
	bool UsesTempTable() const noexcept { return shared_state_->uses_temp_table; }
	bool SawHostAdapterBound() const noexcept { return shared_state_->saw_host_adapter; }
	void NoteHostAdapterBound() noexcept { shared_state_->saw_host_adapter = true; }
	bool IsNullableRtIndex(int rtindex) const { return nullable_rtis_.count(rtindex) > 0; }
	void CollectOuterScopeTables(std::set<size_t> &out) const;

private:
	void RecordReferencedRelid(uint32_t relid);
	void ValidateRtable(::List *rtable);
	QueryBinder MakeUncorrelatedSubBinder();
	std::unique_ptr<yaap::LogicalRecursiveCTE> BindRecursiveCte(::CommonTableExpr *cte);
	std::unique_ptr<yaap::LogicalOperator> BindFromExprList(::List *fromlist);
	std::unique_ptr<yaap::LogicalOperator> BindFromNode(::Node *pg_node);
	std::unique_ptr<yaap::LogicalOperator> BindSetOperation(const ::Query *pg_query, ::Node *setop_node);
	std::unique_ptr<yaap::Expression> BindExpression(::Node *pg_expr);
	std::unique_ptr<yaap::Expression> BindCallableOrOperatorExpr(::Node *pg_expr, bool in_filter_truth_ctx);
	std::unique_ptr<yaap::Expression> BindArrayOrRowExpr(::Node *pg_expr);
	std::unique_ptr<yaap::Expression> BindFilterExpression(::Node *pg_expr);
	void VerifyImmutableConstNumericFits128Bit(
		::Node *pg_expr,
		uint32_t func_oid,
		uint32_t result_type_oid,
		const ::List *args,
		bool delegate_eval_error);
	void VerifyImmutableConstExprNode(::Node *pg_expr, uint32_t result_type_oid);
	std::unique_ptr<yaap::BoundConstantExpression> BindConstNode(const ::Const *con);
	std::unique_ptr<yaap::BoundConstantExpression> BindConstDatum(
		uint32_t type_oid, int32_t typmod, uint32_t collid, uintptr_t datum_bits, bool is_null);
	::Node *SubstitutePulledUpConsts(::Node *pg_expr) const;
	void CollectPulledUpSubqueryConsts(int rtindex, const ::Query *subq, const QueryBinder &child_binder);
	void PruneNullablePulledUpConsts();

	std::unique_ptr<yaap::Expression> TryBindGroupingSetSortGroupRef(uint32_t sortgroupref) const;
	std::unique_ptr<yaap::LogicalOperator> BindGroupingSetsAggregate(
		const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> &input);
	std::unique_ptr<yaap::LogicalOperator> BindAggregate(
		const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindHaving(
		const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindWindow(
		const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindProjection(
		const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindDistinct(
		const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindOrder(
		const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);
	std::unique_ptr<yaap::LogicalOperator> BindLimit(
		const ::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input);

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
	std::shared_ptr<BinderSharedState> shared_state_;
	std::vector<PgBoundColumnEntry> pg_bindings_;
	std::set<int> nullable_rtis_;
	std::map<std::pair<int, int>, ::Const *> pulled_up_rte_consts_;
	bool substituting_pulled_up_consts_ = false;
	bool in_filter_truth_context_ = false;
	bool has_grouping_sets_ = false;
	struct GroupingSetRefBinding {
		yaap::ColumnBinding binding;
		std::string name;
		yaap::core::LogicalType type;
	};
	std::unordered_map<Index, GroupingSetRefBinding> grouping_set_ref_bindings_;
	std::set<const ::Node *> verified_const_numeric_nodes_;
	bool preserve_targetlist_throwing_exprs_ = false;
	bool binding_setop_leaf_ = false;
	int in_values_expr_depth_ = 0;
};

}  // namespace yaap::postgres
