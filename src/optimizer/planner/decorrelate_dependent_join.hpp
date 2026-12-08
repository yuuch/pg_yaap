#pragma once

#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace yaap {

struct TableIndex;
class Expression;
class LogicalOperator;
class StatsProvider;

class DecorrelateDependentJoin {
public:
    explicit DecorrelateDependentJoin(const StatsProvider *stats_provider = nullptr);
    ~DecorrelateDependentJoin();

    std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan,
                                              bool* changed = nullptr);

private:
    std::unique_ptr<LogicalOperator> Rewrite(std::unique_ptr<LogicalOperator> plan,
                                             bool* changed);
    bool DecorrelateScalarAggregateJoin(std::unique_ptr<LogicalOperator>& plan);
    bool ContainsBlockingOperator(LogicalOperator* op) const;
    bool PushDownCorrelatedNode(std::unique_ptr<LogicalOperator>& plan,
                                const std::set<size_t>& allowed_tables,
                                std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownFilter(std::unique_ptr<LogicalOperator>& plan,
                        const std::set<size_t>& allowed_tables,
                        std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownProjection(std::unique_ptr<LogicalOperator>& plan,
                            const std::set<size_t>& allowed_tables,
                            std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownAggregate(std::unique_ptr<LogicalOperator>& plan,
                           const std::set<size_t>& allowed_tables,
                           std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownDistinct(std::unique_ptr<LogicalOperator>& plan,
                          const std::set<size_t>& allowed_tables,
                          std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownSetOperation(std::unique_ptr<LogicalOperator>& plan,
                              const std::set<size_t>& allowed_tables,
                              std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownOrder(std::unique_ptr<LogicalOperator>& plan,
                       const std::set<size_t>& allowed_tables,
                       std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownWindow(std::unique_ptr<LogicalOperator>& plan,
                        const std::set<size_t>& allowed_tables,
                        std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownLimit(std::unique_ptr<LogicalOperator>& plan,
                       const std::set<size_t>& allowed_tables,
                       std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownExpandRows(std::unique_ptr<LogicalOperator>& plan,
                            const std::set<size_t>& allowed_tables,
                            std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownJoin(std::unique_ptr<LogicalOperator>& plan,
                      const std::set<size_t>& allowed_tables,
                      std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownCrossProduct(std::unique_ptr<LogicalOperator>& plan,
                              const std::set<size_t>& allowed_tables,
                              std::vector<std::unique_ptr<Expression>>& lifted_filters);
    bool PushDownGet(std::unique_ptr<LogicalOperator>& plan,
                     const std::set<size_t>& allowed_tables,
                     std::vector<std::unique_ptr<Expression>>& lifted_filters);
    void ExtractCorrelatedExpressions(std::vector<std::unique_ptr<Expression>>& expressions,
                                      const std::set<size_t>& allowed_tables,
                                      std::vector<std::unique_ptr<Expression>>& lifted_filters);
    void SplitConjunctions(std::vector<std::unique_ptr<Expression>>& expressions);
    bool ExpressionReferencesAllowedTables(Expression* expression,
                                           const std::set<size_t>& allowed_tables) const;
    bool SubtreeHasCorrelatedReferences(LogicalOperator* op,
                                        const std::set<size_t>& allowed_tables) const;
    void InitializeTableIndexAllocator(LogicalOperator* plan);
    TableIndex AllocateTableIndex();
    void WrapZeroOnNullCountExpr(std::unique_ptr<Expression>& expr,
                                 const std::set<size_t>* table_filter = nullptr);
    void WrapZeroOnNullCountBindings(LogicalOperator* op,
                                     const std::set<size_t>* table_filter = nullptr);
    void WrapSubtreeZeroOnNullCountBindings(LogicalOperator* op,
                                            const std::set<size_t>* table_filter = nullptr);

    struct EmptyGroupFallback {
        size_t marker_table = 0;
        size_t marker_col = 0;
        std::unique_ptr<Expression> empty_expr;
    };

    bool FlattenDependentJoinWithDelimGet(
        std::unique_ptr<LogicalOperator>& plan,
        std::set<std::pair<size_t, size_t>>& out_zero_counts,
        std::map<std::pair<size_t, size_t>, EmptyGroupFallback>& out_empty_fallbacks);

    const StatsProvider *stats_provider_ = nullptr;
    size_t next_table_index_ = 0;
    std::set<std::pair<size_t, size_t>> zero_on_null_count_bindings_;
    std::map<std::pair<size_t, size_t>, EmptyGroupFallback> empty_group_fallback_bindings_;
};

} // namespace yaap
