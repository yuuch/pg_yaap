# Benchmark Methodology & Records Index

The detailed benchmark methodology and per-query results have moved under [docs/benchmarks/](benchmarks/README.md):

- **Overview & Shared Methodology:** [benchmarks/README.md](benchmarks/README.md)
- **TPC-H SF10 (Gemini Neon best-tuned per engine):** [benchmarks/tpch-sf10.md](benchmarks/tpch-sf10.md) · Tuning logs: [`pg_yaap`](pg_yaap_tpch_sf10_tuning.md) · [`pg_duckdb`](pg_duckdb_tpch_sf10_tuning.md)
- **TPC-H SF100 (Aliyun ECS 64-core EPYC, Warm & Cold):** [benchmarks/tpch-sf100-aliyun-ecs.md](benchmarks/tpch-sf100-aliyun-ecs.md) · Script: [`../scripts/bench_sf100_4pass.sh`](../scripts/bench_sf100_4pass.sh)
- **TPC-DS SF10 (Controlled PG 18.3 baseline):** [benchmarks/tpcds-sf10.md](benchmarks/tpcds-sf10.md)
- **TPC-DS SF100 (Controlled PG 18.3 baseline):** [benchmarks/tpcds-sf100.md](benchmarks/tpcds-sf100.md)

*(Q18 Execution Trace: [execution_trace.md](execution_trace.md) · [traces/tpch_sf10_q18_trace.json](traces/tpch_sf10_q18_trace.json).)*
