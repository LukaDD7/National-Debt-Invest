# 结果字段字典

## observations.parquet

- `observation_date`：原始序列观察日期，不等于市场可得日。
- `value`：原始单位数值；利率为百分数，ETF 为美元/股。
- `available_date`：该轨道下决策截止时可用日期。
- `source_id/series/track/availability_basis/realtime_start`：来源、内部名、轨道、可得性规则与 ALFRED 存档日。

## common_stream.parquet

- `observation_date`：共同观察日期；`first_emitted_on`：十列均可用后的实际发射日。
- `sequence_id/sequence_position`：长缺口分段及段内位置。
- 八个 emission 列为说明书 5.1 公式结果；`dy10/dy30` 单位为 BP。

## decision_features.parquet

- `decision_date`：纽约 23:59 决策对应的 XNYS 日期。
- `common_observation_date`：最新共同观察日；`feature_max_available_date`：其实际发射日。
- `feature_valid/invalid_reason`：信号有效性及 stale、窗口不足等原因。
- BASIC/MACRO 列严格按说明书 5.2；标签和未来字段不在此表。

## labels.parquet

- `target/horizon`：y30、y10（BP）或 tlt（小数回报），h=1/5/10/20。
- `entry_date/exit_date`：下一 XNYS 开盘和 t+h+1 退出开盘。
- `label_available_date`：标签成熟可得日；`eligible/invalid_reason`：端点完整性及排除原因。

## predictions.parquet

- `fold/split`：模型年及 validation、historical_oos 或 review_2026。
- `model/parameter/target/horizon`：冻结实验矩阵坐标。
- `prediction/actual/valid`：预测、实现值和有效性。
- `state_probs`：当时在线概率 JSON；`artifact_hash`：逐折模型文件 SHA-256。

## daily_nav.parquet / orders.parquet / cycle_returns.parquet

- `pretrade_nav/posttrade_nav`：开盘持有收益后、交易费用前后的美元净值。
- `position_before/position_after`：0/1 仓位；`gross_pnl/fee/net_pnl/daily_return`：账本分解。
- `actual_open/dividend`：真实开盘与 ex-date 分配；`signal_time/predicted_value/trade_reason`：信号追溯。
- `cost_bp/cash_opportunity_cost`：费用和现金敏感性维度。

## forecast_metrics.csv / paired_tests.csv

- `RMSE/MAE/R2_OOS/IC/directional_accuracy/bias`：说明书 11.1 指标。
- 配对 `effect`：基线平方误差减候选平方误差，正值有利候选；`ci_lower/ci_upper`：20 日块 bootstrap 95% 区间。

## trade_metrics.csv / paired_trade_tests.csv

- 收益、CAGR、波动、Sharpe、Sortino、回撤、Calmar、CVaR、交易、持仓、换手、费用、年度收益、BH beta/HAC 截距。
- 配对交易 `effect`：候选减基线的日净收益均值及 95% 区间。

## states 与外部验证

- `state_probabilities`：仅新共同观察推进的在线过滤概率和 log norm。
- `state_profiles/state_alignment`：概率加权画像与仅用于报告的跨折对齐。
- `state_tests/external_state_tests/state_semantics`：Känzig、EIA、INDPRO、CPI 关联、样本量、区间和 Holm 结果；不作因果命名。
