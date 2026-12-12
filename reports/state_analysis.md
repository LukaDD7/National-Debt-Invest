# 状态画像与外部验证汇总

| track | run_id | MODEL | STATE_ASSOCIATION |
| --- | --- | --- | --- |
| pit | pit_20261212T123847Z | MODEL_INCOMPLETE | INCONCLUSIVE |
| proxy | proxy_20261212T121449Z | MODEL_PASS | SUPPORTED_ASSOCIATION |
| proxy_lag10 | proxy_lag10_20261212T125344Z | MODEL_PASS | INCONCLUSIVE |
| proxy_lag1 | proxy_lag1_20261212T123700Z | MODEL_PASS | SUPPORTED_ASSOCIATION |

## 达到预设关联条件的外部记录

| track | external_series | state | n | effect | ci_lower | ci_upper | p_holm | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| proxy | KANZIG_DAILY_Front | 2 | 33 | 0.319519 | 0.115349 | 0.423948 | 0 | NaN |
| proxy | KANZIG_DAILY_PC | 2 | 33 | 0.314171 | 0.0836939 | 0.471065 | 0.045 | NaN |
| proxy_lag1 | KANZIG_MONTHLY_Oil supply news shock | 0 | 109 | -0.195098 | -0.359909 | -0.101146 | 0 | NaN |

状态仅为统计聚类；在线过滤用于预测，跨折对齐与事后外部验证不参与交易。所有效应、区间、样本量、失败和相反证据见各 run 的 states 与 metrics 文件。
