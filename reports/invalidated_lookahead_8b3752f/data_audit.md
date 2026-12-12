# 数据审计

## 覆盖率与决策可用率

| track | full_years | common_min_coverage | decision_min_availability | common_observations | etf_min_coverage | etf_max_missing_sessions |
| --- | --- | --- | --- | --- | --- | --- |
| proxy | 19 | 0.821429 | 0.90873 | 4623 | 1 | 0 |
| proxy_lag1 | 19 | 0.821429 | 0.956349 | 4623 | 1 | 0 |
| proxy_lag10 | 19 | 0.821429 | 0 | 4623 | 1 | 0 |

完整年份门槛为 SPY/TLT 每年交易日覆盖至少 99%、共同观察流至少 80%、有效决策至少 90%。2026 部分年单独报告，不参与完整年判定。任何 Track B 早期不足都保持原切分并标记 PIT_INCOMPLETE，不用 Track A 值替代。逐年应有交易日、非空、缺失、延迟 p50/p95/max、迟到/回填和最长连续缺失见机器可读 `data/manifests/data_audit_*.csv`。

## 下载记录

| track | status | records |
| --- | --- | --- |
| both | success | 2 |
| pit | failed | 52 |
| pit | success | 9 |
| proxy | failed | 2 |
| proxy | success | 35 |

失败记录包含无 ALFRED 存档年份和网络失败，均保留；`sources.jsonl` 保存脱敏 URL、参数、UTC 抓取时间、原始路径与 SHA-256。Track A 使用 2005-01-01 至 2026-12-11 当前快照及固定延迟；Track B 使用 output_type=4 初次存档和五个分散日期的 output_type=1 独立核验，超过 vintage 限制时仅按实时年份分片。

## A/B 同日值与可得性差异

无可用结果。

同日值不同不被静默协调：Track A 可能含修订，Track B 只取初次非缺失存档。B 的可用日为存档日后严格下一 XNYS 交易日，超过 14 自然日的日频记录排除并保留原因。

## 特定质量检查

- Yahoo SPY/TLT 各 5,521 行，2005-01-03 至 2026-12-11。原始 Open、Close、分配与拆股用于标签和账本，不以 Adj Close 代替开盘成交价。
- TLT 原始 Yahoo 漏记发行人 2012-11-01 的 0.269553 美元/股分配；原始文件不变，衍生表按带 SHA-256 的 `tlt_distribution_corrections.csv` 补记，补记后无未解决分配差异。SPY 完整发行人历史分配文件未取得，核验状态 PARTIAL。
- 保留 2020 年 WTI 负值，采用 asinh(WTI/20) 差分，不删除危机或跨零样本。
- Känzig 固定 2025M12 文件，commit `3496b6e848ba760d4be25289fc68c1e989998790`；Daily 事件行不构造非事件零值对照，Monthly VAR shock 不与 daily surprise 混合。
- EIA 使用官方 WCESTUS1，Weekly U.S. Ending Stocks excluding SPR of Crude Oil，单位千桶；库存变化不是公告 surprise，不作因果解释。
- 字段定义见 `reports/data_dictionary.md`，工程偏离见 `reports/deviations.md`。
