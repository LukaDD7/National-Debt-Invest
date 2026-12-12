# 数据审计

本文件由真实下载与 `data/manifests/data_audit_*.csv` 支撑。当前已确认：

- Track A：13 条 FRED 序列（含 INDPRO/CPIAUCSL）已下载，2005-01-01 起，原始响应逐条保存 SHA-256；最新观察日因序列发布进度而异。
- Track B：ALFRED 使用 initial release 请求。VIX/利率等因单请求超过 2000 vintage dates 上限而按实时日历年分片，不改变数据源或初次存档口径；早期覆盖不足必须标记 `PIT_INCOMPLETE`。
- WTI：保留 2020 年负价格，不取对数、不删除、不跨零普通百分比主变换。
- Känzig：固定 `oilSupplyNewsShocks_2025M12.xlsx`，commit `3496b6e848ba760d4be25289fc68c1e989998790`，SHA-256 `8aa80042f84071ea310b3c2f604b177aed57ee7575e6a18aed5b8ad52ec353de`；Daily 仅事件行，不构造非事件零值对照。
- EIA：官方 `WCESTUS1`，Weekly U.S. Ending Stocks excluding SPR of Crude Oil，单位千桶；原始 Excel 已保存。
- Yahoo：SPY/TLT 各 5,521 行，覆盖 2005-01-03 至 2026-12-11；历史 HTTP 429 日志保留。TLT 原始表漏记发行人 2012-11-01 分配 0.269553 美元/股，原始文件不变，衍生表按带 SHA-256 证据的 `tlt_distribution_corrections.csv` 补记；其余范围内逐笔差异均在 0.005 美元容差内。SPY 完整发行人历史分配文件未取得，状态为 PARTIAL，不宣称全历史核实。

完整逐年字段、延迟 p50/p95/max、回填排除、共同流 80% 覆盖与决策 90% 可用率见机器可读 CSV。任何未解释 ETF 缺失、拆股或重大分配异常都会阻塞对应正式收益结论。
