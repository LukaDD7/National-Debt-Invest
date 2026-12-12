# 偏离与兼容性记录

- 研究设计、数据源、Series ID、切分、特征、标签、模型、交易规则与评价门槛：None。
- 本机 `yfinance 1.8.0` 未按指定超时终止且 Yahoo 返回 HTTP 429；改用说明书允许的 `yfinance==0.2.54`，仅修复请求超时和重试，不改变字段或下载参数。
- 项目位于 iCloud Drive，普通虚拟环境和文件读取反复挂起；使用项目内 `.venv.nosync` 与 `runtime.nosync` 运行副本。副本不纳入 Git，交付回写主项目；不改变计算。
- Yahoo 原始 TLT 表漏记发行人明确列示的 2012-11-01 分配 0.269553 美元/股。原始文件不变，仅在衍生表按 `data/manifests/tlt_distribution_corrections.csv` 显式补记，证据包含原始路径和 SHA-256。其他分配差异仍阻塞。该笔仅涉及训练期。
- SPY 发行人完整历史分配文件未取得，相关覆盖为 PARTIAL，不声称已逐笔核实全历史。
- Track B 早期 ALFRED 不存在的实时年份保留失败清单并跳过空年份；不以 Track A 当前快照替代，不改变主切分。若覆盖不足则标记 `PIT_INCOMPLETE`，严格预测和交易证据不成立。
