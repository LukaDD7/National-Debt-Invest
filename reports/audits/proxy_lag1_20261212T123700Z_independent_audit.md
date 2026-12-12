# 独立端到端审计

- run_id: `proxy_lag1_20261212T123700Z`
- 复核命令：`python -c "from macroquant.audit import independent_audit; independent_audit('proxy_lag1_20261212T123700Z', reproduce=True)"`
- 已登记原始文件 SHA-256：全部匹配
- 冻结清单、候选表哈希及 OOS 前冻结顺序：True
- 可得日、共同观察日、训练标签成熟和预测日期边界：通过
- ALFRED 独立核验：0 项，失败 0
- 真实 HMM 前缀数：80，最大误差：9.213740881364174e-13
- 未来扰动对过去概率最大影响：0.0
- 独立逐日 NAV 重算：2261 日，最大绝对误差 0.0
- ETF 日期窗口、未来扰动、前缀等价：5269 行通过
- 独立 MOM 原始行情重算：PASS
- 仓位/NAV/秘密扫描：通过；泄漏文件数 0
- 真实小折两次训练：预测最大差 0.0，NAV 最大差 0.0
- 独立逐日 NAV 重算模型：M8；M8 缺失时不推定其收益或预测通过
