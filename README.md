# National-Debt-Invest / MacroQuant-01

Regime-aware Oil-to-Rates Systematic Macro Strategy，严格按 `docs/MacroQuant-01_Implementation_Spec_v1.0.md` 实施。研究目标是可复现的市场隐状态、油价—利率条件关系与 TLT 历史样本外交易诊断，不是实盘系统。

## 环境

- macOS / Linux，CPU，Python 3.11；不启用 GPU。
- 所有线程数固定为 1；HMM 10 个种子，监督模型与 bootstrap 固定种子。
- 原始数据、凭证、处理数据、模型和运行产物不提交 Git。公开 GitHub 远端为 `https://github.com/LukaDD7/National-Debt-Invest.git`。

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
# iCloud Drive 管理的目录改用 python3.11 -m venv .venv.nosync 并激活它。
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

本机若 `.pth` 可编辑安装正常，可省略 `PYTHONPATH`。依赖的实际上下文中版本见 `requirements.lock`。

## 从零执行

```bash
python -m macroquant.cli download --track proxy
python -m macroquant.cli prepare --track proxy
python -m macroquant.cli audit --track proxy
python -m pytest -q
python -m macroquant.cli run --track proxy
python -m macroquant.cli prepare --track proxy_lag1
python -m macroquant.cli run --track proxy_lag1
python -m macroquant.cli prepare --track proxy_lag10
python -m macroquant.cli run --track proxy_lag10

export FRED_API_KEY='你的免费 FRED key'
python -m macroquant.cli download --track pit
# 若五点核验证明 output_type=4 漏掉有效初次值，按说明书第3.1节执行既定回退：
# output_type=1 优先保持完整实时区间分页；只有 vintage 数量超限时按实时年份分片，并强制通过独立五点核验。
python -m macroquant.cli download --track pit --output1-fallback
python -m macroquant.cli prepare --track pit
python -m macroquant.cli audit --track pit
python -m macroquant.cli run --track pit
unset FRED_API_KEY
python -m macroquant.cli report
```

所有命令支持 `--config config/base.yaml`（只能使用冻结配置）。下载按原始文件和 manifest 断点续跑，不覆盖原始快照；`--refresh` 会建立新快照。工程异常返回非零退出码。Track A 的 5 日延迟不是严格发布时点证据；Track B 缺 key 或历史覆盖不足时，严格预测/交易结论为 `NOT_ESTABLISHED`。10 日延迟敏感性因既定 10 自然日观察年龄规则而没有有效样本时，以 `NO_VALID_SAMPLES` 正式结束并保留失败诊断，不生成预测或回测。

## 目录与结果

- `config/`：冻结研究配置和序列白名单。
- `src/macroquant/`：下载、日历、质量、可得性、特征、标签、状态、模型、walk-forward、回测、统计和报告。
- `data/manifests/`：脱敏 URL、原始 SHA-256、数据覆盖与外部列定义。
- `runs/<run_id>/`：逐折模型、种子诊断、在线概率、预测、冻结清单、回测、统计、日志、图和输出哈希。
- `reports/`：数据审计、状态分析、偏离记录、测试日志和中文最终报告。
- `tests/`：仅测试使用合成小样本；真实 run 不会选择 fixtures。

主要预测表字段包括 track/fold/model/target/horizon、决策日、最大特征可得日、进入/退出日、预测、实际、有效性、状态概率和模型哈希。交易账本保留实际开盘、分配、费用、仓位与信号来源。字段字典见 `reports/data_dictionary.md`。

## 研究边界

HMM 是统计聚类，不自动识别供给、需求或货币政策冲击。2017–2025 是回顾式样本外，2026 是独立复盘而非真正前瞻盲测。收益采用 TLT 下一开盘至退出开盘的含分配近似，允许碎股、忽略税和市场冲击；不构成交易建议。
