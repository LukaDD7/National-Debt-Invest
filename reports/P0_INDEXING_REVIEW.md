# P0 日期索引、rolling 与 shift 专项排查

排查范围：`src/macroquant/*.py` 的 `.iloc`、`.shift()`、`.rolling()` 与跨表整数位置。结论基于修复后源码；旧实现只保留在反例与失效快照中。

| 位置 | 用途 | 审计结论 |
|---|---|---|
| `quality.py:140-149` | 共享 ETF 历史窗口 | 日历位置只切同一 XNYS 日历，收益按预期日期 reindex；缺值不延长、不补零，结束日必须为决策日。 |
| `quality.py:163-164` | 同一 ETF 的 Close/Open 与分配收益 | `shift(1)` 只用于同一行情表的前一交易日，未引入外部表位置。 |
| `features.py:42-46` | 宏观同序列五次 emission 滚动和 | groupby sequence_id，min_periods=window；不是 ETF 窗口。输入流按共同观察顺序构造，真实前缀和未来扰动审计通过。 |
| `features.py:62-83` | TLT 5 日收益、20 日波动 | 两项均调用共享按日期窗口，观测数和起止日逐行留痕。 |
| `features.py:95,121-125` | 最近可见宏观记录与同序列前五步价差 | 先按 first_emitted_on<=decision 过滤，再在同一 sequence_id 内取位置；不是从完整日历索引裁剪 ETF 表。 |
| `backtest.py:25-31` | 决策、入场、退出日 | 所有位置均属于同一完整 XNYS 日历；只生成日期，不索引收益表。 |
| `backtest.py:41-45` | MOM | 使用共享 20 交易日按日期窗口；无效窗口信号为 0，逐期窗口写入 momentum_inputs。 |
| `backtest.py:86-90` | 现金机会成本 | 筛选可得日严格早于上一持有日后取最后值；不读取未来现金利率。 |
| `labels.py:28-47` | 标签与退出日 | 日历位置仅切同一 XNYS 日历，收益按日期 reindex；标签成熟另由训练 cutoff 控制，不参与测试预测资格。 |
| `walkforward.py:101,240` | 状态 seed 与验证期参数选择 | 排序后取首行，仅用于既定 tie-break，不是市场日期索引。 |
| `metrics.py:75-87` | bootstrap 时间分段 | reset_index 后在同一日期序列取相邻位置，跨日间隔仍用 XNYS 日期核查。 |
| `metrics.py:154,172-193` | 状态记录、NAV 年度指标和 HAC 拟合参数 | 同一已筛选表的首尾行或模型参数位置，不是跨表行情窗口。 |
| `report.py:192` | 研究状态读取 | 同一已筛选指标表首行，不生成特征或交易信号。 |
| `audit.py:47,219-220,253` | 独立前缀、原始 ETF 收益和 NAV 复算 | HMM 前缀在同一 filtered 表内定位；ETF shift 在同一原始行情表内；每日 NAV 用日期 reindex。 |
| `p0_repair.py:43` | 已失效旧实现复现 | 仅用于证明旧 bug，不进入特征、模型或回测生产链路。 |

真实数据检查：四个新运行均执行 5,269 行 ETF 窗口与可得日审计，窗口 mismatch、未来可得日、component max 错误均为 0。Track A/lag1 另执行固定模型未来扰动与前缀等价；Track B 同样通过。独立 MOM 从原始 Open/Close/分配重新生成信号、目标仓位、交易与 NAV，不读取生产 position 作为输入。lag10 无模型或交易结果，保留 NO_VALID_SAMPLES，不虚构不变量输出。
