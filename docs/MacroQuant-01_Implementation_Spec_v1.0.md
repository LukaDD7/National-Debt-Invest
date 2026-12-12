# MacroQuant-01 · 实施与验收说明书 v1.0

**Regime-aware Oil-to-Rates Systematic Macro Strategy**  
版本日期：2026-12-12 | 研究阶段：离线 PoC | 实施对象：Coding Agent（Codex / Claude Code）

## 0. 执行契约（先读）

目标是实现、实际运行并审计一个日频跨资产宏观量化研究项目，回答：①市场是否存在可复现的隐状态；②油价与未来美债利率之间的条件关系是否随状态变化；③状态信息是否提供可交易的样本外增量。不是为了证明 HMM 必然有效，不是实盘交易系统。

- 本文是实施规范，不是供自由发挥的建议清单。所有主实验、数据源、日期、字段、时间边界、模型和评价口径固定；任何改变必须写入 `reports/deviations.md` 并标记为非主实验。不得用替代数据悄悄填补失败。可以自行修复网络重试、解析、工程兼容问题，不得自行修改研究假设、时间切分或收益定义。
- 以 Mac CPU 为默认；Python 3.11；不得开启 GPU、租服务器、购买数据、申请付费 API、连接实盘账户或下单。可以联网读取公开源。API key 从环境变量读取；不得写入日志、仓库、报告或命令行参数。缺 key 时先完成无 key 的代理实验，并明确严格历史可得性分支被阻塞。
- 不要求 HMM 盈利才交付；负结果是有效结果。禁止从测试集反复调参，挑选最好年份、最佳随机种子收益或删除亏损事件。运行所有固定模型与失败诊断后再汇总。
- 实际下载、运行和验收必须由执行 Agent 完成；本文件未声称已有任何训练结果。项目路径默认当前目录下 `MacroQuant-01/`；如目录已有项目，检查冲突，绝不覆盖用户文件。除用户明确要求外不推送远端，不共享行情原始数据。

## 1. 研究对象与冻结配置

| 项目 | 主规格 |
|---|---|
| 原始数据观察期 | 2005-01-01 至 2026-12-11（含）；2026年最后部分仅取实际已发布数据 |
| 暖启动 | 2006年可用数据，最早 2006-02-09 后（30Y 恢复发布）；不纳入模型评价 |
| 初始训练 | 2007-01-01 至 2013-12-31 |
| 开发验证 | 2014、2015、2016 三个逐年向前验证折 |
| 历史样本外 | 2017–2025 九个逐年向前测试折 |
| 2026复盘 | 2026-01-01 至数据截止日；独立展示，不用于任何选择；因研究受2026事件启发，不称真正前瞻盲测 |
| 预测频率 | 每个美股交易日；决策在纽约当地 23:59，下一交易日官方开盘模拟成交 |
| 主预测窗口 | 5个NYSE交易日；1、10、20日只作固定敏感性分析，不按其结果选主模型 |
| 经济预测目标 | DGS30、DGS10 未来变化，单位 BP；30Y 为主、10Y 为次 |
| 交易预测目标 | TLT 未来可持有区间的含分红回报（小数）；独立于收益率目标训练 |
| 主交易方式 | TLT 全仓多头/现金，每5个交易日决定一次；不做空、不加杠杆、不做期货 |
| 资金、费用 | 初始100,000美元；单边5BP基准，0/10/20BP固定敏感性；现金收益0作为共同假设 |
| HMM | Gaussian HMM、4个状态、对角协方差，固定10个初始化种子；K=2,3,5,6 为补充 |
| 数据轨道 | A：公开快照+保守延迟（代理研究）；B：ALFRED初次存档值+真实存档日期（较严格，主证据） |

**为什么分轨：** 免费历史现货及宏观序列的观察日期不等于市场首次获知日期。A 不是严格可交易性证据；B 也只保证 FRED/ALFRED 存档口径下的可得性，Yahoo 日线为事后下载行情而非完整历史报价快照。没有B不能宣称通过严格时点验证。

## 2. 项目结构、环境和命令

```text
MacroQuant-01/
  README.md
  AGENTS.md                    # 第0节与不改研究口径原则
  config/base.yaml             # 本说明冻结参数
  config/series.yaml           # 第3节数据注册表
  pyproject.toml
  requirements.lock
  .gitignore
  data/raw/{fred_snapshot,alfred_first,yahoo,external}/
  data/manifests/
  data/interim/
  data/processed/{proxy,pit}/
  src/macroquant/{cli,download,calendar,quality,availability,features,
                  labels,states,models,walkforward,backtest,metrics,report}.py
  tests/
  runs/<run_id>/{config,models,predictions,states,backtest,metrics,logs}/
  reports/{data_audit.md,state_analysis.md,final_report.md,deviations.md}
```

实际建立上述目录；模块可细分但不增加无关架构。使用 `python3.11 -m venv .venv`（若未安装3.11，使用用户已有的 conda 或 uv 建立3.11环境）；安装依赖并保存实际版本锁定文件。参考范围：numpy>=1.26,<3；pandas>=2.2,<3；scipy>=1.12,<2；scikit-learn>=1.5,<2；hmmlearn==0.3.3；statsmodels>=0.14,<1；lightgbm>=4,<5；pyarrow>=16；yfinance>=0.2.54,<2；exchange-calendars>=4,<5；requests、PyYAML、openpyxl、matplotlib、joblib、pytest。若平台无二进制轮子，允许兼容性修订并记录，不允许删除模型。固定 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`；按折/种子最多并行4个 CPU 任务；记录 CPU、内存、耗时及 package 版本。设置随机种子42（HMM/GMM例外见第7节）。

以下 CLI 必须实现，`--track proxy|pit` 及 `--config config/base.yaml` 应可用；下载和运行可断点续跑，任何阶段失败退出码非0：

```bash
python -m pip install -e .
python -m macroquant.cli download --track proxy
python -m macroquant.cli audit --track proxy
python -m macroquant.cli prepare --track proxy
python -m pytest -q
python -m macroquant.cli run --track proxy
# 由用户设置 FRED_API_KEY 后：
python -m macroquant.cli download --track pit
python -m macroquant.cli audit --track pit
python -m macroquant.cli prepare --track pit
python -m macroquant.cli run --track pit
python -m macroquant.cli report
```

`run` 内部分 stages：validation→写入冻结选择清单及 SHA-256→historical OOS→2026复盘→报告。不得在读取样本外结果后重开 validation 进行调整。保存完整 stdout/stderr。禁止仅写代码后宣称完成。

## 3. 下载数据（固定白名单）

### 3.1 FRED 日频，主数据注册表

每条的网页为 `https://fred.stlouisfed.org/series/{series_id}`，不做聚合、不采用 FRED 的 percent-change 转换，保留原始单位。下载2005-01-01 至2026-12-11。

| ID | 内部名 | 单位 | 用途 |
|---|---|---|---|
| DCOILWTICO | wti | USD/bbl | HMM、Alpha |
| DCOILBRENTEU | brent | USD/bbl | HMM、Alpha |
| DEXUSEU | eurusd | USD/EUR | HMM、Alpha（美元代理，非DXY） |
| VIXCLS | vix | 指数点 | HMM、Alpha |
| DGS2 | y2 | 百分数，例如4.5 | HMM、Alpha |
| DGS10 | y10 | 百分数 | Alpha、目标 |
| DGS30 | y30 | 百分数 | Alpha、目标 |
| DFII10 | real10 | 百分数 | HMM、Alpha |
| T5YIE | bei5 | 百分数 | HMM、Alpha |
| T10YIE | bei10 | 百分数 | 外部描述性验证，不入模型 |
| DGS3MO | y3m | 百分数 | 现金机会成本诊断，不入模型 |

FRED SP500 仅提供最近约10年日频历史，故锁定 SPY ETF 作股票市场代理。DTWEXBGS 虽有2006年起历史值，但旧期存档可得性不能从历史起点直接推断；不作为主输入，不将 DEXUSEU 误称美元指数。30Y自2006-02-09恢复发布，不填补此前缺口。

**A轨无需API key：** 每条单独 GET `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO&cosd=2005-01-01&coed=2026-12-11`，替换 `id`。保存原始响应及 SHA-256，不依赖下载页面人工操作。首列兼容 `observation_date` 或 `DATE`，第二列必须匹配 ID；原样保存 `.`/空值。HTTP 失败/429/5xx指数退避2、4、8、16秒，最多5次，超时60秒；4xx非429立即失败。不可把HTML错误页当CSV。输出最新快照的观察截止日期、抓取UTC时间。该接口是当前快照，可能含修订，不能冒充历史版本。

**B轨使用 FRED/ALFRED API：** 用户申请免费 key：https://fred.stlouisfed.org/docs/api/api_key.html 。环境变量 `FRED_API_KEY`。对每条主输入和收益率目标读取元数据及初始发布记录。

```text
GET https://api.stlouisfed.org/fred/series
  ?series_id=DCOILWTICO&file_type=json&api_key=$FRED_API_KEY
GET https://api.stlouisfed.org/fred/series/observations
  ?series_id=DCOILWTICO&file_type=json&units=lin
  &observation_start=2005-01-01&observation_end=2026-12-11
  &realtime_start=1776-07-04&realtime_end=2026-12-11
  &output_type=4&sort_order=asc&limit=1000&offset=0&api_key=$FRED_API_KEY
```

`output_type=4` 是 initial release only。按 `count` 分页直至全部取完；请求间隔至少0.75秒，限速重试。保存 `date,value,realtime_start,realtime_end`；取 `realtime_start` 作为最早存档日期候选。必须用至少每个核心序列5个分散日期（2007、2010、2015、2020、2025附近）请求 `output_type=1`、同一 observation date、完整实时区间核验首个非缺失记录日期和值。若4号输出无法可靠给出首个非缺失存档，明确改用同序列 `output_type=1` 全实时区间并按观察日期取最早非缺失版本，允许分页/分年请求，不改变数据源；若仍无法确定，B轨对应序列失败。不得以 observation date 替代 vintage date。初次存档可能远晚于实际市场发布；这类历史回填在B轨按第4节处理，不回溯冒充当时已知。对 A/B 同日值差异、初次存档覆盖、延迟做审计。仅存脱敏URL（无key），原始返回中如有key先脱敏并注明哈希对象。

API 参考：https://fred.stlouisfed.org/docs/api/fred/series_observations.html ；实时区间：https://fred.stlouisfed.org/docs/api/fred/realtime_period.html 。

### 3.2 Yahoo Finance ETF 日线（SPY、TLT）

固定 ticker `SPY` 和 `TLT`，分别下载，不下载连续期货，不使用 USO 替代原油。数据源：https://finance.yahoo.com/quote/SPY/history/ 、https://finance.yahoo.com/quote/TLT/history/ 。使用 yfinance 公开研究接口（非官方交易所历史报价服务；遵守供应商条款，不自动绕过限流）。

```python
import yfinance as yf
for ticker in ['SPY', 'TLT']:
    df = yf.Ticker(ticker).history(
        start='2005-01-01', end='2026-12-12', interval='1d',
        auto_adjust=False, back_adjust=False, actions=True,
        repair=False, keepna=True, prepost=False,
        rounding=False, timeout=30, raise_errors=True)
```

`end` 不含当日。原样保留 `Open, High, Low, Close, Adj Close, Volume, Dividends, Stock Splits`，如有 `Capital Gains` 也保留；保留原索引及 timezone。按纽约本地日期取 session，不做 UTC 日期截断。原始表存CSV+Parquet；如空表、字段缺失、出现非零拆股或供应商改变报价口径，停止对应 ETF 交易主实验，提交问题；不得自动以调整收盘价替代开盘价。任何零成交量或缺失开盘的交易日列异常，不用临近值填补。遇到网络拒绝仅重试、保存失败；允许继续不依赖该缺失数据的局部诊断，不得绕过限制。

**复核：** TLT 发行人 https://www.ishares.com/us/products/239454/ishares-20-year-treasury-bond-etf 的 Data Download Excel / Distributions，下载可得分红历史，保留网页或文件原件及具体链接。按 ex-date 比对覆盖范围内每笔 Yahoo 分配（含资本利得），容差0.005美元/股；不把NAV作为市场成交价。SPY 发行人参考 https://www.ssga.com/us/en/intermediary/etfs/spdr-sp-500-etf-trust-spy ；如可取得历史分配，做同样复核。不足以取得完整历史时明确覆盖率和未核实期间，不编造。额外比较 Yahoo `Adj Close` 的日收益与自行计算的含分红收盘回报，绝对差>10BP 标记复核（调整法可能本来就略有差异）。所有实质性未解释异常阻塞正式收益结论。Yahoo 文档：https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html 。

### 3.3 独立状态语义验证数据（禁止进入第一版模型）

1. Känzig Oil Supply News 数据：`https://github.com/dkaenzig/oilsupplynews`，固定文件 `oilSupplyNewsShocks_2025M12.xlsx`，使用 `Daily`、`Monthly` 两个 sheet。可通过 `git clone --depth 1 https://github.com/dkaenzig/oilsupplynews.git data/raw/external/oilsupplynews_repo` 读取，记录实际 commit 与该文件哈希。不得改用其他 vintage（若指定文件缺失，标记阻塞）。保留所有原始列、sheet、行；根据 README 和表头识别日期与 surprise/shock 列，将准确的列名、单位、符号定义写入 manifest；若符号或含义不明确，保留无方向相关性/富集分析并标记未解释，不猜。Daily 是日频 supply surprise，Monthly 中 VAR shock 是不同变量；不得把月频值填入日频或把非事件日缺失变为零。该数据在事后验证可用，不可作为本回测实时输入。引用论文 https://doi.org/10.1257/aer.20190964 （数据许可 CC BY 4.0）。
2. EIA 商业原油库存： https://www.eia.gov/dnav/pet/PET_STOC_WSTK_A_EPC0_SAX_MBBL_W.htm ，取美国全国合计（U.S.）、商业库存、不含租赁库存，核对页面定义及千桶单位。优先使用该页官方历史下载链接，保存原件与原始列。若无法明确是否排除SPR，不能替换成总库存；标记阻塞。库存是周频、不是库存公告 surprise；只作事后描述性关联，绝不声称单凭库存变化识别供应冲击。数据下载页 https://www.eia.gov/petroleum/weekly/download.php 。
3. FRED `INDPRO`（工业生产指数，月频）、`CPIAUCSL`（季调CPI，月频），按3.1 A轨下载，2005-01至2026-12；保留频率，不填到日频。仅用于月度状态比例与经济活动/物价变化的事后验证。
4. 固定历史事件窗口，用于可视化而非贴标签训练：2008-09-15至2008-12-31；2020-03-01至2020-05-31；2022-02-24至2022-06-30；2026-12-01至12-11。仅标注日期与价格变化，不预设这些窗口为纯供应/需求状态。事件新闻的真实原因另行查证；没有独立证据不命名冲击。

### 3.4 数据登记与存储

`data/manifests/sources.jsonl` 每次下载一条：source_id、url_without_secret、request_params、retrieved_at_utc、observation_start/end、source_frequency、unit、provider、raw_path、sha256、row_count、status、error、license_note、vintage_or_commit。原始数据不可覆盖；重复下载新版本按 snapshot_id 存放；一次 run 固定同一数据 manifest。raw/credentials 加 `.gitignore`；不把原始供应商受限数据提交远程。所有清洗表采用 Parquet、date字段无时区（纽约日历日期），另存 UTC 时点字段用于审计。CSV仅供小型结果查看。

## 4. 清洗、筛查、时间对齐（不可省略）

### 4.1 统一单位与日历

使用 `exchange_calendars.get_calendar('XNYS')` 生成2005–2026交易日；NYSE 与 TLT 上市交易时段的日线假设用于日历代理，记录异常停牌。所有 horizon/lag 按原始交易日历索引，而不是 dropna 后的行号。宏观原始日期未必是交易日，不强行改成最近交易日；主HMM仅使用属于 XNYS 的共同观察日期。周/月频验证独立保存。

FRED 缺值 `.`、空串变 NaN，非数值报错；日期升序。同日期完全相同重复可去重并记录；冲突重复必须停止。单位原样保存，利率 `4.50` 表示4.50%，利率变化BP=`100*(4.50-4.40)=10`，不乘10000。ETF股息金额单位美元/股。油价可负：不删除2020年4月的真实负值，不对 WTI 直接做 log 或普通百分比跨零变换。价格幅度异常只列诊断，不以未来分布删除；OHLC≤0、High<Low、Open/Close越界、负成交量、负分红等是结构性异常，需复核。不要使用全样本 winsorize。

### 4.2 可得性轨道与同步观测流

HMM核心共同观察列：WTI、Brent、EURUSD、VIX、2Y、10Y、30Y、10Y real、5Y BEI、SPY（股市）。其中10Y/30Y用于共同日期与Alpha特征，但不进入HMM emission。对每个原始日频值保存 observation_date、value、available_date、source_id、track、availability_basis。

- A轨：所有FRED日频值假设在观察日之后第5个XNYS交易日的决策截止时可见；这是保守代理而非发布保证。另跑固定滞后1、10交易日敏感性，不能挑最优。SPY/TLT 当日收盘值在当日23:59纽约时间视作可用，分配用当日及之前 ex-date。不能使用当日尚未结束的行情。
- B轨：仅使用首次非缺失存档值；其可用日定义为严格晚于 `realtime_start` 的首个XNYS交易日（再保守滞后一日，避免未知日内发布时间）。如果存档日期早于观察日期或缺失，标异常；观察日到可用日超过14个自然日的日频记录不进入主观测流（历史回填或长延迟），保留原始记录及排除理由。SPY/TLT同A轨。注意B是存档可得性，不是证明原始市场全部信息时间戳。
- 每个决策日t按可用性建立共同观察流：查找所有 observation_date<=t、十列均有且 available_date<=t 的新日期 d，按日期升序处理；只接受 d>已处理最后日期，迟到的旧日期记录但不修改历史。每个d只处理一次，不在周末/陈旧日期人为重复发射观测。相邻共同观察日期之间隔超过5个XNYS session时，开启新sequence，重置HMM到startprob并丢弃跨段差分；训练传入 `lengths`。每个共同日期记录 `first_emitted_on=max(各列available_date)`（如因排序规则晚于该日，则取实际发射日）。
- 预测每个NYSE日从最新共同观测向量及其5个共同观测变化取特征（见第5节），允许携带最后过滤概率，但**不再推进HMM**；共同观察日距离决策日超过10自然日、或新段不足5个差分时，信号无效/现金。共同日期与决策日期必须分列。HMM的一个步长是有效共同观测间隔，不严格等同一个自然日。
- 训练、验证、测试均执行同一按日 replay 算法；2006暖启动只提供差分和滚动窗口及过滤初始化，不纳入2007起的参数估计或指标；在每折拟合后，用固定训练参数从有效暖启动观测开始过滤，并按段重置。即使最终文件包含未来数据，也必须在每个 t 过滤 `available_date<=t`。禁止先全样本拼接、双向填充或后验回补再假设当时可见。特征使用截至决策日的信息；标签使用未来信息但不得进入任何特征。

### 4.3 审计与验收门槛

输出 `data_audit.csv` 每个系列每年：应有交易日数、非空数、缺失率、观察期、可用日延迟 p50/p95/max、迟到/回填数、异常数、最长连续缺失；列出官方市场休市与异常缺失。SPY/TLT交易日覆盖率每年应>=99%，未解释缺失须阻塞对应正式回测；FRED共同观察流每个完整年覆盖>=80% XNYS日，且决策可用率>=90%；完整年阈值是工程预设，不据结果放宽。2026部分年按实际可发布日期报告，末端未发布单列。若B轨早期年份不合格，保持固定主切分并标记 `PIT_INCOMPLETE`，不得暗自切短样本；允许生成清楚标注的可用年份诊断，但不作为主对照。A轨继续执行。两个轨道都对可用日不足的日期输出 abstain，不从策略净值日期轴删除。

保存 `observations.parquet`（长表），`common_stream.parquet`（每共同观察日及发射日）、`decision_features.parquet`（每决策日）、`labels.parquet`（独立表）、`exclusions.parquet`（缺失/过期/迟到原因）。严禁预先 join 标签后全表 dropna；无标签的最新决策日仍保留供诊断。

## 5. 特征与标签（精确列定义）

### 5.1 HMM emission：8维固定输入

在共同观察流中用 d_j 与同一 sequence 的上一共同日期 d_{j-1} 计算。下列差分均为观察间隔，不是按自然日插值。SPY 的含分红收盘回报先在完整 XNYS 日历计算，再跨共同日期复合（若中间缺市场价格则该特征缺失）。

| 列名 | 公式 |
|---|---|
| oil_wti | asinh(WTI_j/20) − asinh(WTI_{j-1}/20) |
| oil_brent | asinh(Brent_j/20) − asinh(Brent_{j-1}/20) |
| equity | sum(log((SPY_Close_s + D_s)/SPY_Close_{s-1}))，s为两日期间各交易日（不含起点） |
| usd_proxy | −log(EURUSD_j/EURUSD_{j-1})，正值代表美元相对欧元升值 |
| vix_change | log(VIX_j/VIX_{j-1}) |
| dy2 | 100 × (y2_j−y2_{j-1}) |
| dreal10 | 100 × (real10_j−real10_{j-1}) |
| dbei5 | 100 × (bei5_j−bei5_{j-1}) |

D_s=当日每股股息+资本利得分配（如有）。要求 EURUSD、VIX、ETF价格>0。asinh 的20为固定美元尺度，不根据结果优化；油价较高时近似对数变化，跨零时仍有效。另保存 `wti_change_usd`, `brent_change_usd` 和两端均正时的普通百分比变化用于解释；不作为主输入。每折 HMM scaler 仅在该折训练期唯一 emission 行拟合：`StandardScaler`（ddof=0）；零方差列视为数据故障，不静默删除；不截断尾部。训练、测试的同一折 scaler 固定。

排除：DGS10、DGS30、TLT、Känzig、库存、CPI、INDPRO、事件标签、日期编号全部不进入 HMM emission。这样避免直接用长端利率变化构造再循环解释状态；但2Y/实际利率/BEI仍是市场结果，故不能据此宣称因果识别。补充实验 HMM-NORATES：去掉 dy2、dreal10、dbei5，保留其余5维，其余规则不变；用于检验状态是否过度依赖利率市场信息，不作为主模型选择依据。

### 5.2 Alpha 特征：固定层级

`t` 为决策日期，`j` 为此时最新已发射的共同观察。定义 `sum5(x)=x_j+x_{j-1}+...+x_{j-4}`，必须同一 sequence；缺足5个不生成信号。所有滞后只从已有数据计算。

**BASIC（7列，美债自身信息）**

- `dy10_1`、`dy30_1`：最新共同观察的10Y、30Y利率变化（BP）；`dy10_5`、`dy30_5`：相同变化过去5个共同观察求和。
- `y30_level`：最新共同观察的30Y利率，百分数。
- `tlt_ret5`：截至决策日t过去5个XNYS区间的TLT含分红收盘 log return 求和；`tlt_vol20`：过去20个含分红收盘 log return 的样本标准差(ddof=1)。均使用真实完整连续日历。

**MACRO（在 BASIC 上追加23列，共30列）**

- 第5.1节8个 emission 最新值及其 `sum5`，16列，统一后缀 `_1`、`_5`。
- `brent_wti_spread`：Brent−WTI（美元/桶）；`spread_change5`：当前 spread−5个共同观测之前 spread。
- `curve_10_2`、`curve_30_10`：收益率曲线利差，BP；`bei5_level`、`real10_level`：百分数。
- `obs_age_days`：t−最新共同观察日的自然日数（不作为HMM输入）。

**STATE（在 MACRO 上追加 K 个当时的过滤概率 `p_s0...p_s(K-1)`，概率不硬分类）**。训练阶段同一折内先用训练期HMM拟合参数，再从该折训练序列起点执行过滤；监督拟合使用该训练期过滤特征，验证/测试完全冻结HMM参数（训练段内拟合的概率仍为样本内表征，不宣称样本外）。

**INTERACTION：** 将 MACRO 按该折训练集 `StandardScaler` 标准化，得到 z；构造 `[z, p, p_s0*z, ..., p_s(K-1)*z]`。使用 Ridge 正则处理冗余与稀有状态。p 不进行对数变换，所有标准化器拟合训练数据，测试缺失不插补。GMM对照用同样的 p 结构。树模型使用同一未标准化 MACRO+概率。各模型的训练/评价共同样本按模型输入与标签完整性取同一交集；不足日信号转现金，基准也在相同固定回测日期轴运行，禁止挑日期。

### 5.3 两类监督标签：不要将利率变化等价为收益

令 t+1 是原始 XNYS 日历下一交易日，t+h+1 为退出日。主 h=5。

**经济标签** `label_y30_bp_h5 = 100*(DGS30[t+6] − DGS30[t+1])`，10Y同式。使用对应轨道的原始同日数值（B为首次存档），任一端缺失则 NaN；不得以最近日期替换目标端点。该标签比较的是未来两个观察日的官方收益率，不是成交时刻的精确收益率；和ETF开盘持有区间日期相同，日内时点不同。训练资格为标签的两个端点在训练截止时均已可得，且最后日期不跨训练边界。

**交易标签**：定义 TLT 下一开盘含分配的持有收益 `g_s=(Open_s+D_s)/Open_{s-1}`，s 为当前日开盘，持有人从上一日开盘一直持有到此开盘，因而获得 s 的 ex-date 分配。买入 s 当天开盘者不获得 s 的分配。忽略税、到账延迟，采用开盘时按分配面值记账并假设立即再投资的总回报近似；不使用 `Adj Close` 伪造成交价。主 label `label_tlt_h5=prod(g_s for s=t+2,...,t+6)-1`；实际进入 t+1 开盘、退出 t+6 开盘。所有中间Open与分配需完整。收益单位小数，0.01即1%。交易标签不含交易成本（在策略层扣除）。若存在未解决拆股或重大分配口径异常，阻塞此标签和交易评价。标签成熟日为退出日的决策截止时，经济标签成熟日为两个端点可用日中的最大值。

同样生成 h=1,10,20 两类标签。训练、验证和测试严格检查标签成熟日与持有区间。保存 `decision_date, entry_date, exit_date, label_available_date, label_value, eligible, invalid_reason`，禁止在模型输入 table 中保留 `future_*` 或任何 label 列。标签末端没有未来数据时不外推；交易计划在历史可实现退出的最后日期停止，不把开放仓位当作已实现收益。

## 6. 时间切分和冻结规则

逐年 expanding walk-forward：对年份 Y，训练数据从2007-01-01开始，到 Y−1 年最后一个交易日决策截止；拟合一次，下一年内固定参数，不做日度重训。HMM、GMM可使用截至训练截止日已发射的无标签观察（不含任何下一年信息）；监督模型仅使用标签已成熟且 exit_date<=训练截止日的训练行。训练标签不能跨入验证/测试。验证/测试指标的归属要求决策日与退出日均处于该年；最后 h+1 日不作为该年度预测指标；交易持仓可自然跨年，预测用决策时有效模型，持续净值不重置，明确区分年度预测指标和连续交易指标。前一年末状态传到下一年须用新模型重新过滤全部可用训练序列，不能把旧模型的 state ID 直接继承。若该年训练结束时最后段与测试段间隔超过第4节阈值，按新段规则重置。

- 2014–2016：唯一开发验证。每折训练 scaler/HMM/GMM/监督模型，记录候选预测。对每种监督模型及每个目标/horizon分别选择固定超参数，以三年合并的验证样本 MSE 最小为唯一标准；并列取更强正则、更简单模型。验证样本一致；不是按Sharpe挑选。冻结 `model_selection.json`，记录 config/hash、选择结果、验证MSE、候选全表及 Git commit；后续不得改动。HMM固定 K=4，种子选择只看训练似然和有效性，不看验证收益。
- 2017–2025：按冻结超参逐年重训并一次性写入样本外结果；在读取结果前保存冻结 hash。年度模型允许使用更早样本外年份中当时已成熟的数据，因为这是模拟真实更新；不得据此改超参、信号阈值或研究口径。
- 2026：以截至2025年底的训练数据重新拟合，使用已冻结超参独立预测、复盘，不修改主结论。由于研究者已知部分历史事件，2017–2025也属于回顾式样本外，而非真正盲测；以后纸面交易才是前瞻证据。
- 必须加入边界单测：人为把训练末尾标签改到未来并确认排除；修改测试后半段数据，确认此前决策特征、概率和预测逐位不变（浮点容差1e−10）。A/B 各自独立冻结；不得用 A 的测试结果指导 B 的选择。

## 7. 隐状态模型实现与数值检验

### 7.1 Gaussian HMM

```python
from hmmlearn.hmm import GaussianHMM
model = GaussianHMM(n_components=4, covariance_type='diag',
                    n_iter=300, tol=1e-4, min_covar=1e-3,
                    startprob_prior=1.0, transmat_prior=1.1,
                    implementation='log', random_state=seed)
model.fit(X_train_scaled, lengths=train_sequence_lengths)
```

seeds=`[0,1,2,3,4,5,6,7,8,9]`。保存每次训练 history、收敛状态、训练 loglikelihood、参数、状态占比和失败原因。有效拟合：参数有限、startprob 与 transmat 行和为1（误差1e−8）、方差>=1e−8、最近迭代无显著下降（每步下降>1e−3标记异常）、每状态训练过滤概率平均>=0.02。未收敛（达到max_iter且未满足tol）单列，不作为有效候选。有效种子中训练对数似然最大者为该折主模型，平局最小seed。若无有效候选则该折 HMM 失败；不可自动减 K、删特征或改先验。输出失败结果，并继续非HMM基线；配对比较缺折时标不完整。另保存各 seed 训练状态差异。官方 API：https://hmmlearn.readthedocs.io/en/stable/api.html 。

### 7.2 在线 Forward Filtering（强制独立实现）

对单个新观测 `x_t`，给定前时刻过滤概率 `a_prev`：

```python
from scipy.special import logsumexp
import numpy as np

def forward_step(x, means, variances, startprob, transmat, prev=None):
    # variances shape=(K,D)，从模型公开 covars_ 的对角线提取，检查形状
    log_emit = -0.5*np.sum(np.log(2*np.pi*variances)
                         + (x-means)**2/variances, axis=1)
    prior = startprob if prev is None else prev @ transmat
    log_prior = np.full_like(prior, -np.inf, dtype=float)
    np.log(prior, out=log_prior, where=prior>0)
    log_joint = log_prior + log_emit
    log_norm = logsumexp(log_joint)
    if not np.isfinite(log_norm):
        raise ValueError('Invalid HMM normalization')
    return np.exp(log_joint-log_norm), log_norm
```

输入 x 为对应折 scaler 变换后的向量。每个新 sequence 的第一个观测 prev=None；仅在有新共同观察时推进。严禁使用整个验证/测试序列的 `predict_proba`、Viterbi 路径或 smoothing 概率做历史决策。允许 `model.predict_proba(prefix)[-1]` 作单测参考（不是生产算法），至少随机20个前缀比较，概率最大误差<=1e−7；多段分别测试。所有过滤概率和归一化 loglikelihood 保存。`sum(log_norm)` 与 `model.score(X,lengths)` 比对误差<=1e−5×max(1,abs(score))。每个时点概率非负、有限，和为1。

### 7.3 GMM 与状态模型补充

GMM：`sklearn.mixture.GaussianMixture(n_components=4,covariance_type='diag',reg_covar=1e-3,max_iter=300,tol=1e-4,n_init=1,random_state=seed)`；相同10个种子、同一 emission/scaler，选择有效训练 loglikelihood 最高者（训练平均责任概率>=2%，converged_ 为真）；GMM 的 p 为该观测 `predict_proba`，没有状态转移。与 HMM 的相同下游模型对照，检验时序状态转移是否有增益。K=2,3,5,6 重复 HMM 的固定流程作为稳健性分析（至少验证+历史OOS，全部记录，不能换主K），同时输出训练 BIC（对角协方差自由参数 `(K-1)+K*(K-1)+2*K*D`，N为唯一训练emission数）及样本外每观测平均 log likelihood。由于不同K标签身份不可直接比，不以名称比较收益。

### 7.4 状态 ID 对齐与稳定性

同一折内部使用原生 state id，不为经济解释重排序；跨种子/折比较时，把状态中心逆变换回原始 emission 单位，再用**初始训练期** scaler 的尺度归一，利用 `scipy.optimize.linear_sum_assignment` 最小化均值向量平方距离，将相同K状态匹配到初始2007–2013参考拟合。参考模型只用当期数据。对齐仅用于报告，不参与交易预测。报告匹配距离、共同日期 MAP 标签 ARI、状态概率相关性、状态占比、均值/方差、转移矩阵、期望持续长度 `1/(1-A_kk)`（单位为有效观察步）。若后续状态中心显著漂移或状态分裂，只称统计聚类，不强行赋予不变经济语义。每折输出原始与对齐后的状态映射。

## 8. 预测模型与实验矩阵

每个目标（30Y、10Y、TLT）单独拟合，主 h=5；全部模型共享相同训练截止及相同评价行。模型名称、输入及参数固定：

| ID | 方法 | 输入 |
|---|---|---|
| M0 | 零变化/零回报预测 | 无；预测基准 |
| M1 | 训练标签均值 | 无；预测基准 |
| M2 | Ridge | BASIC |
| M3 | Ridge | MACRO，但删除所有油价变量：两种油的1/5变化及spread两列 |
| M4 | Ridge | MACRO（含油） |
| M5 | Ridge | MACRO + GMM p |
| M6 | Ridge | MACRO + HMM p |
| M7 | Ridge | INTERACTION，使用GMM p |
| M8 | Ridge | INTERACTION，使用HMM p（主候选） |
| M9 | LightGBM | MACRO |
| M10 | LightGBM | MACRO + HMM p |

Ridge `fit_intercept=True, solver='svd'`；每种 Ridge 使用对应输入定义的训练 scaler（INTERACTION 按第5节先对 z 标准化，再直接拼接 p 和交互，不再次标准化；其他 Ridge 对全部输入列标准化）。候选 `alpha=[0.1,1,10,100,1000]`；M0/M1无调参。LightGBM 使用 `LGBMRegressor(objective='regression', learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=100, reg_lambda=10, reg_alpha=0, subsample=1, colsample_bytree=1, random_state=42, n_jobs=1, deterministic=True, force_col_wise=True, verbosity=-1)`，仅候选 `n_estimators=[100,300]`；不在测试集 early stop。禁止引入神经网络或自动超参搜索。

补充 M11：HMM-NORATES + M8（其他输入同M8）；M12：状态条件独立专家，按每行过滤概率 p_k 作 sample_weight 拟合 K 个 Ridge（同候选alpha，对所有专家使用同一alpha），预测为 `sum_k p_k*f_k(x)`；训练有效样本量 `ESS_k=(sum p_k)^2/sum p_k^2` 若小于100，使用该折 M4 的预测替代该专家，报告替代次数。M12只作结构对比。Markov-switching Regression 是可用后续扩展，但不加入本次必须实现的主实验，以免联合估计的样本和解释口径混淆；不得将本方案称为标准联合 Markov-switching 模型。h=1,10,20 至少对 M2/M4/M8/M9 重复开发冻结及历史OOS。HMM K 敏感性仅运行 M8 同流程。不得按敏感性结果改主规格。

## 9. 状态经济语义与冲击传导验证

**首先要区分状态与冲击。** HMM发现的是具有持续性的市场联合分布，不是天然识别的结构性供给/需求/货币政策冲击。即使油价、股票、利率方向符合经济学理论，也不能据此给State因果命名。执行以下固定检验，不通过不强行解释。

### 9.1 统计画像（无语义先验）

每折训练、验证、OOS 分别输出状态加权均值（原始8维及标准化8维）、标准差、分布箱线图、时间轴概率、状态占比、转移矩阵。权重是按共同观察日期的在线 p，避免一条陈旧观察在多决策日重复计数。用 20-observation moving-block bootstrap、2000次、seed42 对状态均值和主要状态占比给95%区间；分段内连续块，不跨长缺口。训练拟合不算外部验证。

### 9.2 独立供给信息检验（Känzig）

使用2025M12 vintage 日频 surprise，仅与其实际有数据的共同观察日匹配；记录真实非零事件日定义/缺失/零值语义。用同日观测更新后的 p（仅事后语义分析，可晚于事件日可得；不是交易信息）。分别输出每状态在正/负 surprise 日与对照日的平均 p、与 surprise 的 Spearman 相关性、事件样本量。方向按作者定义，不凭直觉反转；若无清晰符号定义，只报告绝对 surprise 与状态概率的关联。零值只有在源文档明确表示非事件时才作对照；否则对照不构造。使用月度块 bootstrap 2000次，保留事件聚类，报告置信区间及 Holm 多重校正；有效事件<30时仅描述，不报强推断。再按月对每日唯一共同观察 p 求平均，与 `Monthly` sheet 中 monthly surprise/VAR shock 分别比较，不混合两者；不插值。至少报告历史OOS（2017–2025）独立结果，训练画像另列。状态若显著富集供给新闻，也仅称“与独立供给新闻指标相关的状态”。

### 9.3 库存、工业生产、CPI 与事件窗口

按观察日期（非决策日期）将状态概率聚合为周/月均值，对库存周差分、INDPRO月环比、CPI月环比计算相关性和分组均值（事后验证，不是实时输入）。库存周定义为周五结束的日历周；同周不重复扩展；月度值按月键关联。月度/周度有效样本与缺失明确记录；统计结果是相关关系。对第3.3节事件窗口绘制油价、收益率、p 的时间序列，标记 observation date 和实际可用日期区别；不要将某个State强行命名为疫情或战争。输出 `state_semantics.csv`：state、hypothesis、supporting_evidence、contradicting_evidence、n、effect、CI、status（SUPPORTED_ASSOCIATION / INCONCLUSIVE / CONTRADICTED）。没有独立货币政策冲击工具变量，本阶段不声称识别货币政策因果冲击；如有必要后续单独立项。

### 9.4 条件传导检验

用 h=5 的30Y经济标签，估计条件预测模型：`y = b0 + b*x + sum_{k=1..K-1}(a_k*p_k + c_k*p_k*x) + controls + error`。x=标准化 oil_wti_1，controls=MACRO 中除 oil_wti_1 外全部列（使用同折训练参数标准化）。p0省略避免概率和为1的共线性。逐折拟合训练期 OLS（若秩不足记录，不自动删列），使用 `statsmodels` HAC 协方差，`maxlags=10`；输出各状态油价系数 b 或 b+c_k、区间及 `H0: c_1=...=c_(K-1)=0` 联合检验。训练期检验仅探索；独立 OOS 用冻结模型的预测误差改善、按状态分层的实测关系以及按年份的效应方向一致性验证。不要把回归系数称因果冲击响应；HMM 状态本身受油价及其他市场变量影响，存在内生性和 generated regressor 不确定性。补充报告 HMM-NORATES 结果。若想正式因果识别，需外生冲击工具变量或高频事件设计，不属于本次验收。

## 10. 回测：实际交易规则、资金、成本

### 10.1 交易日程

以 2017 年第一个 XNYS session 为基准锚点，原始日历索引每隔5个session生成一次决策日；不因缺数据、周末、节假日、模型预测好坏重新对齐。历史主回测只包含决策与完整退出均处于2017–2025的周期，2026单独按当年首session锚点生成；开发验证回测如做，2014首session锚点，同一规则。当天23:59形成预测，下一开盘执行。连续两个周期的退出和新进入是同一个开盘，目标仓位相同则不成交、不扣重复费用。历史主期末在最后完整周期退出开盘清仓，2026同理。持有现金/持仓期间每天仍输出净值；信号之间不做止损、加仓、换品种。若某个固定决策日缺特征、模型失败或预测非有限，目标仓位为0，记录 abstain；若缺真实成交Open，阻塞整个对应回测结果，不得跳过亏损区间或使用Close。

### 10.2 主策略及基准

主交易以直接预测 TLT 5日总回报模型的输出 `rhat` 为信号，不把30Y预测乘一个固定久期充当真实收益。选择 TLT 是因其有长期国债久期暴露及历史交易价格，非因为预先知道表现。M2至M10（及补充模型）分别独立回测；同样信号转换：`position_target=1 if rhat>0.001 else 0`（10BP 是固定门槛，基准单边5BP的两次成本，不随敏感性调参）。M0/M1可按同式输出作为零/均值预测交易对照。当前没有经验证的实际期货合约链，不加入期货收益。

另设两项基准：`BH` 首个共同执行开盘全仓TLT，直到末个完整周期退出开盘清仓；`CASH` 全程现金；`MOM` 在固定决策日 TLT 过去20个交易区间含分红收盘累计收益>0 则全仓，否则现金。缺数据同样 abstain。利率映射补充 `RATE_M8`：用M8预测30Y利率变化，若 `< -2 BP` 则全仓，否则现金；阈值固定，仅检查经济模型到交易的映射。不得选择表现最佳者作为新的“主策略”。

### 10.3 每日持有收益和手续费

不使用保证金；现金利息主规格为0（明确不等同现实现金账户）。所有策略统一资金 $100,000，美元计价。每天开盘按以下顺序更新：

1. 若上一开盘后持有TLT，开盘前交易净值乘 `g_s`（第5.3节含分配总回报近似）；若现金，净值不变。首日无上一持仓，不获得首日分配。
2. 若今天是指定执行日，按目标仓位0/1改变状态。0→1（全部现金买入）：净值除以 `1+c`；1→0：净值乘 `1-c`；不变：无费用。c=0.0005。该公式对应手续费按实际成交名义金额比例收取。采用允许碎股的连续资金假设，分配即时再投资，忽略市场冲击/税；因此是日线研究回测而非订单级成交证明。
3. 保存 pretrade_nav、posttrade_nav、position_before/after、gross_pnl、fee、net_pnl、entry/exit、actual_open、dividend、signal_time、model_id、predicted_value、trade_reason。最后退出日强制清仓并扣单边成本。回测日净值为 posttrade_nav，收益 `nav_s/nav_prev−1`，含首日买入成本（起始基准100,000）。

费用敏感性 c=0、0.001、0.002，固定同一信号，不重新选模型。补充现金机会成本：用上一开盘之前最近已知的 DGS3MO 作为年化代理，按相邻开盘之间自然日天数计算 `1+y3m/100*days/365`（y3m为原百分数，只除100一次），适用于所有策略的现金部分；这是近似而非真实票据持有收益。缺 y3m 时不输出该敏感性，不静默置零。主结论不能忽略高利率时期现金机会成本。

### 10.4 最少手工测试案例

- Open 100→102，无分配，买入/卖出各5BP：最终资金=`100000/(1.0005)*1.02*(0.9995)`，对比精确到1e−8相对误差。
- 上一日Open100，今日Open99，今日每股分配1：昨日持有者 g=1；今日新买入者不得重复获取分配。
- 两期连续目标1，无额外中间成交费用；缺信号变0仅在下一开盘成交；不得以同日收盘或开盘成交。
- 比较无费用与有费用相同目标序列，费用后净值不得更高；所有仓位只能0/1，NAV必须为正，现金日收益为0（主规格）。

## 11. 评价指标、统计检验与成功判定

### 11.1 预测层

所有模型：每年和历史OOS合并输出 `n, RMSE, MAE, R2_OOS, Pearson IC, Spearman Rank IC, directional_accuracy, bias`。`R2_OOS=1-SSE_model/SSE_M1`（M1为当时训练均值，不是测试均值）；RMSE等目标单位固定；方向正确仅在非零真实变化中统计（预测0记不正确），列样本数；IC常量预测置 NaN 并说明。预测指标按共同有效日期配对，另列全日期覆盖率。M8 vs M4、M8 vs M7、M4 vs M3、M10 vs M9 为预注册增量对比。主损失差为 `squared_error_baseline - squared_error_candidate`，正值有利候选，使用按时间对齐的20个交易日 moving-block bootstrap 2000次，seed42，不能跨缺口/年度边界；对重叠标签作敏感性仅取固定5日决策点。主对比 M8 vs M4 的30Y和TLT两项目标报告双侧95% CI；对其他探索性比较列Holm校正或明确未校正，不把多个试验中最好结果当显著。年度分布和各状态分层误差必须输出。

### 11.2 交易层

输出日净值与每期交易日志；累计收益、年化收益（CAGR，以真实自然日年数）、年化波动（252）、Sharpe（主规格日现金基准0，`sqrt(252)*mean/std`，std ddof=1）、Sortino（下行偏差以全部日收益的 min(r,0)^2 均值平方根）、最大回撤（含初始NAV）、Calmar、日95% CVaR（最差5%日损失平均）、交易次数、持仓天数比例、换手、成本总额、盈利周期占比、年度收益。零波动时比率记NaN。输出 `BH`/`CASH`/`MOM` 对照及 `M4`/`M7`/`M8` 风险比较。持仓日比例不同会导致收益与风险不公平，另报告策略收益对 BH 日收益的回归 beta 和 HAC 截距；该截距只是对一个基准的调整，不是已证实的纯Alpha。对 M8−M4 和 M8−M7 的日净收益差使用同一时间块配对 bootstrap，报告均值与95% CI；以连续历史OOS日轴为准，不因预测标签缺失删除真实损益日。逐年图、2008（训练期画像而非OOS交易）、2020、2022及2026事件复盘；禁止把排除危机后的结果作为主结果。

### 11.3 阶段判定（预先定义，不以赚钱为交付要求）

- `DATA_PASS`：第4节通过并保留原始数据/哈希/可得性证据；`PIT_INCOMPLETE` 则严格交易证据缺失。
- `MODEL_PASS`：所有主基线成功或明确失败，过滤和时点单测通过；有效HMM折覆盖>=90%且报告失败折；未达标标记 `MODEL_INCOMPLETE`，不是用别的K补救。
- `STATE_ASSOCIATION`：有独立语义证据与其区间，且不与主要外部证据矛盾时才能称有关联；不设强行通过的经济语义目标。若状态仅区分波动率或不稳定，结论就是如此。
- `PREDICTIVE_EVIDENCE`：B轨历史OOS中 M8 对 M4 的30Y或TLT预测损失改善且对应95% CI下界>0，报告各目标分别是否支持；A仅候选证据，不能替B。M8不如M7时，不声称时间转移带来增益。
- `TRADABLE_CANDIDATE`：B轨历史OOS，M8在基准成本后净收益为正，较M4与M7的日净收益差均为正且至少主比较M8−M4的95% CI下界>0，同时报告BH比较、风险与现金敏感性、费用敏感性。任何门槛不满足，结论为尚未支持或仅部分支持；不得通过事后改阈值获得PASS。即使通过也只允许作为纸面交易候选，不代表实盘有效。
- 必须独立报告工程完成度与研究结论；如B轨覆盖不足，PoC仍可完成A轨，严格结论为 `NOT_ESTABLISHED`。

## 12. 测试与审计（必须真实执行）

至少覆盖以下测试，不以数量替代正确性：

| 类别 | 必测项 |
|---|---|
| 下载与缓存 | mock分页、HTTP重试、错误HTML、空数据、重复下载哈希一致、秘密不泄漏 |
| 日期 | XNYS假期/提前收盘/DST，UTC与纽约日期，end排他，交易日索引不因dropna改变 |
| 清洗 | FRED缺值、重复冲突、油价跨零、利率BP换算、split异常、分配日期 |
| 可得性 | ALFRED回填排除、存档延迟、未来记录不可见、共同日期迟到不回补、陈旧观测 abstain、段间重置 |
| 特征 | 各公式手算、小样本roll窗口、目标列白名单、scaler只fit训练、未来突变不改变过去 |
| HMM | 过滤概率与前缀末端一致、状态行和、log likelihood、序列重置、同观测不重复发射、种子选择不读收益 |
| 切分 | 所有监督标签成熟、退出不跨训练边界、验证冻结hash、测试未来扰动不影响历史决策 |
| 回测 | 第10.4节全部案例、费用、终止清仓、缺价阻塞、现金账本、跨年信号、未成熟标签不入指标 |
| 可复现 | 同一原始hash/config/依赖版本两次运行主要预测与净值一致（数值容差1e−8），输出哈希差异说明 |

增设小型合成数据集仅用于测试：构造2状态可分 Gaussian HMM、含缺失、迟到、一次负油价与交易分配；严格隔离到 `tests/fixtures`，绝不能被真实 run 自动选入。真实下载失败不可用 synthetic 代替。执行 `pytest -q`、完整主实验、至少一次真实数据可重复小折运行（报告实际命令与结果）。若某步骤受阻，保留当前产物、命令、错误原文（脱敏）、下一步最小用户动作。

## 13. 最终交付清单（执行Agent按此返回）

必须有可运行源码、README（从零执行命令、环境、数据源）、锁定依赖、config、真实测试结果和以下文件；每个表有字段字典，不能只有截图或口头结论。

- `reports/data_audit.md`：数据覆盖、行数、数据量、下载失败、延迟分布、A/B差异、负油价处理、分红核对；`data/manifests/sources.jsonl` 及 SHA-256。
- `runs/<id>/states/{state_params,transition_matrix,state_profiles,state_alignment,state_probabilities}.parquet`（矩阵/参数可附JSON），逐折模型文件、每seed诊断、过滤概率时间轴图、状态画像热图、外部验证表。
- `runs/<id>/predictions/predictions.parquet`：track、fold、model、target、horizon、decision_date、feature_max_available_date、entry/exit、prediction、actual、valid、state_probs、artifact_hash；开发与OOS明确区分。`model_selection.json` 冻结选择清单。
- `runs/<id>/backtest/{daily_nav,orders,cycle_returns}.parquet`，净值、回撤、年度收益、仓位、费用敏感性图；每个模型对应真实执行区间，可追溯信号。
- `runs/<id>/metrics/{forecast_metrics,paired_tests,trade_metrics,state_tests}.csv`；`reports/state_analysis.md` 区分状态发现、外部语义支持与条件预测，不用因果化措辞。
- `reports/final_report.md` 中文，正文顺序固定：数据质量→状态画像与外部验证→收益率预测主结果→TLT预测→交易回测→消融→风险与失败→下一步。必须列全部M0–M10主模型结果（含失败）、A/B、2017–2025与2026分开、所有成本与K敏感性，不只给最优图。附所有绝对/相对收益及95% CI。说明 HMM/GMM 差异是否有增益、原油信息是否提供增量、利率预测是否转化为实际可交易收益。
- `reports/deviations.md`（没有偏离也写None）、运行环境、耗时、Git commit（本地即可）、测试日志、主要结果哈希；打印最终执行状态 `COMPLETE / PARTIAL / BLOCKED` 与第11.3节研究状态。压缩交付包只包含可共享代码、配置、审计、汇总结果，不默认附供应商限制数据或凭证。

### 建议执行顺序及停止条件

S0 初始化环境和配置；S1 下载与数据审计（A先行，B缺key时记录阻塞）；S2 生成时点特征和独立标签并完成单测；S3 开发验证和参数冻结；S4 OOS模型及状态语义检验；S5 实际可交易价格回测；S6 消融、统计与独立复核；S7 交付。可以并行下载与编写测试，但不得并行在未冻结的测试集上探索参数。每阶段先修复局部工程失败，最多按3.1重试网络；数据源、关键语义或研究假设冲突则停止相应实验，继续不依赖它的部分。只要未运行完整实验，不得报告“已验证Alpha”。

## 14. 数据、方法依据及边界

- FRED API 与历史存档：https://fred.stlouisfed.org/docs/api/fred/series_observations.html ；https://fred.stlouisfed.org/docs/api/fred/realtime_period.html
- FRED S&P 500历史限制：https://fred.stlouisfed.org/series/SP500 ；30Y断档：https://fred.stlouisfed.org/series/DGS30
- WTI与Brent官方历史：https://www.eia.gov/dnav/pet/hist/RWTCD.htm ；https://www.eia.gov/dnav/pet/hist/RBRTEd.htm ；负价格背景：https://www.eia.gov/todayinenergy/detail.php?id=43875
- TLT发行人：https://www.ishares.com/us/products/239454/ishares-20-year-treasury-bond-etf ；Yahoo下载文档：https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html
- Känzig 数据及说明：https://github.com/dkaenzig/oilsupplynews ；论文：https://doi.org/10.1257/aer.20190964
- HMM API：https://hmmlearn.readthedocs.io/en/stable/api.html ；Hamilton 状态切换模型参考：https://www.statsmodels.org/stable/examples/notebooks/generated/markov_autoregression.html

制定规范时已核查 FRED API、历史长度限制、30Y断档、负油价背景、Yahoo接口签名、TLT发行人页面、Känzig仓库说明及hmmlearn API；其余引用链接和实际 API key、下载内容、历史存档覆盖与列名需执行 Agent 按本规范核验，不能假设下载必然成功。日期、费用、状态数、阈值、时间切分与评价门槛属于本项目预设，不是实证结果或券商报价。第一阶段只研究日频现货信息与ETF交易，不检验分钟级跨资产领先性、不估计可交割债券DV01、不预测真实战争结局、不提供实盘交易建议。
