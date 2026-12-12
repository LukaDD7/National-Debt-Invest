# 状态画像与外部验证：proxy_lag1_20261212T123700Z

状态是 Gaussian HMM 对八维市场联合变化的持续统计聚类，不是天然识别的结构性冲击。生产概率全部来自新共同观察上的在线前向过滤；没有使用平滑概率或 Viterbi 路径交易。

- `states/state_params*.json`：各折原生状态参数、BIC、转移矩阵和期望持续长度。
- `states/state_probabilities.parquet`：逐折在线过滤概率。
- `states/state_profiles.parquet`：训练与评价期的概率加权原始 emission 画像。
- `states/state_alignment.parquet`：仅用于报告的跨折匈牙利对齐、ARI 与概率相关性。
- `metrics/conditional_transmission.csv`：HAC(10) 条件油价系数与交互联合检验；不是因果响应。
- `metrics/state_tests.csv`：独立外部数据的关联结果与样本量。

状态名称保持原生 ID。跨折对齐不改变任何预测或交易。只有独立数据支持且区间不与主要证据矛盾时，才可称为有关联；否则保持 INCONCLUSIVE。
