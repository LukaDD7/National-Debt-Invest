from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .download import ROOT, atomic_json, load_config, sha256_file, source_track, track_from_run, utc_now


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None, float_format: str = "{:.6g}") -> str:
    if frame.empty:
        return "无可用结果。"
    frame = frame[columns] if columns else frame
    headers = [str(column) for column in frame.columns]
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append("NaN" if not np.isfinite(value) else float_format.format(value))
            else:
                values.append(str(value).replace("|", "\\|"))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def create_plots(run_id: str) -> None:
    run_directory = ROOT / "runs" / run_id
    figure_directory = run_directory / "figures"
    figure_directory.mkdir(exist_ok=True)
    daily_path = run_directory / "backtest" / "daily_nav.parquet"
    if daily_path.exists():
        daily = pd.read_parquet(daily_path)
        main = daily[(daily["cost_bp"] == 5) & (~daily["cash_opportunity_cost"])]
        for split in main["split"].unique():
            subset = main[main["split"] == split]
            fig, ax = plt.subplots(figsize=(11, 6))
            for model in ["M4", "M7", "M8", "BH", "MOM", "CASH"]:
                series = subset[subset["model"] == model]
                if len(series):
                    ax.plot(series["date"], series["posttrade_nav"], label=model, linewidth=1.2)
            ax.set_title(f"TLT daily NAV: {split}")
            ax.set_ylabel("USD")
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(figure_directory / f"nav_{split}.png", dpi=160)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(11, 5))
            for model in ["M4", "M7", "M8", "BH"]:
                series = subset[subset["model"] == model].copy()
                if len(series):
                    drawdown = series["posttrade_nav"] / series["posttrade_nav"].cummax() - 1
                    ax.plot(series["date"], drawdown, label=model)
            ax.set_title(f"Drawdown: {split}")
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(figure_directory / f"drawdown_{split}.png", dpi=160)
            plt.close(fig)
        m8 = daily[(daily["model"] == "M8") & (~daily["cash_opportunity_cost"])]
        if len(m8):
            summary = m8.groupby(["split", "cost_bp"])["posttrade_nav"].last().unstack()
            ax = summary.T.plot(kind="bar", figsize=(9, 5))
            ax.set_ylabel("Final NAV (USD)")
            ax.set_title("M8 fee sensitivity")
            ax.figure.tight_layout()
            ax.figure.savefig(figure_directory / "m8_cost_sensitivity.png", dpi=160)
            plt.close(ax.figure)
    state_path = run_directory / "states" / "state_probabilities.parquet"
    if state_path.exists():
        probabilities = pd.read_parquet(state_path)
        latest_fold = probabilities["fold"].max()
        current = probabilities[probabilities["fold"] == latest_fold]
        current = current[current["first_emitted_on"].dt.year == latest_fold]
        if len(current):
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.stackplot(current["observation_date"], [current[f"p_s{k}"] for k in range(4)], labels=[f"State {k}" for k in range(4)])
            ax.set_title(f"Online filtered probabilities, fold {latest_fold}")
            ax.legend(loc="upper left")
            fig.tight_layout()
            fig.savefig(figure_directory / f"state_probabilities_{latest_fold}.png", dpi=160)
            plt.close(fig)
    profile_path = run_directory / "states" / "state_profiles.parquet"
    if profile_path.exists():
        profiles = pd.read_parquet(profile_path)
        profiles = profiles[(profiles["fold"] == profiles["fold"].max()) & (profiles["sample"] == "evaluation")]
        if len(profiles):
            matrix = profiles.pivot(index="feature", columns="state", values="weighted_mean")
            normalized = matrix.sub(matrix.mean(axis=1), axis=0).div(matrix.std(axis=1).replace(0, np.nan), axis=0)
            fig, ax = plt.subplots(figsize=(8, 6))
            image = ax.imshow(normalized, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
            ax.set_xticks(range(len(normalized.columns)), normalized.columns)
            ax.set_yticks(range(len(normalized.index)), normalized.index)
            ax.set_title("State profile: cross-state standardized means")
            fig.colorbar(image, ax=ax)
            fig.tight_layout()
            fig.savefig(figure_directory / "state_profile_heatmap.png", dpi=160)
            plt.close(fig)


def create_event_plots(run_id: str) -> None:
    from .pipeline import load_prepared
    track = track_from_run(run_id)
    _, stream, _, _ = load_prepared(track)
    state_path = ROOT / "runs" / run_id / "states" / "state_probabilities.parquet"
    if not state_path.exists():
        return
    probabilities = pd.read_parquet(state_path)
    for start, end in load_config()["external"]["event_windows"]:
        current = stream[(stream["observation_date"] >= start) & (stream["observation_date"] <= end)].copy()
        if current.empty:
            continue
        available_folds = sorted(probabilities["fold"].unique())
        year = pd.Timestamp(start).year
        fold = year if year in available_folds else min(available_folds)
        states = probabilities[(probabilities["fold"] == fold) & (probabilities["observation_date"] >= start) & (probabilities["observation_date"] <= end)]
        merged = current.merge(states, on=["observation_date", "first_emitted_on", "sequence_id"], how="left")
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
        axes[0].plot(merged["observation_date"], merged["wti"], label="WTI observation (USD/bbl)")
        axes[0].plot(merged["observation_date"], merged["brent"], label="Brent observation (USD/bbl)")
        axes[0].legend()
        axes[1].plot(merged["observation_date"], merged["y30"], color="darkred", label="30Y observation (%)")
        axes[1].legend()
        for state in range(4):
            axes[2].plot(merged["observation_date"], merged[f"p_s{state}"], label=f"State {state}")
        axes[2].scatter(merged["first_emitted_on"], np.ones(len(merged)), marker="|", color="black", label="First emitted on")
        axes[2].set_ylim(-0.02, 1.08)
        axes[2].legend(ncol=3)
        fig.suptitle(f"Event window {start} to {end}; fold {fold}; observation vs availability dates")
        fig.tight_layout()
        fig.savefig(ROOT / "runs" / run_id / "figures" / f"event_{start}_{end}.png", dpi=150)
        plt.close(fig)


def research_status(run_id: str) -> dict[str, str]:
    track = track_from_run(run_id)
    base_track = source_track(track)
    run_directory = ROOT / "runs" / run_id
    status: dict[str, str] = {}
    audit_path = ROOT / "data" / "manifests" / f"data_audit_{track}.csv"
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        common = audit[(audit["series"] == "COMMON_STREAM") & (audit["year"] < 2026)]
        as_bool = lambda column: common[column].fillna(False).map(lambda value: value if isinstance(value, (bool, np.bool_)) else str(value).strip().lower() == "true")
        passed = as_bool("common_coverage_pass_80pct").all() and as_bool("decision_availability_pass_90pct").all()
        status["DATA"] = "DATA_PASS" if passed else ("PIT_INCOMPLETE" if base_track == "pit" else "DATA_INCOMPLETE")
    else:
        status["DATA"] = "DATA_INCOMPLETE"
    fit_path = run_directory / "states" / "fit_summary.csv"
    if fit_path.exists():
        fit = pd.read_csv(fit_path)
        hmm = fit[fit["state_kind"] == "hmm"]
        coverage = (hmm["status"] == "success").mean() if len(hmm) else 0
        status["MODEL"] = "MODEL_PASS" if coverage >= 0.9 else "MODEL_INCOMPLETE"
    else:
        status["MODEL"] = "MODEL_INCOMPLETE"
    semantics_path = run_directory / "metrics" / "state_semantics.csv"
    status["STATE_ASSOCIATION"] = "INCONCLUSIVE"
    if semantics_path.exists():
        semantics = pd.read_csv(semantics_path)
        contradicted = (semantics["status"] == "CONTRADICTED").any()
        supported = (semantics["status"] == "SUPPORTED_ASSOCIATION").any()
        if supported and not contradicted:
            status["STATE_ASSOCIATION"] = "SUPPORTED_ASSOCIATION"
    paired_path = run_directory / "metrics" / "paired_tests.csv"
    predictive = False
    if base_track == "pit" and status.get("DATA") == "DATA_PASS" and paired_path.exists():
        paired = pd.read_csv(paired_path)
        selected = paired[(paired["split"] == "historical_oos") & (paired["candidate"] == "M8") & (paired["baseline"] == "M4") & (paired["target"].isin(["y30", "tlt"])) & (paired["sample"] == "all_valid_paired") & (paired["horizon"] == 5)]
        predictive = bool(len(selected) and ((selected["effect"] > 0) & (selected["ci_lower"] > 0)).any())
    status["PREDICTIVE_EVIDENCE"] = "SUPPORTED" if predictive else "NOT_ESTABLISHED"
    tradable = False
    trade_path = run_directory / "metrics" / "trade_metrics.csv"
    paired_trade_path = run_directory / "metrics" / "paired_trade_tests.csv"
    if base_track == "pit" and status.get("DATA") == "DATA_PASS" and trade_path.exists() and paired_trade_path.exists():
        trades = pd.read_csv(trade_path)
        m8 = trades[(trades["split"] == "historical_oos") & (trades["model"] == "M8") & (trades["cost_bp"] == 5) & (~trades["cash_opportunity_cost"])]
        pairs = pd.read_csv(paired_trade_path)
        pairs = pairs[(pairs["split"] == "historical_oos") & (pairs["candidate"] == "M8")]
        main = pairs[pairs["baseline"] == "M4"]
        tradable = bool(len(m8) and m8.iloc[0]["total_return"] > 0 and len(pairs) == 2 and (pairs["effect"] > 0).all() and len(main) and main.iloc[0]["ci_lower"] > 0)
    status["TRADABLE_CANDIDATE"] = "SUPPORTED_PAPER_ONLY" if tradable else "NOT_ESTABLISHED"
    return status


def generate_run_report(run_id: str) -> None:
    run_directory = ROOT / "runs" / run_id
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    create_plots(run_id)
    create_event_plots(run_id)
    forecast = pd.read_csv(run_directory / "metrics" / "forecast_metrics.csv")
    trades = pd.read_csv(run_directory / "metrics" / "trade_metrics.csv")
    paired = pd.read_csv(run_directory / "metrics" / "paired_tests.csv")
    status = research_status(run_id)
    atomic_json(run_directory / "research_status.json", status)
    main = forecast[(forecast["split"] == "historical_oos") & (forecast["period"] == "ALL") & (forecast["horizon"] == 5) & (forecast["model"].isin([f"M{i}" for i in range(11)]))]
    review = forecast[(forecast["split"] == "review_2026") & (forecast["period"] == "ALL") & (forecast["horizon"] == 5) & (forecast["model"].isin([f"M{i}" for i in range(11)]))]
    main_trades = trades[(trades["split"] == "historical_oos") & (trades["cost_bp"] == 5) & (~trades["cash_opportunity_cost"])]
    state_text = f"""# 状态画像与外部验证：{run_id}

状态是 Gaussian HMM 对八维市场联合变化的持续统计聚类，不是天然识别的结构性冲击。生产概率全部来自新共同观察上的在线前向过滤；没有使用平滑概率或 Viterbi 路径交易。

- `states/state_params*.json`：各折原生状态参数、BIC、转移矩阵和期望持续长度。
- `states/state_probabilities.parquet`：逐折在线过滤概率。
- `states/state_profiles.parquet`：训练与评价期的概率加权原始 emission 画像。
- `states/state_alignment.parquet`：仅用于报告的跨折匈牙利对齐、ARI 与概率相关性。
- `metrics/conditional_transmission.csv`：HAC(10) 条件油价系数与交互联合检验；不是因果响应。
- `metrics/state_tests.csv`：独立外部数据的关联结果与样本量。

状态名称保持原生 ID。跨折对齐不改变任何预测或交易。只有独立数据支持且区间不与主要证据矛盾时，才可称为有关联；否则保持 INCONCLUSIVE。
"""
    (reports / f"state_analysis_{run_id}.md").write_text(state_text)
    if track_from_run(run_id) == "proxy" or not (reports / "state_analysis.md").exists():
        (reports / "state_analysis.md").write_text(state_text)
    paired_main = paired[(paired["split"] == "historical_oos") & (paired["horizon"] == 5) & (paired["sample"] == "all_valid_paired")]
    text = f"""# MacroQuant-01 中文研究报告：{run_id}

执行状态见 `runs/{run_id}/research_status.json`。本报告区分工程完成、统计关联、样本外预测和实际交易价值；2017–2025 是回顾式历史样本外，2026 单独复盘，均不是未来盲测保证。

## 1. 数据质量

数据源、Series ID、原始哈希与抓取时间见 `data/manifests/sources.jsonl`，年度覆盖和延迟见 `data/manifests/data_audit_{track_from_run(run_id)}.csv`。Track A 的五交易日延迟只是保守代理；Track B 使用 ALFRED 初次存档及严格下一交易日可得规则。WTI 负值保留并采用 asinh 尺度变换；利率变化乘 100 转为 BP。Yahoo 开盘、分配、拆股与结构异常单独审计，未用 Adj Close 代替成交开盘价。

数据状态：**{status['DATA']}**。

## 2. 状态画像与外部验证

详见 `reports/state_analysis_{run_id}.md`、状态参数/概率/画像表和 `figures/state_profile_heatmap.png`。状态为统计聚类，外部结果只支持或否定关联，不作供给、需求或货币政策因果命名。

## 3. 收益率预测主结果

下表列出 h=5 的 M0–M10 全部可用主模型，失败模型保留在 `logs/model_diagnostics.csv`。

{markdown_table(main[main['target'].isin(['y30', 'y10'])], ['target', 'model', 'n', 'RMSE', 'MAE', 'R2_OOS', 'Pearson_IC', 'Spearman_Rank_IC', 'directional_accuracy', 'bias'])}

预注册配对损失差为基线误差减候选误差，正值有利于候选；区间采用 20 日移动块 bootstrap 2000 次，seed=42。

{markdown_table(paired_main[paired_main['target'].isin(['y30', 'y10'])], ['target', 'candidate', 'baseline', 'n', 'effect', 'ci_lower', 'ci_upper', 'status'])}

## 4. TLT 预测

{markdown_table(main[main['target'] == 'tlt'], ['model', 'n', 'RMSE', 'MAE', 'R2_OOS', 'Pearson_IC', 'Spearman_Rank_IC', 'directional_accuracy', 'bias'])}

## 5. 交易回测

主规格初始资金 100,000 美元，单边 5BP，现金收益 0，下一开盘成交，固定信号阈值 10BP。净值包含真实开盘间分配与费用，期末强制清仓。

{markdown_table(main_trades, ['model', 'total_return', 'CAGR', 'annual_volatility', 'Sharpe', 'Sortino', 'max_drawdown', 'daily_95_CVaR', 'trade_count', 'holding_days_fraction', 'cost_total', 'BH_beta', 'BH_HAC_daily_intercept'])}

费用 0/5/10/20BP、现金机会成本、年度收益、BH/MOM/CASH 与逐日配对 CI 均在 `metrics/trade_metrics.csv` 和 `metrics/paired_trade_tests.csv`。图见 `figures/nav_historical_oos.png`、`drawdown_historical_oos.png` 和 `m8_cost_sensitivity.png`。

## 6. 消融与敏感性

完整结果包含 M3/M4 原油信息消融、M6/M8 HMM 与 M5/M7 GMM 对照、M9/M10 树模型、M11 HMM-NORATES、M12 状态条件专家，以及 K=2/3/5/6 和 h=1/10/20。此处不按敏感性结果重选主模型；所有结果见 `forecast_metrics.csv`、`trade_metrics.csv` 和冻结的 `model_selection.json`。

## 7. 2026 独立复盘

{markdown_table(review, ['target', 'model', 'n', 'RMSE', 'R2_OOS', 'Pearson_IC', 'directional_accuracy'])}

2026 交易结果与 2017–2025 分开保存，未用于任何参数、阈值或模型选择。

## 8. 风险与失败

工程模型状态：**{status['MODEL']}**；预测证据：**{status['PREDICTIVE_EVIDENCE']}**；交易候选：**{status['TRADABLE_CANDIDATE']}**。负结果、未收敛种子、缺折、数据排除与回测失败均保留。历史净值不是实盘证明，现金零利率、碎股、分配即时再投资和日线开盘成交均为研究近似。

## 9. 下一步

先复核所有数据与代码审计证据，再考虑固定参数的纸面交易。若严格 Track B 覆盖不足，结论保持 NOT_ESTABLISHED；若需因果识别，应另立高频事件或外生工具变量项目，不改变本研究口径。
"""
    (reports / f"final_report_{run_id}.md").write_text(text)
    if track_from_run(run_id) == "proxy" or not (reports / "final_report.md").exists():
        (reports / "final_report.md").write_text(text)
    hashes = {}
    for path in sorted(run_directory.rglob("*")):
        if path.is_file() and path.suffix in {".parquet", ".csv", ".json"}:
            hashes[str(path.relative_to(ROOT))] = sha256_file(path)
    atomic_json(run_directory / "output_hashes.json", hashes)


def generate_all_reports() -> None:
    runs = sorted(path for path in (ROOT / "runs").iterdir() if path.is_dir() and (path / "run_metadata.json").exists() and (path / "predictions" / "predictions.parquet").exists())
    for path in runs:
        generate_run_report(path.name)
    completed_tracks = {track_from_run(path.name) for path in runs}
    status = "COMPLETE" if completed_tracks == {"proxy", "pit", "proxy_lag1", "proxy_lag10"} else "PARTIAL"
    environment = {
        "generated_at_utc": utc_now(), "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "runs": [path.name for path in runs], "execution_status": status,
    }
    atomic_json(ROOT / "reports" / "environment.json", environment)
    print(f"EXECUTION_STATUS={status}")
    for path in runs:
        print(path.name, json.dumps(research_status(path.name), sort_keys=True))


def write_deviations() -> None:
    text = """# 偏离与兼容性记录

- 研究设计、数据源、Series ID、切分、特征、标签、模型、交易规则与评价门槛：None。
- 本机 `yfinance 1.8.0` 未按指定超时终止且 Yahoo 返回 HTTP 429；在说明书允许范围内改用 `yfinance==0.2.54`，仅修复请求超时和重试，不改变字段或参数。
- 本机项目位于 iCloud Drive，虚拟环境曾被标记为 `compressed,dataless` 导致导入超时；改用项目内 `.venv.nosync` 并显式设置 `PYTHONPATH=src`。这是环境兼容，不改变计算。
- Yahoo 原始 TLT 表漏记发行人明确列示的 2012-11-01 分配 0.269553 美元/股；原始文件不变，仅在衍生表按 `data/manifests/tlt_distribution_corrections.csv` 显式补记。该表保存发行人原始路径和 SHA-256；其他分配差异仍阻塞。该笔仅涉及训练期，不涉及 2017 年后的交易区间。
- SPY 发行人完整历史分配文件未取得，相关覆盖标记为 PARTIAL，不声称已经逐笔核实。
"""
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "deviations.md").write_text(text)
