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
    frame = frame.reindex(columns=columns) if columns else frame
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
        pairs = pairs.reindex(columns=["split", "candidate", "baseline", "effect", "ci_lower"])
        pairs = pairs[(pairs["split"] == "historical_oos") & (pairs["candidate"] == "M8") & pairs["baseline"].isin(["M4", "M7"])]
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
    execution_path = run_directory / "execution_status.json"
    if execution_path.exists() and json.loads(execution_path.read_text()).get("status") == "NO_VALID_SAMPLES":
        status = research_status(run_id)
        atomic_json(run_directory / "research_status.json", status)
        diagnostics = pd.read_csv(run_directory / "logs" / "model_diagnostics.csv")
        text = f"""# MacroQuant-01 延迟敏感性实验：{run_id}

实验按冻结配置完成，结局为 **NO_VALID_SAMPLES**。10 个 XNYS 交易日至少跨越 14 个自然日，超过既定的 10 自然日最大观察年龄，因此全部特征无效，2014–2016 没有候选预测。没有放宽阈值、删除样本或生成虚假回测。

- 模型诊断失败记录：{len(diagnostics)} 条，全部保留。
- 冻结参数清单：空；预测数：0；交易与显著性检验：不适用。
- 数据状态：{status['DATA']}；模型状态：{status['MODEL']}。
- 预测证据与实际交易价值：NOT_ESTABLISHED。
- 独立审计见 `runs/{run_id}/logs/independent_audit.md`。
"""
        (reports / f"final_report_{run_id}.md").write_text(text)
        return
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


def generate_combined_report(runs: list[Path]) -> str:
    latest = {track_from_run(path.name): path for path in runs}
    statuses = []
    for track, path in latest.items():
        row = {"track": track, "run_id": path.name, **research_status(path.name)}
        execution_path = path / "execution_status.json"
        row["EXPERIMENT"] = json.loads(execution_path.read_text())["status"] if execution_path.exists() else "RESULTS_GENERATED"
        audit_path = path / "logs" / "independent_audit.json"
        row["INDEPENDENT_AUDIT"] = json.loads(audit_path.read_text())["status"] if audit_path.exists() else "NOT_RUN"
        statuses.append(row)
    status_frame = pd.DataFrame(statuses)

    def tables(name: str, directory: str = "metrics") -> pd.DataFrame:
        frames = []
        for track, path in latest.items():
            source = path / directory / name
            if source.exists():
                frame = pd.read_csv(source) if source.suffix == ".csv" else pd.read_parquet(source)
                frame.insert(0, "track", track)
                frame.insert(1, "run_id", path.name)
                frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    forecast = tables("forecast_metrics.csv")
    paired = tables("paired_tests.csv")
    trades = tables("trade_metrics.csv")
    paired_trades = tables("paired_trade_tests.csv")
    state_tests = tables("state_tests.csv")
    transmission = tables("conditional_transmission.csv")
    main_tracks = ["proxy", "pit"]
    primary = forecast[(forecast["track"].isin(main_tracks)) & (forecast["split"] == "historical_oos") & (forecast["period"] == "ALL") & (forecast["horizon"] == 5) & (forecast["model"].isin([f"M{i}" for i in range(11)]))]
    review = forecast[(forecast["track"].isin(main_tracks)) & (forecast["split"] == "review_2026") & (forecast["period"] == "ALL") & (forecast["horizon"] == 5) & (forecast["model"].isin([f"M{i}" for i in range(11)]))]
    historical_trades = trades[(trades["track"].isin(main_tracks)) & (trades["split"] == "historical_oos") & (trades["cost_bp"] == 5) & (~trades["cash_opportunity_cost"])]
    review_trades = trades[(trades["track"].isin(main_tracks)) & (trades["split"] == "review_2026") & (trades["cost_bp"] == 5) & (~trades["cash_opportunity_cost"])]
    intervals = paired[(paired["track"].isin(main_tracks)) & (paired["split"] == "historical_oos") & (paired["horizon"] == 5)]
    state_supported = state_tests[state_tests["association_status"] == "SUPPORTED_ASSOCIATION"] if len(state_tests) and "association_status" in state_tests else pd.DataFrame()
    joint = transmission[transmission["status"] == "OK"].groupby("track")["joint_interaction_pvalue"].agg(["min", "max"]).reset_index() if len(transmission) and "joint_interaction_pvalue" in transmission else pd.DataFrame()
    horizons = forecast[(forecast["track"].isin(main_tracks)) & (forecast["split"] == "historical_oos") & (forecast["period"] == "ALL") & (forecast["horizon"].isin([1, 10, 20])) & (forecast["model"].isin(["M2", "M4", "M8", "M9"]))]
    ks = forecast[(forecast["track"].isin(main_tracks)) & (forecast["split"] == "historical_oos") & (forecast["period"] == "ALL") & (forecast["horizon"] == 5) & (forecast["model"].str.startswith("M8_K"))]
    supplements = forecast[(forecast["track"].isin(main_tracks)) & (forecast["split"] == "historical_oos") & (forecast["period"] == "ALL") & (forecast["horizon"] == 5) & (forecast["model"].isin(["M11", "M12"]))]
    costs = trades[(trades["track"].isin(main_tracks)) & (trades["split"] == "historical_oos") & (trades["model"].isin(["M8", "BH"])) & (~trades["cash_opportunity_cost"])]
    cash = trades[(trades["track"].isin(main_tracks)) & (trades["split"] == "historical_oos") & (trades["model"] == "M8") & (trades["cost_bp"] == 5)]
    lags = forecast[(forecast["track"].isin(["proxy_lag1", "proxy_lag10"])) & (forecast["split"] == "historical_oos") & (forecast["period"] == "ALL") & (forecast["horizon"] == 5) & (forecast["model"].isin(["M4", "M8"]))]
    failures = []
    for track, path in latest.items():
        diagnostics = pd.read_csv(path / "logs" / "model_diagnostics.csv")
        states = pd.read_csv(path / "states" / "fit_summary.csv")
        failure_path = path / "backtest" / "failures.csv"
        backtest_failure_count = len(pd.read_csv(failure_path)) if failure_path.exists() and failure_path.stat().st_size > 1 else 0
        failures.append({"track": track, "prediction_failure_records": int((diagnostics["status"] == "failed").sum()), "state_failure_fits": int((states["status"] != "success").sum()), "main_hmm_success_folds": int(((states["state_kind"] == "hmm") & (states["status"] == "success")).sum()), "backtest_failure_records": backtest_failure_count})
    audit_rows = []
    for track in latest:
        path = ROOT / "data" / "manifests" / f"data_audit_{track}.csv"
        if not path.exists():
            continue
        audit = pd.read_csv(path)
        common = audit[(audit["series"] == "COMMON_STREAM") & (audit["year"] < 2026)]
        etf = audit[audit["series"].isin(["spy", "tlt"])]
        audit_rows.append({"track": track, "common_full_years": len(common), "common_coverage_min": common["nonmissing"].div(common["expected_sessions"]).min(), "decision_availability_min": common["decision_availability"].min(), "etf_coverage_min": 1 - etf["missing_rate"].max(), "common_rows": int(common["nonmissing"].sum())})
    text = f"""# MacroQuant-01 中文最终研究报告

本报告由真实输出自动生成。工程执行状态见 `reports/environment.json`；研究状态不是盈利评级。`python -m pytest -q` 的真实日志见 `reports/test_log.txt`；每个 run 的独立审计给出真实小折复核命令与数值结果。2017–2025 为回顾式逐年历史样本外，2026 单独复盘，均不等于未来盲测或实盘证明。Track A 是快照加固定延迟的代理证据；Track B 才使用 ALFRED 初次存档，但若数据覆盖不足，严格预测与交易结论仍为 NOT_ESTABLISHED。

## 执行与研究状态

{markdown_table(status_frame)}

## 1. 数据质量

{markdown_table(pd.DataFrame(audit_rows))}

数据源、脱敏请求、抓取时间与 SHA-256 见 `data/manifests/sources.jsonl`；逐年延迟、缺失、回填排除见 `data_audit_*.csv`。TLT 原始 Yahoo 漏记的 2012-11-01 分配按发行人证据显式补记，原始异常保留；SPY 完整发行人分配历史未取得，核验状态 PARTIAL。负 WTI 保留，不用对数价格。所有轨道使用相同原始行情，不因结果替换数据。

## 2. 状态画像与外部验证

HMM/GMM 是统计聚类；生产使用在线 forward filtering，不使用 smoothing 或 Viterbi 交易。画像、种子、转移矩阵、标准化参数、跨折对齐和区间位于各 run 的 `states/`。跨折对齐只用于展示。外部检验来自 Känzig、EIA、INDPRO、CPI；月度/事件块区间及 Holm 结果见 `state_tests.csv`、`external_state_tests.csv` 和 `state_semantics.csv`。

达到预设关联条件的记录如下；空表表示没有支持记录，不作因果命名。

{markdown_table(state_supported, ['track', 'external_series', 'state', 'n', 'effect', 'ci_lower', 'ci_upper', 'p_holm', 'status'])}

条件油价系数是 HAC(10) 条件预测关系，不是因果冲击响应。各折交互联合检验 p 值范围：

{markdown_table(joint)}

## 3. 收益率预测主结果

M0–M10 全部可用主模型如下；失败不以删除模型方式处理，详见第 7 节与诊断日志。R2_OOS 基准是逐折训练均值 M1。

{markdown_table(primary[primary['target'].isin(['y30', 'y10'])], ['track', 'target', 'model', 'n', 'RMSE', 'MAE', 'R2_OOS', 'Pearson_IC', 'Spearman_Rank_IC', 'directional_accuracy', 'bias'])}

预注册损失差为基线平方误差减候选平方误差，正值有利候选；区间采用 20 日 moving-block bootstrap 2000 次、seed42。主 CI 下界不大于 0 就不能声称增量预测成立。

{markdown_table(intervals[intervals['target'].isin(['y30', 'y10'])], ['track', 'target', 'candidate', 'baseline', 'sample', 'n', 'effect', 'ci_lower', 'ci_upper', 'status'])}

## 4. TLT 预测

{markdown_table(primary[primary['target'] == 'tlt'], ['track', 'model', 'n', 'RMSE', 'MAE', 'R2_OOS', 'Pearson_IC', 'Spearman_Rank_IC', 'directional_accuracy', 'bias'])}

{markdown_table(intervals[intervals['target'] == 'tlt'], ['track', 'candidate', 'baseline', 'sample', 'n', 'effect', 'ci_lower', 'ci_upper', 'status'])}

## 5. 交易回测

主规格为 100,000 美元、单边 5BP、现金收益 0、下一开盘成交、10BP 固定信号阈值；收益包含持有期分配和退出费用。下表包括所有可用模型与固定基准，历史净值连续而非逐年重置。

{markdown_table(historical_trades, ['track', 'model', 'total_return', 'CAGR', 'annual_volatility', 'Sharpe', 'Sortino', 'max_drawdown', 'Calmar', 'daily_95_CVaR', 'trade_count', 'holding_days_fraction', 'cost_total', 'BH_beta', 'BH_HAC_daily_intercept'])}

M8 相对 M4/M7 的逐日净收益差及 95% CI；正值有利 M8。

{markdown_table(paired_trades[paired_trades['track'].isin(main_tracks) & (paired_trades['split'] == 'historical_oos')], ['track', 'candidate', 'baseline', 'n', 'effect', 'ci_lower', 'ci_upper'])}

2026 预测与交易单独复盘：

{markdown_table(review, ['track', 'target', 'model', 'n', 'RMSE', 'MAE', 'R2_OOS', 'Pearson_IC', 'directional_accuracy'])}

{markdown_table(review_trades, ['track', 'model', 'total_return', 'CAGR', 'annual_volatility', 'Sharpe', 'max_drawdown', 'trade_count', 'cost_total'])}

## 6. 消融与敏感性

h=1/10/20 固定模型结果：

{markdown_table(horizons, ['track', 'target', 'horizon', 'model', 'n', 'RMSE', 'R2_OOS', 'Pearson_IC', 'directional_accuracy'])}

K=2/3/5/6 与 M11/M12 补充结果；缺行表示预注册拟合失败，不能改 K 补救。

{markdown_table(ks, ['track', 'target', 'model', 'n', 'RMSE', 'R2_OOS', 'Pearson_IC'])}

{markdown_table(supplements, ['track', 'target', 'model', 'n', 'RMSE', 'R2_OOS', 'Pearson_IC'])}

全部成本与现金机会成本敏感性：

{markdown_table(costs, ['track', 'model', 'cost_bp', 'total_return', 'CAGR', 'Sharpe', 'max_drawdown', 'cost_total'])}

{markdown_table(cash, ['track', 'cost_bp', 'cash_opportunity_cost', 'total_return', 'CAGR', 'Sharpe', 'max_drawdown'])}

固定 1 日和 10 日 Track A 延迟敏感性独立冻结、独立运行，不择优替换主规格：

{markdown_table(lags, ['track', 'target', 'model', 'n', 'RMSE', 'R2_OOS', 'Pearson_IC'])}

## 7. 风险与失败

{markdown_table(pd.DataFrame(failures))}

K=5/6、M11 等失败折保留在 `states/fit_summary.csv`、`model_diagnostics.csv` 和被中断的旧 run；没有自动减 K、改先验或删除困难样本。现金零利率、碎股、分配即时再投资、日线开盘成交均为研究近似。Track A 的负或正结果都不能替代严格 B 轨证据；即使 B 轨通过也只支持纸面研究候选，不构成实盘建议。

## 8. 下一步

先阅读每个 run 的独立审计、输出哈希、原始分配对账和失败日志。若 PIT_INCOMPLETE，应把主要工作解释为历史存档覆盖限制，而不是缩短样本；若 M8 相对 M4/M7 的 CI 不通过，结论保持未建立。后续真正前瞻纸面验证必须另起冻结阶段，不能用本次 OOS 反复调参。因果识别需要另立外生冲击或高频事件设计。
"""
    (ROOT / "reports" / "final_report.md").write_text(text)
    state_text = "# 状态画像与外部验证汇总\n\n" + markdown_table(status_frame, ["track", "run_id", "MODEL", "STATE_ASSOCIATION"]) + "\n\n## 达到预设关联条件的外部记录\n\n" + markdown_table(state_supported, ['track', 'external_series', 'state', 'n', 'effect', 'ci_lower', 'ci_upper', 'p_holm', 'status']) + "\n\n状态仅为统计聚类；在线过滤用于预测，跨折对齐与事后外部验证不参与交易。所有效应、区间、样本量、失败和相反证据见各 run 的 states 与 metrics 文件。\n"
    (ROOT / "reports" / "state_analysis.md").write_text(state_text)
    return text


def generate_data_audit_report() -> None:
    rows = []
    for track in ["proxy", "pit", "proxy_lag1", "proxy_lag10"]:
        path = ROOT / "data" / "manifests" / f"data_audit_{track}.csv"
        if not path.exists():
            continue
        audit = pd.read_csv(path)
        common = audit[(audit["series"] == "COMMON_STREAM") & (audit["year"] < 2026)]
        etf = audit[audit["series"].isin(["spy", "tlt"])]
        rows.append({"track": track, "full_years": len(common), "common_min_coverage": (common["nonmissing"] / common["expected_sessions"]).min(), "decision_min_availability": common["decision_availability"].min(), "common_observations": int(common["nonmissing"].sum()), "etf_min_coverage": 1 - etf["missing_rate"].max(), "etf_max_missing_sessions": int(etf["longest_consecutive_missing"].max())})
    comparisons = []
    proxy_path = ROOT / "data" / "processed" / "proxy" / "observations.parquet"
    pit_path = ROOT / "data" / "processed" / "pit" / "observations.parquet"
    if proxy_path.exists() and pit_path.exists():
        proxy = pd.read_parquet(proxy_path)
        pit = pd.read_parquet(pit_path)
        for series in sorted(set(proxy["series"]) & set(pit["series"])):
            left = proxy[(proxy["series"] == series) & proxy["value"].notna()][["observation_date", "value"]]
            right = pit[(pit["series"] == series) & pit["value"].notna()][["observation_date", "value", "available_date"]]
            joined = left.merge(right, on="observation_date", suffixes=("_proxy", "_pit"))
            if not len(joined):
                continue
            difference = joined["value_pit"] - joined["value_proxy"]
            delay = (joined["available_date"] - joined["observation_date"]).dt.days
            comparisons.append({"series": series, "shared_nonmissing": len(joined), "unequal_values": int((difference.abs() > 1e-12).sum()), "max_abs_difference": difference.abs().max(), "pit_delay_p50_days": delay.quantile(0.5), "pit_delay_p95_days": delay.quantile(0.95), "pit_first_observation": right["observation_date"].min(), "pit_last_observation": right["observation_date"].max()})
    manifest_path = ROOT / "data" / "manifests" / "sources.jsonl"
    records = [json.loads(line) for line in manifest_path.read_text().splitlines()] if manifest_path.exists() else []
    manifest = pd.DataFrame(records)
    downloads = manifest.groupby(["track", "status"]).size().rename("records").reset_index() if len(manifest) else pd.DataFrame()
    text = f"""# 数据审计

## 覆盖率与决策可用率

{markdown_table(pd.DataFrame(rows))}

完整年份门槛为 SPY/TLT 每年交易日覆盖至少 99%、共同观察流至少 80%、有效决策至少 90%。2026 部分年单独报告，不参与完整年判定。任何 Track B 早期不足都保持原切分并标记 PIT_INCOMPLETE，不用 Track A 值替代。逐年应有交易日、非空、缺失、延迟 p50/p95/max、迟到/回填和最长连续缺失见机器可读 `data/manifests/data_audit_*.csv`。

## 下载记录

{markdown_table(downloads)}

失败记录包含无 ALFRED 存档年份和网络失败，均保留；`sources.jsonl` 保存脱敏 URL、参数、UTC 抓取时间、原始路径与 SHA-256。Track A 使用 2005-01-01 至 2026-12-11 当前快照及固定延迟；Track B 先取 output_type=4，五点核验发现有效初次值缺失后按说明书既定回退到同序列 output_type=1 全实时区间并取最早非缺失版本，再用五个分散日期的独立 output_type=1 查询核验。可全实时查询的序列直接分页；只有超过 2,000 vintage 硬限制的序列按实时年份分片，并强制通过独立五点核验。实时年份分片曾漏掉 DEXUSEU 有效初次值，该批原始快照保留为失败证据，不进入训练；可全区间的 DEXUSEU 不再使用该分片。

## A/B 同日值与可得性差异

{markdown_table(pd.DataFrame(comparisons))}

同日值不同不被静默协调：Track A 可能含修订，Track B 只取初次非缺失存档。B 的可用日为存档日后严格下一 XNYS 交易日，超过 14 自然日的日频记录排除并保留原因。

## 特定质量检查

- Yahoo SPY/TLT 各 5,521 行，2005-01-03 至 2026-12-11。原始 Open、Close、分配与拆股用于标签和账本，不以 Adj Close 代替开盘成交价。
- TLT 原始 Yahoo 漏记发行人 2012-11-01 的 0.269553 美元/股分配；原始文件不变，衍生表按带 SHA-256 的 `tlt_distribution_corrections.csv` 补记，补记后无未解决分配差异。SPY 完整发行人历史分配文件未取得，核验状态 PARTIAL。
- 保留 2020 年 WTI 负值，采用 asinh(WTI/20) 差分，不删除危机或跨零样本。
- Känzig 固定 2025M12 文件，commit `3496b6e848ba760d4be25289fc68c1e989998790`；Daily 事件行不构造非事件零值对照，Monthly VAR shock 不与 daily surprise 混合。
- EIA 使用官方 WCESTUS1，Weekly U.S. Ending Stocks excluding SPR of Crude Oil，单位千桶；库存变化不是公告 surprise，不作因果解释。
- 字段定义见 `reports/data_dictionary.md`，工程偏离见 `reports/deviations.md`。
"""
    (ROOT / "reports" / "data_audit.md").write_text(text)


def generate_all_reports() -> None:
    required = ["run_metadata.json", "predictions/predictions.parquet", "predictions/model_selection.json", "backtest/daily_nav.parquet", "metrics/forecast_metrics.csv", "states/state_probabilities.parquet"]
    def complete_or_terminal(path: Path) -> bool:
        execution_path = path / "execution_status.json"
        terminal = execution_path.exists() and json.loads(execution_path.read_text()).get("status") == "NO_VALID_SAMPLES"
        return path.is_dir() and (all((path / name).exists() for name in required) or terminal and (path / "run_metadata.json").exists())

    candidates = sorted(path for path in (ROOT / "runs").iterdir() if complete_or_terminal(path))
    latest = {track_from_run(path.name): path for path in candidates}
    runs = sorted(latest.values(), key=lambda path: path.name)
    for path in runs:
        generate_run_report(path.name)
    generate_combined_report(runs)
    generate_data_audit_report()
    completed_tracks = {track_from_run(path.name) for path in runs}
    audited = all((path / "logs" / "independent_audit.json").exists() and json.loads((path / "logs" / "independent_audit.json").read_text()).get("status") == "PASS" for path in runs)
    status = "COMPLETE" if completed_tracks == {"proxy", "pit", "proxy_lag1", "proxy_lag10"} and audited else "PARTIAL" if runs else "BLOCKED"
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
- 10 交易日延迟至少对应 14 自然日，与既定 10 自然日最大观察年龄相交为空；该补充实验标为 NO_VALID_SAMPLES，不放宽规则。
- ALFRED 双方无早期存档标为 BOTH_MISSING；主 output_type=4 不含且独立查询显示超过 14 自然日的历史回填标为 BACKFILL_NOT_IN_OUTPUT4_EXCLUDED_OVER_14D。允许延迟内缺失或不一致仍失败。
- output_type=4 漏掉 DEXUSEU 2010-01-15 的有效7日初次存档。按说明书既定回退，核心序列统一使用同序列 output_type=1 全实时区间并取最早非缺失版本；原始4号输出及失败核验保留，不换数据源或样本。
- output_type=1 实时年份分片经独立原始页复核漏掉 DEXUSEU 2010-01-22 初次值，该批快照只作失败证据，不进入训练。可全实时查询的序列直接分页；仅对超过 2,000 vintage 硬限制的序列使用实时年份分片，并强制通过独立五点核验。
"""
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "deviations.md").write_text(text)
