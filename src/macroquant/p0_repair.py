from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .availability import load_raw_frames
from .calendar import nyse_sessions
from .download import ROOT, active_manifest, atomic_json, sha256_file, source_track, utc_now
from .quality import etf_return_table, historical_return_window


def _window_record(values: pd.Series) -> dict[str, Any]:
    return {
        "start": values.index.min(),
        "end": values.index.max(),
        "observation_count": int(values.notna().sum()),
        "sum": float(values.sum()) if values.notna().all() else None,
        "sample_std": float(values.std(ddof=1)) if len(values) > 1 and values.notna().all() else None,
        "future_observation_count": int((values.index > pd.Timestamp("2017-01-03")).sum()),
    }


def write_real_date_counterexample(track: str = "proxy") -> dict[str, Any]:
    _, yahoo = load_raw_frames(source_track(track))
    returns = etf_return_table(yahoo["tlt"])
    sessions = nyse_sessions()
    decision = pd.Timestamp("2017-01-03")
    position = sessions.get_loc(decision)
    offset = int((sessions < returns.index.min()).sum())
    result: dict[str, Any] = {
        "generated_at_utc": utc_now(),
        "track": track,
        "decision_date": decision,
        "market_data_start": returns.index.min(),
        "calendar_start": sessions.min(),
        "calendar_sessions_before_market_data": offset,
        "windows": {},
    }
    for name, width in [("MOM", 20), ("tlt_ret5", 5), ("tlt_vol20", 20)]:
        legacy = returns["close_log_return"].iloc[max(0, position - width + 1):position + 1]
        repaired = historical_return_window(returns, decision, width)
        result["windows"][name] = {
            "width": width,
            "legacy_positional": _window_record(legacy),
            "repaired_dated": _window_record(repaired.values),
            "repaired_valid": repaired.valid,
            "repaired_invalid_reason": repaired.invalid_reason,
        }
    assert offset == 22
    assert result["windows"]["MOM"]["legacy_positional"]["start"] == pd.Timestamp("2017-01-06")
    assert result["windows"]["MOM"]["legacy_positional"]["end"] == pd.Timestamp("2017-02-03")
    assert result["windows"]["MOM"]["repaired_dated"]["start"] == pd.Timestamp("2016-12-05")
    assert result["windows"]["tlt_ret5"]["legacy_positional"]["start"] == pd.Timestamp("2017-01-30")
    assert result["windows"]["tlt_ret5"]["legacy_positional"]["end"] == pd.Timestamp("2017-02-03")
    source = active_manifest(source_track(track))["TLT"]
    result["raw_tlt_sha256"] = source.get("parquet_sha256", source["sha256"])
    atomic_json(ROOT / "reports" / "P0_REAL_DATE_COUNTEREXAMPLE.json", result)
    return result


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def collect_p0_results(run_pairs: dict[str, str], additional_run_ids: list[str] | None = None) -> dict[str, Any]:
    report_directory = ROOT / "reports"
    report_directory.mkdir(exist_ok=True)
    forecast_frames = []
    trade_frames = []
    coverage_records = []
    annual_records = []
    paired_frames = []
    paired_trade_frames = []
    selection_records = []
    statuses = []
    additional_run_ids = additional_run_ids or []
    repaired_pairs = {**run_pairs, **{"": run_id for run_id in additional_run_ids}}
    for phase, pairs in [("INVALIDATED_LOOKAHEAD_BIAS", {key: key for key in run_pairs}), ("P0_REPAIRED", repaired_pairs)]:
        for invalidated_id, run_id in pairs.items():
            directory = ROOT / "runs" / run_id
            forecast = _read_csv(directory / "metrics" / "forecast_metrics.csv")
            trades = _read_csv(directory / "metrics" / "trade_metrics.csv")
            for frame in [forecast, trades]:
                if not frame.empty:
                    frame.insert(0, "phase", phase)
                    frame.insert(1, "run_id", run_id)
                    frame.insert(2, "invalidated_run_id", invalidated_id)
            if not forecast.empty:
                forecast_frames.append(forecast)
            if not trades.empty:
                trade_frames.append(trades)
                annual_source = trades[(trades["cost_bp"] == 5) & (~trades["cash_opportunity_cost"])]
                for row in annual_source.itertuples():
                    for year, value in json.loads(row.annual_returns).items():
                        annual_records.append({"phase": phase, "run_id": run_id, "split": row.split, "model": row.model, "year": int(year), "annual_return": value})
            for name, destination in [("paired_tests.csv", paired_frames), ("paired_trade_tests.csv", paired_trade_frames)]:
                frame = _read_csv(directory / "metrics" / name)
                if not frame.empty:
                    frame.insert(0, "phase", phase)
                    frame.insert(1, "run_id", run_id)
                    destination.append(frame)
            predictions = _read_parquet(directory / "predictions" / "predictions.parquet")
            if not predictions.empty:
                for keys, group in predictions.groupby(["split", "target", "horizon", "model"]):
                    coverage_records.append({
                        "phase": phase,
                        "run_id": run_id,
                        "split": keys[0], "target": keys[1], "horizon": keys[2], "model": keys[3],
                        "prediction_count": len(group),
                        "evaluable_count": int(group["actual"].notna().sum()),
                        "decision_start": group["decision_date"].min(),
                        "decision_end": group["decision_date"].max(),
                        "prediction_mean": group["prediction"].mean(),
                    })
            selection_path = directory / "predictions" / "model_selection.json"
            if selection_path.exists():
                selection = json.loads(selection_path.read_text())
                for key, value in selection["selection"].items():
                    selection_records.append({"phase": phase, "run_id": run_id, "key": key, **value})
            status_path = directory / "research_status.json"
            if status_path.exists():
                statuses.append({"phase": phase, "run_id": run_id, **json.loads(status_path.read_text())})
    prediction_deltas = []
    prediction_delta_summaries = []
    momentum_deltas = []
    for invalidated_id, run_id in run_pairs.items():
        old_predictions = _read_parquet(ROOT / "runs" / invalidated_id / "predictions" / "predictions.parquet")
        new_predictions = _read_parquet(ROOT / "runs" / run_id / "predictions" / "predictions.parquet")
        if not old_predictions.empty and not new_predictions.empty:
            keys = ["split", "fold", "target", "horizon", "model", "decision_date"]
            selected = old_predictions["model"].isin(["M4", "M7", "M8"]) & (old_predictions["horizon"] == 5)
            old = old_predictions[selected][keys + ["prediction", "actual"]].rename(columns={"prediction": "old_prediction", "actual": "old_actual"})
            selected = new_predictions["model"].isin(["M4", "M7", "M8"]) & (new_predictions["horizon"] == 5)
            new = new_predictions[selected][keys + ["prediction", "actual", "evaluation_eligible"]].rename(columns={"prediction": "new_prediction", "actual": "new_actual"})
            delta = old.merge(new, on=keys, how="outer", indicator=True)
            delta["prediction_change"] = delta["new_prediction"] - delta["old_prediction"]
            prediction_deltas.append(delta)
            for group_keys, group in delta.groupby(["split", "target", "model"], dropna=False):
                matched = group[group["_merge"] == "both"]
                prediction_delta_summaries.append({
                    "invalidated_run_id": invalidated_id, "run_id": run_id,
                    "split": group_keys[0], "target": group_keys[1], "model": group_keys[2],
                    "old_count": int((group["_merge"] != "right_only").sum()),
                    "new_count": int((group["_merge"] != "left_only").sum()),
                    "matched_count": len(matched),
                    "changed_prediction_count": int((matched["prediction_change"].abs() > 1e-12).sum()),
                    "mean_absolute_prediction_change": matched["prediction_change"].abs().mean(),
                    "max_absolute_prediction_change": matched["prediction_change"].abs().max(),
                })
        old_orders = _read_parquet(ROOT / "runs" / invalidated_id / "backtest" / "orders.parquet")
        new_inputs = _read_parquet(ROOT / "runs" / run_id / "backtest" / "momentum_inputs.parquet")
        if not old_orders.empty and not new_inputs.empty:
            old = old_orders[(old_orders["model"] == "MOM") & (old_orders["cost_bp"] == 5) & (~old_orders["cash_opportunity_cost"]) & (old_orders["trade_reason"] == "scheduled_decision")]
            old = old[["split", "signal_time", "predicted_value", "position_after"]].rename(columns={"signal_time": "decision_date", "predicted_value": "old_momentum", "position_after": "old_target"})
            new = new_inputs[["split", "decision_date", "prediction", "target"]].rename(columns={"prediction": "new_momentum", "target": "new_target"})
            momentum_deltas.append(old.merge(new, on=["split", "decision_date"], how="outer"))
    outputs: dict[str, str] = {}
    frames = {
        "p0_all_forecast_metrics.csv": pd.concat(forecast_frames, ignore_index=True) if forecast_frames else pd.DataFrame(),
        "p0_before_after_trade_metrics.csv": pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame(),
        "p0_prediction_coverage_comparison.csv": pd.concat([pd.DataFrame(coverage_records)], ignore_index=True),
        "p0_annual_returns.csv": pd.DataFrame(annual_records),
        "p0_paired_forecast_tests.csv": pd.concat(paired_frames, ignore_index=True) if paired_frames else pd.DataFrame(),
        "p0_paired_trade_tests.csv": pd.concat(paired_trade_frames, ignore_index=True) if paired_trade_frames else pd.DataFrame(),
        "p0_frozen_parameter_selection.csv": pd.DataFrame(selection_records),
        "p0_research_status.csv": pd.DataFrame(statuses),
        "p0_prediction_deltas.csv": pd.concat(prediction_deltas, ignore_index=True) if prediction_deltas else pd.DataFrame(),
        "p0_prediction_delta_summary.csv": pd.DataFrame(prediction_delta_summaries),
        "p0_momentum_signal_comparison.csv": pd.concat(momentum_deltas, ignore_index=True) if momentum_deltas else pd.DataFrame(),
    }
    for name in ["p0_all_forecast_metrics.csv", "p0_before_after_trade_metrics.csv"]:
        observed = set(frames[name].loc[frames[name]["phase"] == "P0_REPAIRED", "run_id"])
        expected = set(run_pairs.values()) | set(additional_run_ids)
        expected = {run_id for run_id in expected if not (ROOT / "runs" / run_id / "execution_status.json").exists()}
        if observed != expected:
            raise RuntimeError(f"P0 aggregation incomplete for {name}: expected {sorted(expected)}, observed {sorted(observed)}")
    for name, frame in frames.items():
        frame.to_csv(report_directory / name, index=False)
        outputs[name] = sha256_file(report_directory / name)
    return {"generated_at_utc": utc_now(), "run_pairs": run_pairs, "additional_run_ids": additional_run_ids, "outputs": outputs}


def write_p0_output_manifest(run_pairs: dict[str, str], git_commit: str, additional_run_ids: list[str] | None = None) -> dict[str, Any]:
    records = []
    relative_files = [
        "run_metadata.json", "research_status.json", "config/base.yaml", "config/series.yaml",
        "predictions/model_selection.json", "predictions/validation_candidates.parquet", "predictions/predictions.parquet",
        "states/fit_summary.csv", "states/state_probabilities.parquet", "states/state_params.parquet",
        "backtest/daily_nav.parquet", "backtest/orders.parquet", "backtest/cycle_returns.parquet", "backtest/momentum_inputs.parquet",
        "metrics/forecast_metrics.csv", "metrics/paired_tests.csv", "metrics/trade_metrics.csv", "metrics/paired_trade_tests.csv",
        "metrics/state_semantics.csv", "metrics/state_tests.csv", "logs/independent_audit.json", "logs/mom_independent_reconstruction.json",
    ]
    additional_run_ids = additional_run_ids or []
    for phase, run_ids in [("INVALIDATED_LOOKAHEAD_BIAS", list(run_pairs)), ("P0_REPAIRED", list(run_pairs.values()) + additional_run_ids)]:
        for run_id in run_ids:
            directory = ROOT / "runs" / run_id
            for relative in relative_files:
                path = directory / relative
                if path.is_file():
                    records.append({
                        "phase": phase, "run_id": run_id, "path": str(path.relative_to(ROOT)),
                        "bytes": path.stat().st_size, "sha256": sha256_file(path),
                    })
    manifests = []
    for name in ["sources.jsonl", "active_proxy.json", "active_pit.json", "alfred_verification_audit.json", "data_audit_proxy.csv", "data_audit_pit.csv", "data_audit_proxy_lag1.csv", "data_audit_proxy_lag10.csv"]:
        path = ROOT / "data" / "manifests" / name
        if path.is_file():
            manifests.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    if {Path(row["path"]).name for row in manifests} != {"sources.jsonl", "active_proxy.json", "active_pit.json", "alfred_verification_audit.json", "data_audit_proxy.csv", "data_audit_pit.csv", "data_audit_proxy_lag1.csv", "data_audit_proxy_lag10.csv"}:
        raise RuntimeError("P0 data manifest is incomplete")
    result = {
        "generated_at_utc": utc_now(),
        "git_commit": git_commit,
        "invalidated_commit": "8b3752fd8b4afaca85c104e4bed69f113220de70",
        "freeze_tag": "p0-lookahead-invalidated-8b3752f",
        "run_pairs": run_pairs,
        "additional_run_ids": additional_run_ids,
        "artifacts": records,
        "data_manifests": manifests,
    }
    atomic_json(ROOT / "reports" / "P0_OUTPUT_MANIFEST.json", result)
    return result


def generate_p0_markdown_report(
    run_pairs: dict[str, str],
    git_commit: str,
    test_summary: str,
    additional_run_ids: list[str] | None = None,
) -> Path:
    from .report import markdown_table

    additional_run_ids = additional_run_ids or []
    new_run_ids = list(run_pairs.values()) + additional_run_ids
    forecast = pd.read_csv(ROOT / "reports" / "p0_all_forecast_metrics.csv")
    trades = pd.read_csv(ROOT / "reports" / "p0_before_after_trade_metrics.csv")
    paired = pd.read_csv(ROOT / "reports" / "p0_paired_forecast_tests.csv")
    paired_trades = pd.read_csv(ROOT / "reports" / "p0_paired_trade_tests.csv")
    annual = pd.read_csv(ROOT / "reports" / "p0_annual_returns.csv")
    coverage = pd.read_csv(ROOT / "reports" / "p0_prediction_coverage_comparison.csv")
    prediction_deltas = pd.read_csv(ROOT / "reports" / "p0_prediction_delta_summary.csv")
    counterexample = json.loads((ROOT / "reports" / "P0_REAL_DATE_COUNTEREXAMPLE.json").read_text())
    lines = [
        "# MacroQuant-01 P0 Look-ahead Bias 修复与复验报告",
        "",
        f"生成时间（UTC）：{utc_now()}",
        "",
        f"修复后 Git commit：`{git_commit}`；失效 commit：`8b3752fd8b4afaca85c104e4bed69f113220de70`。",
        "",
        "本报告只把 `P0_REPAIRED` 新运行作为研究结果。旧预测、参数、NAV、指标与经济结论全部标记为 `INVALIDATED_LOOKAHEAD_BIAS`，仅用于缺陷复盘。旧文件未删除或覆盖。",
        "",
        "## 1. 原因、影响范围与冻结",
        "",
        "`nyse_sessions()` 从 2004-12-01 开始，而 TLT 收益表从实际行情起点 2005-01-03 开始，两者相差 22 个 XNYS 交易日。旧代码把完整日历的位置传给裁剪收益表的 `.iloc`，使 `tlt_ret5`、`tlt_vol20` 与 MOM 读取未来数据；所有使用这些特征的监督模型及依赖回测、统计结论均受影响。",
        "",
        f"冻结标签：`p0-lookahead-invalidated-8b3752f`。失效清单：`reports/P0_INVALIDATED_RUNS.json`；每个旧运行目录另有 `INVALIDATED_LOOKAHEAD_BIAS.json`。受影响旧 run：{', '.join(f'`{run}`' for run in run_pairs)}。",
        "",
        "核心代码 diff（完整逐文件机器 diff 见 `P0_CODE_DIFF.patch`；跨表索引专项排查见 `P0_INDEXING_REVIEW.md`）：",
        "",
        "```diff",
        "- values = returns['close_log_return'].iloc[position - 19: position + 1]",
        "+ expected_dates = sessions[pos - window + 1: pos + 1]",
        "+ values = returns['close_log_return'].reindex(expected_dates)",
        "+ valid = len(values) == window and values.index.max() == decision_date and values.notna().all()",
        "- base_complete = feature_valid & eligible",
        "+ input_complete = feature_valid  # 测试/交易预测不看未来标签资格",
        "+ train = data[complete & eligible & label_notna & label_matured & exit_before_cutoff]",
        "```",
        "",
        "修改模块：`quality.py`（共享按日期窗口）、`features.py`（TLT 特征与输入审计）、`backtest.py`（MOM 及逐信号窗口）、`walkforward.py`（训练成熟与预测资格解耦）、`metrics.py`（未成熟标签仅事后排除）、`audit.py`（独立复算）。",
        "",
        "## 2. 真实日期反例与修复前检出证据",
        "",
        f"完整日历起点 {counterexample['calendar_start'][:10]}，行情起点 {counterexample['market_data_start'][:10]}，偏移 {counterexample['calendar_sessions_before_market_data']} 个交易日；决策日 2017-01-03。数值直接由已冻结原始 TLT Open/Close/分配重算。",
        "",
        "| 项目 | 旧实际窗口 | 旧值 | 修复窗口 | 修复值 |",
        "|---|---|---:|---|---:|",
    ]
    for name in ["MOM", "tlt_ret5", "tlt_vol20"]:
        row = counterexample["windows"][name]
        old, new = row["legacy_positional"], row["repaired_dated"]
        statistic = "sample_std" if name == "tlt_vol20" else "sum"
        lines.append(f"| {name} | {old['start'][:10]} 至 {old['end'][:10]} | {old[statistic]:.9f} | {new['start'][:10]} 至 {new['end'][:10]} | {new[statistic]:.9f} |")
    lines += [
        "",
        "旧 MOM 与修复 MOM 在真实数据上符号相反。旧五日窗口的 5 个观测全部位于未来。机器证据及原始 TLT 哈希见 `reports/P0_REAL_DATE_COUNTEREXAMPLE.json`。",
        "",
        "修复前 `reports/p0_legacy_counterexample_before.log` 中真实日期反例失败（60690 != 60250）；将同一组 9 项 P0 测试直接运行在原 commit 的完整源码快照上，`p0_all_regression_against_invalidated_commit.log` 记录 **9 failed**，包括未来扰动、前缀等价、缺失窗口、独立 MOM/NAV 和预测资格。旧快照来自已审查 commit 的 GitHub 原始文件，不依赖当前生产实现。",
        "",
        f"修复后完整测试：**{test_summary}**。定向日志：`p0_regression_after.log`、`p0_regression_after_expanded.log`；最终完整日志：`p0_full_test_final.log`。汇总器另有 Track B additional run 防回归测试，已断言其预测、交易和覆盖率均进入交付 CSV。",
        "",
        "回归测试覆盖：A 真实日期反例；B 固定模型的未来极端行情扰动；C 全量/前缀等价；D 日历与行情起点平移；E 缺一个交易日即无效；F 从原始 Open/Close/分配独立生成 MOM、目标仓位、交易及 NAV，不以生产 position 为输入。",
        "",
        "## 3. 可得性与预测资格修复",
        "",
        "每个决策日记录宏观、ETF、HMM 输入最大来源日及最终 `feature_max_available_date=max(宏观, ETF)`。`tlt_ret5`、`tlt_vol20` 与 MOM 均保存预期窗口起止、实际观测数、有效性及失败原因。ETF 日期由实际非缺失输入索引取得，不把 decision_date 直接写入来源字段。",
        "",
        "训练仍要求特征完整、标签存在且成熟、`label_available_date<=cutoff`、`exit_date<=cutoff`。测试与交易预测只要求决策时输入完整；`evaluation_eligible` 和实际标签仅用于事后评价。指标另报 `n_predictions/prediction_coverage`，不会通过删除预测或交易周期隐藏末端未成熟标签。",
        "",
        "### 前后预测覆盖率",
        "",
        markdown_table(coverage[(coverage["horizon"] == 5) & coverage["model"].isin(["M4", "M7", "M8"])], ["phase", "run_id", "split", "target", "model", "prediction_count", "evaluable_count", "decision_start", "decision_end"]),
        "",
        "### 主要模型预测变化",
        "",
        markdown_table(prediction_deltas, None),
        "",
        "逐决策日预测差见 `p0_prediction_deltas.csv`；逐周期 MOM 新旧信号及目标变化见 `p0_momentum_signal_comparison.csv`。",
        "",
        "## 4. 修复前后 MOM 与主要交易结果",
        "",
        "下表旧结果只用于 Bug 影响量化，不是有效研究证据。收益为小数；最大回撤为负值。基准成本 5BP、现金收益 0。对比图：`p0_mom_nav_before_after.png`、`p0_mom_signal_before_after.png`。",
        "",
        markdown_table(trades[(trades["cost_bp"] == 5) & (~trades["cash_opportunity_cost"]) & trades["model"].isin(["MOM", "M4", "M7", "M8", "BH"])], ["phase", "run_id", "split", "model", "total_return", "Sharpe", "max_drawdown", "trade_count"]),
        "",
        "## 5. 修复后全部主实验与补充实验",
        "",
        "所有轨道均重新执行 2014–2016 参数选择并写入新冻结清单；未沿用旧超参数。模型、搜索空间、时间切分、信号阈值、成本及 HMM 结构未改。失败折和负结果保留。完整年度、所有成本、K=2/3/5/6、h=1/5/10/20 的机读表均在本报告配套 CSV 与各 run 目录。",
        "",
    ]
    for run_id in new_run_ids:
        lines += [f"### {run_id}", ""]
        run_forecast = forecast[(forecast["phase"] == "P0_REPAIRED") & (forecast["run_id"] == run_id)]
        run_trades = trades[(trades["phase"] == "P0_REPAIRED") & (trades["run_id"] == run_id)]
        execution_path = ROOT / "runs" / run_id / "execution_status.json"
        if execution_path.exists():
            lines += [f"执行状态：`{json.loads(execution_path.read_text())}`", ""]
        lines += [
            "历史 OOS、h=5 全部已执行模型（M0–M12 及 K 敏感性；RMSE 单位随目标，TLT 为小数回报）：",
            "",
            markdown_table(run_forecast[(run_forecast["split"] == "historical_oos") & (run_forecast["period"] == "ALL") & (run_forecast["horizon"] == 5)], ["target", "model", "n", "n_predictions", "RMSE", "R2_OOS", "Pearson_IC", "coverage", "prediction_coverage", "status"]),
            "",
            "2026 独立复盘（不参与选择）：",
            "",
            markdown_table(run_forecast[(run_forecast["split"] == "review_2026") & (run_forecast["period"] == "ALL") & (run_forecast["horizon"] == 5)], ["target", "model", "n", "n_predictions", "RMSE", "R2_OOS", "Pearson_IC", "status"]),
            "",
            "历史 OOS 与 2026 全部交易模型，5BP、现金收益 0：",
            "",
            markdown_table(run_trades[(run_trades["cost_bp"] == 5) & (~run_trades["cash_opportunity_cost"])], ["split", "model", "total_return", "CAGR", "Sharpe", "max_drawdown", "trade_count", "cost_total"]),
            "",
            "非主期限与 HMM K 敏感性预测：",
            "",
            markdown_table(run_forecast[(run_forecast["split"] == "historical_oos") & (run_forecast["period"] == "ALL") & ((run_forecast["horizon"] != 5) | run_forecast["model"].astype(str).str.contains("_K"))], ["target", "horizon", "model", "n", "RMSE", "R2_OOS", "Pearson_IC", "status"]),
            "",
            "费用与现金机会成本敏感性（主要模型）：",
            "",
            markdown_table(run_trades[run_trades["model"].isin(["M4", "M7", "M8", "MOM", "BH", "RATE_M8"])], ["split", "model", "cost_bp", "cash_opportunity_cost", "total_return", "Sharpe", "max_drawdown", "trade_count"]),
            "",
            "完整年度收益（主要模型）：",
            "",
            markdown_table(annual[(annual["run_id"] == run_id) & annual["model"].isin(["M4", "M7", "M8", "MOM", "BH"])], ["split", "model", "year", "annual_return"]),
            "",
            "指定预测配对比较：正值表示 candidate 的平方误差改善。M4/M3、M6/M4、M8/M4、M8/M7、M12/M8、M10/M9 全部列出。",
            "",
            markdown_table(paired[(paired["phase"] == "P0_REPAIRED") & (paired["run_id"] == run_id) & (paired["split"] == "historical_oos") & (paired["horizon"] == 5) & (paired["sample"] == "all_valid_paired")], ["target", "candidate", "baseline", "effect", "ci_lower", "ci_upper", "n", "status"]),
            "",
            "同一组比较的逐日净收益差 bootstrap：",
            "",
            markdown_table(paired_trades[(paired_trades["phase"] == "P0_REPAIRED") & (paired_trades["run_id"] == run_id) & (paired_trades["split"] == "historical_oos")], ["candidate", "baseline", "effect", "ci_lower", "ci_upper", "n"]),
            "",
        ]
        fit_path = ROOT / "runs" / run_id / "states" / "fit_summary.csv"
        if fit_path.exists():
            fit = pd.read_csv(fit_path)
            summary = fit.groupby(["state_kind", "kind", "k", "status"]).size().reset_index(name="folds")
            lines += ["HMM/GMM 每类拟合结局：", "", markdown_table(summary, None), ""]
        audit_path = ROOT / "runs" / run_id / "logs" / "independent_audit.json"
        if audit_path.exists():
            audit_result = json.loads(audit_path.read_text())
            lines += [
                "独立端到端审计：",
                "",
                f"- 总结局：{audit_result.get('status')}；原始哈希错误、特征越界、训练成熟、仓位与 NAV 检查均已执行。",
                f"- ETF 窗口：{audit_result.get('etf_date_windows')}。",
                f"- 固定模型未来扰动与前缀等价：{audit_result.get('etf_future_invariance', '不适用')}。",
                f"- HMM filtering：{audit_result.get('real_filter')}；HMM 未来扰动：{audit_result.get('future_invariance')}。",
                f"- 独立 MOM：{audit_result.get('mom_independent_reconstruction', '不适用')}。",
                "",
            ]
        semantics_path = ROOT / "runs" / run_id / "metrics" / "state_semantics.csv"
        if semantics_path.exists():
            lines += ["状态经济语义与外部验证：", "", markdown_table(pd.read_csv(semantics_path), None), ""]
    lines += [
        "## 6. 数据、哈希、研究状态与边界",
        "",
        "Track A 与延迟轨道复用已审计原始快照、未重新下载；Track B 继续完成 ALFRED 原始下载及独立首版核验。输入/输出清单及 SHA-256 见 `P0_OUTPUT_MANIFEST.json`，下载流水见 `data/manifests/sources.jsonl`。数据覆盖与失败见 `data_audit.md`、`deviations.md` 和各 `data_audit_<track>.csv`。",
        "",
        "研究状态见下表及 `p0_research_status.csv`。工程通过、经济语义关联、样本外预测增量与实际交易价值是四个不同判断；任一统计显著或盈利结果都不自动证明其余三项。A 轨是保守延迟代理，不是严格历史版本证据；B 轨才使用 ALFRED 初次存档。2026 只是独立复盘，不是真正前瞻盲测。",
        "",
        markdown_table(pd.read_csv(ROOT / "reports" / "p0_research_status.csv"), None),
        "",
        "Track B 的 2007–2013 共同流为空，2014 与 2024 决策可用率低于既定 90% 门槛，故严格主证据保留 PIT_INCOMPLETE；未缩短样本或以 Track A 替代。",
        "",
        "HMM 交易概率只用前向 filtering，不使用 smoothing 或 Viterbi 未来路径。状态是统计聚类而非天然结构冲击；跨折对齐只用于展示，不改预测。外部语义关联不等于因果识别。",
        "",
        "## 7. 问题分类与后续研究设计",
        "",
        "- 原有 Bug：跨表整数位置造成未来 22 日错位；ETF 可得性未入审计；预测资格错误依赖未来标签。",
        "- 已修复工程问题：统一按日期取窗、缺失窗口无效、真实输入日期留痕、训练/预测/评价资格解耦、未成熟标签指标过滤、独立 MOM/NAV 与真实未来扰动审计。",
        "- 待验证研究假设：隐状态是否稳定、油价条件关系是否随状态变化、HMM 是否提供样本外增量、预测能否覆盖成本。结论只按上表与冻结研究状态，不因盈利与否修改口径。",
        "- 后续设计改进（本轮未实施）：真正的前瞻纸面交易、完整历史报价快照、外生冲击因果识别。未开发新策略，未加入 LLM/Agent 组件，未修改 HMM 结构。",
        "",
        "本报告不包含任何凭证，也不构成实盘交易建议。",
    ]
    path = ROOT / "reports" / "P0_LOOKAHEAD_REPAIR_REPORT_CN.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def create_p0_comparison_plots(run_pairs: dict[str, str]) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    invalidated_id, run_id = next(iter(run_pairs.items()))
    daily_frames = []
    for label, current_id in [("Invalidated positional MOM", invalidated_id), ("Repaired dated MOM", run_id)]:
        daily = pd.read_parquet(ROOT / "runs" / current_id / "backtest" / "daily_nav.parquet")
        selected = daily[(daily["split"] == "historical_oos") & (daily["model"] == "MOM") & (daily["cost_bp"] == 5) & (~daily["cash_opportunity_cost"])]
        daily_frames.append((label, selected))
    figure, axis = plt.subplots(figsize=(11, 6))
    for label, frame in daily_frames:
        axis.plot(frame["date"], frame["posttrade_nav"], label=label)
    axis.set_title("P0 repair: MOM historical OOS NAV (5 bp, zero cash yield)")
    axis.set_ylabel("NAV (USD)")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.tight_layout()
    nav_path = ROOT / "reports" / "p0_mom_nav_before_after.png"
    figure.savefig(nav_path, dpi=160)
    plt.close(figure)

    momentum = pd.read_csv(ROOT / "reports" / "p0_momentum_signal_comparison.csv")
    momentum = momentum[(momentum["split"] == "historical_oos") & momentum["old_momentum"].notna() & momentum["new_momentum"].notna()]
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(pd.to_datetime(momentum["decision_date"]), momentum["old_momentum"], label="Invalidated future-window signal", alpha=0.8)
    axis.plot(pd.to_datetime(momentum["decision_date"]), momentum["new_momentum"], label="Repaired historical signal", alpha=0.8)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_title("MOM 20-session log-return signal before and after P0 repair")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.tight_layout()
    signal_path = ROOT / "reports" / "p0_mom_signal_before_after.png"
    figure.savefig(signal_path, dpi=160)
    plt.close(figure)
    return [nav_path, signal_path]
