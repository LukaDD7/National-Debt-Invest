from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import cycles_for_split, simulate_strategy
from .calendar import nyse_sessions
from .download import ROOT, active_manifest, atomic_json, load_config, sha256_bytes, sha256_file, source_track, track_from_run
from .models import common_required_columns
from .pipeline import load_prepared
from .states import attach_probabilities, diagonal_variances, filter_stream, fit_state_bundle, forward_step
from .walkforward import process_prediction_task


def successful_main_hmm_fold(run_id: str) -> int | None:
    fit = pd.read_csv(ROOT / "runs" / run_id / "states" / "fit_summary.csv")
    successful = sorted(int(fold) for fold in fit.loc[(fit["state_kind"] == "hmm") & (fit["status"] == "success"), "fold"].unique())
    if not successful:
        return None
    return 2017 if 2017 in successful else successful[0]


def verify_real_filter(run_id: str, fold: int = 2017) -> dict[str, float | int]:
    import joblib
    track = track_from_run(run_id)
    _, stream, _, _ = load_prepared(track)
    bundle = joblib.load(ROOT / "runs" / run_id / "models" / f"fold_{fold}_hmm_hmm_k4.joblib")
    visible = stream[(stream["observation_date"] <= pd.Timestamp(f"{fold}-12-31")) & (stream["first_emitted_on"] <= pd.Timestamp(f"{fold}-12-31"))]
    probabilities = filter_stream(visible, bundle.model, bundle.scaler, bundle.columns)
    rng = np.random.default_rng(42)
    max_error = 0.0
    tested = 0
    for sequence_id, group in visible.groupby("sequence_id"):
        group = group[group[bundle.columns].notna().all(axis=1)]
        if len(group) < 2:
            continue
        prefixes = rng.choice(np.arange(1, len(group) + 1), size=min(20, len(group)), replace=False)
        scaled = bundle.scaler.transform(group[bundle.columns])
        production = probabilities[probabilities["sequence_id"] == sequence_id].dropna(subset=["p_s0"]).reset_index(drop=True)
        for prefix in prefixes:
            expected = bundle.model.predict_proba(scaled[:prefix])[-1]
            actual = production.iloc[int(prefix) - 1][[f"p_s{k}" for k in range(bundle.n_components)]].to_numpy(dtype=float)
            max_error = max(max_error, float(np.max(np.abs(expected - actual))))
            tested += 1
    total_norm = 0.0
    score = 0.0
    for _, group in visible.groupby("sequence_id"):
        group = group[group[bundle.columns].notna().all(axis=1)]
        if not len(group):
            continue
        X = bundle.scaler.transform(group[bundle.columns])
        previous = None
        for row in X:
            previous, norm = forward_step(row, bundle.model.means_, diagonal_variances(bundle.model), bundle.model.startprob_, bundle.model.transmat_, previous)
            total_norm += norm
        score += bundle.model.score(X)
    likelihood_error = abs(total_norm - score)
    tolerance = 1e-5 * max(1, abs(score))
    if max_error > 1e-7 or likelihood_error > tolerance:
        raise AssertionError(f"Real filter mismatch: prefix={max_error}, likelihood={likelihood_error}")
    return {"fold": fold, "prefixes_tested": tested, "max_prefix_error": max_error, "likelihood_error": likelihood_error, "likelihood_tolerance": tolerance}


def verify_future_invariance(run_id: str, fold: int = 2017) -> dict[str, float]:
    import joblib
    track = track_from_run(run_id)
    _, stream, _, _ = load_prepared(track)
    bundle = joblib.load(ROOT / "runs" / run_id / "models" / f"fold_{fold}_hmm_hmm_k4.joblib")
    visible = stream[(stream["observation_date"] <= pd.Timestamp(f"{fold}-12-31")) & (stream["first_emitted_on"] <= pd.Timestamp(f"{fold}-12-31"))].copy()
    cutoff = pd.Timestamp(f"{fold}-07-01")
    changed = visible.copy()
    mask = changed["observation_date"] >= cutoff
    changed.loc[mask, bundle.columns] = 100000.0
    left = filter_stream(visible, bundle.model, bundle.scaler, bundle.columns)
    right = filter_stream(changed, bundle.model, bundle.scaler, bundle.columns)
    columns = [f"p_s{k}" for k in range(bundle.n_components)]
    left_past = left[left["observation_date"] < cutoff]
    right_past = right[right["observation_date"] < cutoff]
    error = float(np.nanmax(np.abs(left_past[columns].to_numpy() - right_past[columns].to_numpy())))
    if error > 1e-10:
        raise AssertionError(f"Future perturbation changed past probabilities: {error}")
    return {"max_past_probability_change": error}


def reproduce_small_fold(run_id: str, fold: int = 2017, model_id: str = "M8") -> dict[str, float | int | str]:
    if model_id not in {"M4", "M8"}:
        raise ValueError("Reproduction supports the frozen BASIC M4 or main HMM M8 model")
    track = track_from_run(run_id)
    from .walkforward import fold_cutoff
    _, stream, features, labels = load_prepared(track)
    frozen = json.loads((ROOT / "runs" / run_id / "predictions" / "model_selection.json").read_text())["selection"]
    predictions = []
    cutoff = fold_cutoff(fold)
    for _ in range(2):
        fold_features = features
        if model_id == "M8":
            bundle = fit_state_bundle(stream, load_config("series")["emission_columns"], pd.Timestamp("2007-01-01"), cutoff, "hmm", 4)
            probabilities = bundle.probabilities(stream[(stream["observation_date"] <= pd.Timestamp(f"{fold}-12-31")) & (stream["first_emitted_on"] <= pd.Timestamp(f"{fold}-12-31"))])
            fold_features = attach_probabilities(features, probabilities, "hmm_")
        directories = {"models": ROOT / "runs" / run_id / "logs" / "reproduction_models"}
        directories["models"].mkdir(parents=True, exist_ok=True)
        frames, diagnostics = process_prediction_task(fold_features, labels, fold, "historical_oos", "tlt", 5, [model_id], frozen, directories)
        if not frames:
            raise RuntimeError(f"Reproduction fold failed: {diagnostics}")
        predictions.append(frames[0].sort_values("decision_date").reset_index(drop=True))
    prediction_error = float(np.max(np.abs(predictions[0]["prediction"] - predictions[1]["prediction"])))
    if prediction_error > 1e-8:
        raise AssertionError(f"Non-reproducible predictions: {prediction_error}")
    from .availability import load_raw_frames
    from .quality import etf_return_table
    _, yahoo = load_raw_frames(source_track(track))
    cycles = cycles_for_split("historical_oos", yahoo["tlt"])
    cycles = cycles[cycles["exit_date"].dt.year == fold]
    signals = predictions[0].set_index("decision_date")["prediction"]
    targets = {date: {"prediction": value, "target": int(value > load_config()["signal_threshold"])} for date, value in signals.items()}
    returns = etf_return_table(yahoo["tlt"])
    navs = [simulate_strategy(cycles, targets, returns, 0.0005, f"{model_id}_REPRO", "historical_oos")[0]["posttrade_nav"].to_numpy() for _ in range(2)]
    nav_error = float(np.max(np.abs(navs[0] - navs[1])))
    if nav_error > 1e-8:
        raise AssertionError(f"Non-reproducible NAV: {nav_error}")
    return {"fold": fold, "model": model_id, "n_predictions": len(predictions[0]), "max_prediction_difference": prediction_error, "max_nav_difference": nav_error}


def verify_etf_date_windows(run_id: str) -> dict[str, int | str]:
    from .quality import etf_return_table, historical_return_window
    track = track_from_run(run_id)
    _, _, features, _ = load_prepared(track)
    from .availability import load_raw_frames
    _, yahoo = load_raw_frames(source_track(track))
    returns = etf_return_table(yahoo["tlt"])
    mismatches = 0
    availability_errors = 0
    component_errors = 0
    for row in features.itertuples():
        for name, width in [("tlt_ret5", 5), ("tlt_vol20", 20)]:
            window = historical_return_window(returns, row.decision_date, width)
            observed = getattr(row, f"{name}_observation_count")
            valid = getattr(row, f"{name}_window_valid")
            if (
                getattr(row, f"{name}_window_start") != window.start_date
                or getattr(row, f"{name}_window_end") != window.end_date
                or observed != window.observation_count
                or bool(valid) != window.valid
                or (window.valid and not np.isclose(getattr(row, name), window.values.sum() if width == 5 else window.values.std(ddof=1), rtol=0, atol=1e-14))
            ):
                mismatches += 1
        dates = [row.macro_input_max_available_date, row.etf_input_max_source_date, row.hmm_input_max_available_date, row.feature_max_available_date]
        availability_errors += int(any(pd.notna(date) and date > row.decision_date for date in dates))
        components = [date for date in dates[:2] if pd.notna(date)]
        expected_max = max(components) if components else pd.NaT
        if (pd.isna(expected_max) != pd.isna(row.feature_max_available_date)) or (pd.notna(expected_max) and expected_max != row.feature_max_available_date):
            component_errors += 1
    result = {
        "run_id": run_id,
        "feature_rows": len(features),
        "window_mismatches": mismatches,
        "availability_date_errors": availability_errors,
        "component_max_errors": component_errors,
    }
    if mismatches or availability_errors or component_errors:
        raise AssertionError(f"ETF dated-window audit failed: {result}")
    return result


def verify_etf_future_invariance(run_id: str, decision: pd.Timestamp = pd.Timestamp("2017-01-03")) -> dict[str, float | int | str]:
    import joblib
    from .backtest import momentum_signal
    from .features import build_decision_features
    from .quality import etf_return_table
    track = track_from_run(run_id)
    _, stream, features, _ = load_prepared(track)
    from .availability import load_raw_frames
    _, yahoo = load_raw_frames(source_track(track))
    changed = yahoo["tlt"].copy()
    changed.loc[changed.index > decision, ["Open", "High", "Low", "Close", "Adj Close"]] = 1e12
    original_features = build_decision_features(stream, yahoo["tlt"])
    changed_features = build_decision_features(stream, changed)
    past = original_features["decision_date"] <= decision
    columns = ["tlt_ret5", "tlt_vol20"] + list(common_required_columns(["M4"]))
    pd.testing.assert_frame_equal(original_features.loc[past, columns].reset_index(drop=True), changed_features.loc[past, columns].reset_index(drop=True), check_exact=True)
    artifact = ROOT / "runs" / run_id / "models" / f"fold_{decision.year}_tlt_h5_M4.joblib"
    model = joblib.load(artifact)
    required = common_required_columns(["M4"])
    valid = past & original_features["feature_valid"] & original_features[required].notna().all(axis=1)
    prediction_error = float(np.max(np.abs(model.predict(original_features.loc[valid]) - model.predict(changed_features.loc[valid])))) if valid.any() else 0.0
    original_returns = etf_return_table(yahoo["tlt"])
    changed_returns = etf_return_table(changed)
    momentum_dates = original_features.loc[past, "decision_date"]
    momentum_error = max(float(abs(momentum_signal(original_returns, date) - momentum_signal(changed_returns, date))) for date in momentum_dates)
    prefix_features = build_decision_features(stream, yahoo["tlt"].loc[:decision])
    current = original_features["decision_date"] == decision
    prefix_current = prefix_features["decision_date"] == decision
    pd.testing.assert_frame_equal(original_features.loc[current, columns].reset_index(drop=True), prefix_features.loc[prefix_current, columns].reset_index(drop=True), check_exact=True)
    if prediction_error > 1e-12 or momentum_error > 1e-12:
        raise AssertionError(f"ETF future mutation changed past outputs: {prediction_error}, {momentum_error}")
    return {
        "run_id": run_id,
        "decision_date": str(decision.date()),
        "past_feature_rows": int(past.sum()),
        "fixed_model_predictions": int(valid.sum()),
        "momentum_dates": len(momentum_dates),
        "max_fixed_model_prediction_change": prediction_error,
        "max_momentum_change": momentum_error,
        "prefix_equivalence": "PASS",
    }


def verify_momentum_independently(run_id: str) -> dict[str, object]:
    from .availability import load_raw_frames
    track = track_from_run(run_id)
    _, yahoo = load_raw_frames(source_track(track))
    raw = yahoo["tlt"]
    distribution = raw["Dividends"].fillna(0) + raw.get("Capital Gains", 0)
    close_log_returns = np.log((raw["Close"] + distribution) / raw["Close"].shift(1))
    open_gross_returns = (raw["Open"] + distribution) / raw["Open"].shift(1)
    sessions = nyse_sessions()
    inputs = pd.read_parquet(ROOT / "runs" / run_id / "backtest" / "momentum_inputs.parquet")
    daily = pd.read_parquet(ROOT / "runs" / run_id / "backtest" / "daily_nav.parquet")
    orders = pd.read_parquet(ROOT / "runs" / run_id / "backtest" / "orders.parquet")
    results = []
    for split, split_inputs in inputs.groupby("split"):
        independent_targets: dict[pd.Timestamp, int] = {}
        max_signal_error = 0.0
        audit_mismatches = 0
        for row in split_inputs.itertuples():
            position = sessions.get_loc(row.decision_date)
            expected = sessions[position - 19:position + 1]
            window = close_log_returns.reindex(expected)
            valid = len(window) == 20 and window.notna().all() and window.index.max() == row.decision_date
            signal = float(window.sum()) if valid else 0.0
            independent_targets[row.decision_date] = int(signal > 0)
            max_signal_error = max(max_signal_error, abs(signal - float(row.prediction)))
            audit_mismatches += int(
                row.mom_window_start != expected[0]
                or row.mom_window_end != expected[-1]
                or row.mom_observation_count != int(window.notna().sum())
                or bool(row.mom_window_valid) != valid
            )
        selected = daily[(daily["split"] == split) & (daily["model"] == "MOM") & (daily["cost_bp"] == 5) & (~daily["cash_opportunity_cost"])].sort_values("date")
        entry_targets = {row.entry_date: independent_targets[row.decision_date] for row in split_inputs.itertuples()}
        final_exit = split_inputs["exit_date"].max()
        nav = load_config()["initial_capital"]
        position = 0
        independent_nav = []
        independent_trade_count = 0
        for date in selected["date"]:
            if position:
                gross = open_gross_returns.reindex([date]).iloc[0]
                if not np.isfinite(gross):
                    raise ValueError(f"Independent MOM missing raw open return on {date}")
                nav *= float(gross)
            target = entry_targets.get(date, position)
            if date == final_exit:
                target = 0
            if target != position:
                nav = nav / 1.0005 if target else nav * 0.9995
                independent_trade_count += 1
            position = target
            independent_nav.append(nav)
        max_nav_error = float(np.max(np.abs(selected["posttrade_nav"].to_numpy() - np.asarray(independent_nav))))
        production_orders = orders[(orders["split"] == split) & (orders["model"] == "MOM") & (orders["cost_bp"] == 5) & (~orders["cash_opportunity_cost"])]
        production_trade_count = int((production_orders["position_before"] != production_orders["position_after"]).sum())
        results.append({
            "split": split,
            "decisions": len(split_inputs),
            "nav_days": len(selected),
            "max_signal_absolute_error": max_signal_error,
            "window_audit_mismatches": audit_mismatches,
            "max_nav_absolute_error": max_nav_error,
            "independent_trade_count": independent_trade_count,
            "production_trade_count": production_trade_count,
            "status": "PASS" if max_signal_error <= 1e-12 and max_nav_error <= 1e-7 and not audit_mismatches and independent_trade_count == production_trade_count else "FAIL",
        })
    result: dict[str, object] = {
        "run_id": run_id,
        "method": "Independent raw Close/Open/distribution returns, date-reindexed signals, independently generated targets and NAV; production positions were not inputs",
        "tolerance_nav_absolute": 1e-7,
        "splits": results,
        "status": "PASS" if all(row["status"] == "PASS" for row in results) else "FAIL",
    }
    atomic_json(ROOT / "runs" / run_id / "logs" / "mom_independent_reconstruction.json", result)
    if result["status"] != "PASS":
        raise AssertionError(f"Independent MOM reconstruction failed: {result}")
    return result


ALFRED_BLOCKING_STATUSES = {"MISMATCH", "MISSING_INITIAL_WITHIN_ALLOWED_DELAY", "UNEXPECTED_INITIAL"}


def write_alfred_verification_audit() -> dict[str, object]:
    from collections import Counter
    from .download import utc_now
    checks = verify_alfred_verifications("pit")
    counts = Counter(str(row["status"]) for row in checks)
    blocking = [row for row in checks if row["status"] in ALFRED_BLOCKING_STATUSES]
    result: dict[str, object] = {
        "generated_at_utc": utc_now(),
        "checks": checks,
        "check_count": len(checks),
        "status_counts": dict(sorted(counts.items())),
        "mismatch_count": len(blocking),
        "blocking_checks": blocking,
    }
    atomic_json(ROOT / "data" / "manifests" / "alfred_verification_audit.json", result)
    return result


def verify_alfred_verifications(track: str) -> list[dict[str, object]]:
    if track != "pit":
        return []
    from .quality import read_alfred_initial
    results = []
    for source_id, record in active_manifest("pit").items():
        if record.get("track") != "pit" or "verification_path" not in record:
            continue
        initial = read_alfred_initial(ROOT / record["raw_path"], source_id, source_id).set_index("observation_date")
        checks = json.loads((ROOT / record["verification_path"]).read_text())
        for check in checks:
            date = pd.Timestamp(check["observation_date"])
            first = check["first_nonmissing"]
            actual = initial.loc[date] if date in initial.index else None
            both_missing = actual is None and first is None
            value_match = both_missing or (actual is not None and first is not None and np.isclose(float(actual["value"]), float(first["value"]), rtol=0, atol=1e-12))
            date_match = both_missing or (actual is not None and first is not None and actual["realtime_start"] == pd.Timestamp(first["realtime_start"]))
            status = "MATCH" if value_match and date_match else "MISMATCH"
            if both_missing:
                status = "BOTH_MISSING"
            elif actual is None and first is not None:
                delay = (pd.Timestamp(first["realtime_start"]) - date).days
                status = "BACKFILL_NOT_IN_OUTPUT4_EXCLUDED_OVER_14D" if delay > 14 else "MISSING_INITIAL_WITHIN_ALLOWED_DELAY"
            elif actual is not None and first is None:
                status = "UNEXPECTED_INITIAL"
            results.append({"source_id": source_id, "observation_date": str(date.date()), "value_match": bool(value_match), "realtime_start_match": bool(date_match), "status": status})
    return results


def verify_nav_ledger(run_id: str, model: str = "M8") -> dict[str, float | int | str]:
    from .availability import load_raw_frames
    from .quality import etf_return_table
    daily_path = ROOT / "runs" / run_id / "backtest" / "daily_nav.parquet"
    daily = pd.read_parquet(daily_path)
    selected = daily[(daily["split"] == "historical_oos") & (daily["model"] == model) & (daily["cost_bp"] == 5) & (~daily["cash_opportunity_cost"])]
    if selected.empty:
        raise ValueError(f"{model} main-cost historical NAV is missing")
    _, yahoo = load_raw_frames(source_track(track_from_run(run_id)))
    returns = etf_return_table(yahoo["tlt"])
    previous_nav = load_config()["initial_capital"]
    max_nav_error = max_fee_error = max_open_error = 0.0
    for row in selected.sort_values("date").itertuples():
        market = returns.loc[row.date]
        expected_pretrade = previous_nav * float(market["open_gross_return"]) if row.position_before == 1 else previous_nav
        expected_posttrade = expected_pretrade / 1.0005 if row.position_after == 1 and row.position_before == 0 else expected_pretrade * 0.9995 if row.position_after == 0 and row.position_before == 1 else expected_pretrade
        expected_fee = expected_pretrade - expected_posttrade
        max_nav_error = max(max_nav_error, abs(float(row.pretrade_nav) - expected_pretrade), abs(float(row.posttrade_nav) - expected_posttrade))
        max_fee_error = max(max_fee_error, abs(float(row.fee) - expected_fee))
        max_open_error = max(max_open_error, abs(float(row.actual_open) - float(market["Open"])))
        previous_nav = float(row.posttrade_nav)
    tolerance = 1e-7
    if max(max_nav_error, max_fee_error, max_open_error) > tolerance:
        raise AssertionError(f"Independent NAV arithmetic failed: NAV={max_nav_error}, fee={max_fee_error}, open={max_open_error}")
    return {"model": model, "days": len(selected), "max_nav_absolute_error": max_nav_error, "max_fee_absolute_error": max_fee_error, "max_open_absolute_error": max_open_error, "tolerance": tolerance}


def find_secret_leaks(run_id: str) -> list[str]:
    secret = os.environ.get("FRED_API_KEY")
    unsafe_key_patterns = [
        re.compile(r"api_key=(?!\[REDACTED\]|\(\?!)[^&\s\"]+", re.IGNORECASE),
        re.compile(r"[\"']api_key[\"']\s*:\s*[\"'](?!\[REDACTED\]|\(\?!)", re.IGNORECASE),
    ]
    leaks = []
    for base in [ROOT / "src", ROOT / "config", ROOT / "reports", ROOT / "runs" / run_id / "logs", ROOT / "data" / "manifests"]:
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".json", ".jsonl", ".md", ".txt", ".log", ".csv"}:
                try:
                    text = path.read_text(errors="ignore")
                    if (secret and secret in text) or any(pattern.search(text) for pattern in unsafe_key_patterns):
                        leaks.append(str(path.relative_to(ROOT)))
                except OSError:
                    pass
    return leaks


def audit_no_prediction_run(run_id: str, raw_hashes: list[dict[str, object]]) -> dict[str, object]:
    track = track_from_run(run_id)
    run_directory = ROOT / "runs" / run_id
    _, _, features, _ = load_prepared(track)
    frozen_path = run_directory / "predictions" / "model_selection.json"
    frozen = json.loads(frozen_path.read_text())
    predictions = pd.read_parquet(run_directory / "predictions" / "predictions.parquet")
    diagnostics = pd.read_csv(run_directory / "logs" / "model_diagnostics.csv")
    run_log = (run_directory / "logs" / "run.log").read_text()
    checks = {
        "raw_hashes_match": bool(raw_hashes) and all(row["match"] for row in raw_hashes),
        "zero_valid_features": not features["feature_valid"].fillna(False).any(),
        "zero_predictions": predictions.empty,
        "empty_frozen_selection": frozen["selection"] == {},
        "frozen_hash_match": sha256_file(frozen_path) == frozen_path.with_suffix(".sha256").read_text().strip(),
        "validation_hash_match": frozen["validation_candidates_sha256"] == sha256_file(run_directory / "predictions" / "validation_candidates.parquet"),
        "all_model_attempts_failed": len(diagnostics) > 0 and diagnostics["status"].eq("failed").all(),
        "freeze_logged_before_terminal_status": "FROZEN_SELECTION" in run_log and "NO_VALID_SAMPLES" in run_log and run_log.index("FROZEN_SELECTION") < run_log.index("NO_VALID_SAMPLES"),
    }
    if not all(checks.values()):
        raise AssertionError(f"Invalid no-prediction terminal result: {checks}")
    leaks = find_secret_leaks(run_id)
    if leaks:
        raise AssertionError(f"Credential leaks: {leaks}")
    results: dict[str, object] = {"run_id": run_id, "status": "PASS", "experimental_outcome": "NO_VALID_SAMPLES", "raw_hashes": raw_hashes, "checks": checks, "secret_leaks": leaks, "etf_date_windows": verify_etf_date_windows(run_id)}
    atomic_json(run_directory / "logs" / "independent_audit.json", results)
    lines = ["# 独立端到端审计", "", f"- run_id: `{run_id}`", f"- 复核命令：`python -c \"from macroquant.audit import independent_audit; independent_audit('{run_id}')\"`", "- 实验结局：NO_VALID_SAMPLES；没有预测、回测或显著性结论", "- 原始文件哈希、零有效特征、零预测、空冻结选择及全部失败诊断：通过"]
    (run_directory / "logs" / "independent_audit.md").write_text("\n".join(lines) + "\n")
    return results


def independent_audit(run_id: str, reproduce: bool = True) -> dict[str, object]:
    track = track_from_run(run_id)
    run_directory = ROOT / "runs" / run_id
    observations, stream, features, labels = load_prepared(track)
    raw_hashes = []
    for source_id, record in active_manifest(source_track(track)).items():
        path = ROOT / record["raw_path"]
        if path.is_file():
            actual = sha256_file(path)
            raw_hashes.append({"source_id": source_id, "expected": record["sha256"], "actual": actual, "match": actual == record["sha256"]})
            for auxiliary, expected_key in [("parquet_path", "parquet_sha256"), ("metadata_path", "metadata_sha256"), ("verification_path", "verification_sha256")]:
                if auxiliary in record and expected_key in record:
                    auxiliary_path = ROOT / record[auxiliary]
                    auxiliary_hash = sha256_file(auxiliary_path)
                    raw_hashes.append({"source_id": f"{source_id}:{auxiliary}", "expected": record[expected_key], "actual": auxiliary_hash, "match": auxiliary_hash == record[expected_key]})
        elif path.is_dir():
            pages = sorted(path.rglob("page_*.json"))
            actual = sha256_bytes(b"".join(page.read_bytes() for page in pages))
            raw_hashes.append({"source_id": source_id, "expected": record["sha256"], "actual": actual, "page_count": len(pages), "match": actual == record["sha256"]})
    if not all(row["match"] for row in raw_hashes):
        raise AssertionError("Raw hash mismatch")
    metadata = json.loads((run_directory / "run_metadata.json").read_text())
    if metadata.get("execution_status") == "NO_VALID_SAMPLES":
        return audit_no_prediction_run(run_id, raw_hashes)
    availability_error = int((features.loc[features["feature_valid"], "feature_max_available_date"] > features.loc[features["feature_valid"], "decision_date"]).sum())
    stream_error = int((stream["first_emitted_on"] < stream["observation_date"]).sum())
    predictions = pd.read_parquet(run_directory / "predictions" / "predictions.parquet")
    prediction_date_errors = int(((predictions["feature_max_available_date"] > predictions["decision_date"]) | (predictions["entry_date"] <= predictions["decision_date"]) | (predictions["exit_date"] <= predictions["entry_date"]) | (predictions["decision_date"].dt.year != predictions["fold"]) | (predictions["exit_date"].dt.year != predictions["fold"])).sum())
    frozen_path = run_directory / "predictions" / "model_selection.json"
    frozen_hash = sha256_file(frozen_path)
    frozen_hash_match = frozen_hash == frozen_path.with_suffix(".sha256").read_text().strip()
    frozen = json.loads(frozen_path.read_text())
    validation_hash_match = frozen["validation_candidates_sha256"] == sha256_file(run_directory / "predictions" / "validation_candidates.parquet")
    run_log = (run_directory / "logs" / "run.log").read_text()
    freeze_order_valid = "FROZEN_SELECTION" in run_log and "HISTORICAL_OOS_FOLD" in run_log and run_log.index("FROZEN_SELECTION") < run_log.index("HISTORICAL_OOS_FOLD")
    alfred_checks = verify_alfred_verifications(source_track(track))
    alfred_verification_errors = sum(row["status"] in ALFRED_BLOCKING_STATUSES for row in alfred_checks)
    forbidden = [column for column in features if column.startswith(("label", "future_"))]
    maturity_failures = 0
    for year in load_config()["validation_years"] + load_config()["historical_years"] + [2026]:
        cutoff = pd.Timestamp(f"{year - 1}-12-31")
        eligible = labels[labels["decision_date"] <= cutoff]
        maturity_failures += int(((eligible["label_available_date"] <= cutoff) & (eligible["exit_date"] > cutoff)).sum())
    daily = pd.read_parquet(run_directory / "backtest" / "daily_nav.parquet")
    invalid_positions = int((~daily["position_after"].isin([0, 1])).sum())
    nonpositive_nav = int((daily["posttrade_nav"] <= 0).sum())
    available_models = set(predictions.loc[(predictions["split"] == "historical_oos") & (predictions["target"] == "tlt") & (predictions["horizon"] == 5), "model"])
    audit_model = "M8" if "M8" in available_models else "M4" if "M4" in available_models else None
    if audit_model is None:
        raise ValueError("Neither main M8 nor BASIC M4 predictions are available for independent reproduction")
    reproducible = predictions[(predictions["split"] == "historical_oos") & (predictions["target"] == "tlt") & (predictions["horizon"] == 5) & (predictions["model"] == audit_model)]
    reproduction_folds = sorted(int(fold) for fold in reproducible["fold"].unique())
    reproduction_fold = 2017 if 2017 in reproduction_folds else reproduction_folds[0]
    hmm_fold = successful_main_hmm_fold(run_id)
    unavailable_hmm = {"status": "NOT_APPLICABLE_NO_VALID_MAIN_HMM", "prefixes_tested": 0}
    results: dict[str, object] = {
        "run_id": run_id, "raw_hashes": raw_hashes, "availability_errors": availability_error,
        "stream_date_errors": stream_error, "forbidden_feature_columns": forbidden,
        "training_maturity_failures": maturity_failures, "invalid_positions": invalid_positions,
        "nonpositive_nav": nonpositive_nav, "prediction_date_errors": prediction_date_errors,
        "frozen_hash_match": frozen_hash_match, "validation_hash_match": validation_hash_match,
        "freeze_order_valid": freeze_order_valid, "alfred_verification_checks": alfred_checks,
        "alfred_verification_errors": alfred_verification_errors,
        "audit_model": audit_model, "main_hmm_audit_fold": hmm_fold,
        "nav_ledger": verify_nav_ledger(run_id, audit_model),
        "etf_date_windows": verify_etf_date_windows(run_id),
        "etf_future_invariance": verify_etf_future_invariance(run_id),
        "mom_independent_reconstruction": verify_momentum_independently(run_id),
        "real_filter": verify_real_filter(run_id, hmm_fold) if hmm_fold is not None else unavailable_hmm,
        "future_invariance": verify_future_invariance(run_id, hmm_fold) if hmm_fold is not None else {"status": "NOT_APPLICABLE_NO_VALID_MAIN_HMM"},
    }
    if any([availability_error, stream_error, prediction_date_errors, not frozen_hash_match, not validation_hash_match, not freeze_order_valid, alfred_verification_errors, forbidden, maturity_failures, invalid_positions, nonpositive_nav]):
        raise AssertionError(f"Independent audit failed: {results}")
    if reproduce:
        results["reproducibility"] = reproduce_small_fold(run_id, reproduction_fold, audit_model)
    leaks = find_secret_leaks(run_id)
    results["secret_leaks"] = leaks
    if leaks:
        raise AssertionError(f"Credential leaks: {leaks}")
    results["status"] = "PASS"
    atomic_json(run_directory / "logs" / "independent_audit.json", results)
    lines = ["# 独立端到端审计", "", f"- run_id: `{run_id}`", f"- 复核命令：`python -c \"from macroquant.audit import independent_audit; independent_audit('{run_id}', reproduce=True)\"`", "- 已登记原始文件 SHA-256：全部匹配", f"- 冻结清单、候选表哈希及 OOS 前冻结顺序：{frozen_hash_match and validation_hash_match and freeze_order_valid}", "- 可得日、共同观察日、训练标签成熟和预测日期边界：通过", f"- ALFRED 独立核验：{len(alfred_checks)} 项，失败 {alfred_verification_errors}", f"- 真实 HMM 前缀数：{results['real_filter']['prefixes_tested']}，最大误差：{results['real_filter']['max_prefix_error']}", f"- 未来扰动对过去概率最大影响：{results['future_invariance'].get('max_past_probability_change', 'NOT_APPLICABLE')}", f"- 独立逐日 NAV 重算：{results['nav_ledger']['days']} 日，最大绝对误差 {results['nav_ledger']['max_nav_absolute_error']}", f"- ETF 日期窗口、未来扰动、前缀等价：{results['etf_date_windows']['feature_rows']} 行通过", f"- 独立 MOM 原始行情重算：{results['mom_independent_reconstruction']['status']}", f"- 仓位/NAV/秘密扫描：通过；泄漏文件数 {len(leaks)}"]
    if reproduce:
        lines.append(f"- 真实小折两次训练：预测最大差 {results['reproducibility']['max_prediction_difference']}，NAV 最大差 {results['reproducibility']['max_nav_difference']}")
    lines.append(f"- 独立逐日 NAV 重算模型：{audit_model}；M8 缺失时不推定其收益或预测通过")
    if hmm_fold is None:
        lines.append("- 主 HMM 全部折无有效拟合：过滤与未来扰动审计不适用；没有替代 K、先验或平滑概率")
    (run_directory / "logs" / "independent_audit.md").write_text("\n".join(lines) + "\n")
    return results
