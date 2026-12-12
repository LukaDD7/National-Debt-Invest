import numpy as np
import pandas as pd

from macroquant.external_validation import correlation_ci, month_block_indices


def test_month_blocks_accept_pandas_period_index():
    months = pd.period_range("2024-01", periods=12, freq="M").repeat(2)
    first = month_block_indices(months, n_resamples=4, block=3, seed=42)
    second = month_block_indices(months, n_resamples=4, block=3, seed=42)
    assert len(first) == 4
    for indices, expected in zip(first, second):
        assert np.array_equal(indices, expected)
        assert len(indices) == len(months)
        assert np.all((indices >= 0) & (indices < len(months)))
        sampled = months.take(indices).asi8.reshape(-1, 6)
        assert np.all(np.diff(sampled[:, [0, 2, 4]], axis=1) == 1)


def test_correlation_ci_uses_period_month_blocks():
    frame = pd.DataFrame({"x": np.arange(24, dtype=float), "y": np.arange(24, dtype=float) ** 2})
    months = pd.period_range("2024-01", periods=24, freq="M")
    result = correlation_ci(frame, "x", "y", months)
    assert np.isclose(result["effect"], 1.0)
    assert result["n"] == 24
    assert result["ci_lower"] > 0


def test_kanzig_monthly_retains_month_key(tmp_path, monkeypatch):
    from macroquant import external_validation as external

    monkeypatch.setattr(external, "ROOT", tmp_path)
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    dates = pd.date_range("2017-01-03", periods=3, freq="B")
    probabilities = pd.DataFrame({
        "observation_date": dates, "fold": 2017, "first_emitted_on": dates,
        **{f"p_s{state}": np.linspace(0.1, 0.9, 3) for state in range(4)},
    })
    daily = pd.DataFrame({"Date/Contract": dates, "Front": [0.1, -0.2, 0.3], "PC": [1.0, 2.0, 3.0]})
    monthly = pd.DataFrame({
        "Date": ["2017M01"], "Oil supply surprise series": [0.1], "Oil supply news shock": [0.2],
    })
    monkeypatch.setattr(external, "oos_state_probabilities", lambda run_id: probabilities)
    monkeypatch.setattr(external.pd, "read_excel", lambda path, sheet_name: daily if sheet_name == "Daily" else monthly)
    result, _ = external.kanzig_validation("test")
    monthly_results = result[result["frequency"] == "monthly_block"]
    assert len(monthly_results) == 8
    assert monthly_results["n"].eq(1).all()


def test_eia_weekly_retains_week_key(tmp_path, monkeypatch):
    from macroquant import external_validation as external

    dates = pd.to_datetime(["2017-01-06", "2017-01-13", "2017-01-20", "2017-01-27"])
    probabilities = pd.DataFrame({
        "observation_date": dates, "fold": 2017, "first_emitted_on": dates,
        **{f"p_s{state}": np.linspace(0.1 + state * 0.1, 0.9 + state * 0.1, 4) for state in range(4)},
    })
    inventory = pd.DataFrame({"Date": dates, "Stocks": [100.0, 101.0, 99.0, 102.0]})
    monkeypatch.setattr(external, "oos_state_probabilities", lambda run_id: probabilities)
    monkeypatch.setattr(external.pd, "read_excel", lambda *args, **kwargs: inventory)
    result = external.eia_validation("test")
    assert result["n"].eq(3).all()
    assert result["effect"].notna().all()
