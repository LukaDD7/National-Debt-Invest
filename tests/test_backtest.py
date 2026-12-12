import numpy as np
import pandas as pd
import pytest

from macroquant.backtest import simulate_strategy
from macroquant.labels import training_labels


def prices(values, distributions=None):
    sessions = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"])
    distributions = distributions or [0] * len(values)
    frame = pd.DataFrame(index=sessions[:len(values)])
    frame["Open"] = values
    frame["Close"] = values
    frame["distribution"] = distributions
    frame["open_gross_return"] = (frame["Open"] + frame["distribution"]) / frame["Open"].shift(1)
    frame["close_log_return"] = np.log((frame["Close"] + frame["distribution"]) / frame["Close"].shift(1))
    return frame


def cycles(count=1):
    rows = [
        {"decision_date": pd.Timestamp("2024-01-02"), "entry_date": pd.Timestamp("2024-01-03"), "exit_date": pd.Timestamp("2024-01-04")},
        {"decision_date": pd.Timestamp("2024-01-03"), "entry_date": pd.Timestamp("2024-01-04"), "exit_date": pd.Timestamp("2024-01-05")},
    ]
    return pd.DataFrame(rows[:count])


def targets(dates, value=1):
    return {date: {"prediction": 0.01, "target": value} for date in dates}


def test_manual_open_round_trip_cost():
    daily, orders, _ = simulate_strategy(cycles(), targets([pd.Timestamp("2024-01-02")]), prices([100, 100, 102]), 0.0005, "TEST", "historical_oos")
    expected = 100000 / 1.0005 * 1.02 * 0.9995
    assert daily.iloc[-1]["posttrade_nav"] == pytest.approx(expected, rel=1e-12)
    assert daily.iloc[-1]["position_after"] == 0
    _, _, cycle_returns = simulate_strategy(cycles(), targets([pd.Timestamp("2024-01-02")]), prices([100, 100, 102]), 0.0005, "TEST", "historical_oos")
    assert cycle_returns.iloc[0]["cycle_return"] == pytest.approx(expected / 100000 - 1, rel=1e-12)


def test_dividend_not_given_to_new_buyer():
    daily, _, _ = simulate_strategy(cycles(), targets([pd.Timestamp("2024-01-02")]), prices([100, 100, 99], [0, 0, 1]), 0, "TEST", "historical_oos")
    assert daily.iloc[-1]["posttrade_nav"] == pytest.approx(100000)


def test_continuous_targets_no_intermediate_fee():
    daily, orders, _ = simulate_strategy(cycles(2), targets(pd.to_datetime(["2024-01-02", "2024-01-03"])), prices([100, 100, 101, 102]), 0.0005, "TEST", "historical_oos")
    assert len(orders[orders["fee"] > 0]) == 2
    assert (daily["position_after"].isin([0, 1])).all()
    assert (daily["posttrade_nav"] > 0).all()


def test_cycle_returns_exclude_next_cycle_entry_fee():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    _, _, result = simulate_strategy(cycles(2), targets(dates), prices([100, 100, 101, 102]), 0.0005, "TEST", "historical_oos")
    assert result.iloc[0]["cycle_return"] == pytest.approx(1.01 * 0.9995 / 1.0005 - 1, rel=1e-12)
    assert result.iloc[1]["cycle_return"] == pytest.approx((102 / 101) * 0.9995 - 1, rel=1e-12)


def test_missing_signal_abstains_next_open():
    daily, _, _ = simulate_strategy(cycles(), {}, prices([100, 100, 102]), 0.0005, "TEST", "historical_oos")
    assert (daily["position_after"] == 0).all()
    assert (daily["daily_return"] == 0).all()


def test_missing_open_blocks():
    frame = prices([100, 100, 102])
    frame.loc[pd.Timestamp("2024-01-04"), "Open"] = np.nan
    with pytest.raises(ValueError, match="Missing real TLT opens"):
        simulate_strategy(cycles(), targets([pd.Timestamp("2024-01-02")]), frame, 0, "TEST", "historical_oos")


def test_fee_cannot_increase_nav():
    args = (cycles(), targets([pd.Timestamp("2024-01-02")]), prices([100, 100, 102]))
    free = simulate_strategy(*args, 0, "TEST", "historical_oos")[0]
    paid = simulate_strategy(*args, 0.0005, "TEST", "historical_oos")[0]
    assert (paid["posttrade_nav"].to_numpy() <= free["posttrade_nav"].to_numpy() + 1e-9).all()


def test_future_label_maturity_excluded():
    labels = pd.DataFrame({
        "eligible": [True, True], "label_available_date": pd.to_datetime(["2013-12-31", "2014-01-02"]),
        "exit_date": pd.to_datetime(["2013-12-30", "2013-12-31"]), "value": [1, 2],
    })
    result = training_labels(labels, pd.Timestamp("2013-12-31"))
    assert len(result) == 1
